"""Offscreen smoke render for the Three.js viewer."""

import json
import os
import sys
from pathlib import Path

ONSCREEN = "--onscreen" in sys.argv
if ONSCREEN:
    sys.argv.remove("--onscreen")
os.environ.setdefault("QT_QPA_PLATFORM", "windows" if ONSCREEN else "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --ignore-gpu-blocklist")

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("TEMP", ".")) / "viewer-smoke.png"


class SmokePage(QWebEnginePage):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.errors = []

    def javaScriptConsoleMessage(self, level, message, line_number, source_id):
        if level == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
            self.errors.append(f"{source_id}:{line_number}: {message}")


app = QApplication(sys.argv)
view = QWebEngineView()
page = SmokePage(view)
view.setPage(page)
view.resize(1200, 800)
view.show()

payload = {
    "ship_grids": [{"name": "Main", "dimensions": [8, 8, 4]}],
    "placements": [
        {"scu_type": "8 SCU", "position": [0, 0, 0], "dimensions": [2, 2, 2], "priority": 1, "grid_idx": 0, "grid_name": "Main"},
        {"scu_type": "16 SCU", "position": [4, 2, 0], "dimensions": [2, 4, 2], "priority": 2, "grid_idx": 0, "grid_name": "Main"},
    ],
    "unplaced_items": [],
    "metrics": {"success_rate": 1.0, "volume_utilization": 0.05},
}


# Click the box that isn't square, rotate it, then start Reset Positions.
ROTATE_THEN_RESET = """(() => {
  const debug = window.__viewerDebug;
  const pose = i => [debug.itemPos(i), debug.itemDims(i), debug.itemYaw(i), debug.itemInfo(i).dims];
  const box = [0, 1].find(i => debug.itemDims(i)[0] !== debug.itemDims(i)[1]);
  const [clientX, clientY] = debug.screenXY(box);
  window.__smokePose = () => JSON.stringify(pose(box));
  const before = window.__smokePose();
  document.querySelector('canvas').dispatchEvent(new MouseEvent('click', {clientX, clientY, bubbles: true}));
  const selected = debug.selectedIndex() === box;
  if (selected) document.getElementById('rotateBtn').click();
  const rotated = window.__smokePose();
  window.resetPositions();
  return JSON.stringify({selected, before, rotated});
})()"""


# Drag and rotate boxes with scripted pointer events. The Low grid is one unit high and the Narrow
# one is one unit wide. Low sits half a cell off, like some real ships. World axes are x, height, y.
INTERACTIONS = """(async () => {
  const debug = window.__viewerDebug, canvas = document.querySelector('canvas');
  const errors = [];
  const check = (ok, message) => { if (!ok) errors.push(message); };
  const wait = ms => new Promise(done => setTimeout(done, ms));
  const near = (a, b, within = 0.01) => a.every((value, axis) => Math.abs(value - b[axis]) <= within);
  const send = (type, [clientX, clientY], shiftKey = false) => canvas.dispatchEvent(new PointerEvent(type, {
    clientX, clientY, shiftKey, button: type === 'pointermove' ? -1 : 0, bubbles: true, cancelable: true}));
  const box = (scu_type, position, dimensions) => (
    {scu_type, position, dimensions, priority: 1, grid_idx: 0, grid_name: 'Main'});
  const layout = {
    ship_grids: [
      {name: 'Main', dimensions: [8, 8, 6], layout: {position: [0, 0, 0]}},
      {name: 'Low', dimensions: [2, 4, 1], layout: {position: [10.5, 0, 0]}},
      {name: 'Narrow', dimensions: [1, 4, 2], layout: {position: [15, 0, 0]}},
    ],
    placements: [
      box('8 SCU', [3, 3, 0], [2, 2, 2]), box('2 SCU', [6, 7, 0], [2, 1, 1]), box('2 SCU', [0, 0, 0], [2, 1, 1]),
    ],
  };
  const load = async () => { window.loadPacking(layout); await wait(700); };

  // Lifting follows the pointer up, and moving it sideways changes nothing.
  for (const sideways of [-40, 0, 40]) {
    await load();
    const start = debug.itemPos(0), [x, y] = debug.screenXY(0);
    send('pointerdown', [x, y], true);
    send('pointermove', [x + sideways, y - 60], true);
    const lifted = debug.itemPos(0), climbed = y - debug.screenXY(0)[1];
    check(Math.abs(climbed - 60) <= 8, `lift: box climbed ${climbed.toFixed(0)} px, pointer 60 up and ${sideways} across`);
    check(lifted[0] === start[0] && lifted[2] === start[2], 'lift: box moved sideways');
    send('pointerup', [x, y]);
  }

  // Pressing Shift halfway through a drag lifts the box from where it is.
  await load();
  {
    const [x, height, y] = debug.itemPos(0), to = debug.screenAt([x + 2, height, y]);
    send('pointerdown', debug.screenXY(0));
    send('pointermove', to);
    const dragged = debug.itemPos(0);
    send('pointermove', to, true);
    check(near(debug.itemPos(0), dragged), `lift: Shift moved the box from ${dragged} to ${debug.itemPos(0)}`);
    send('pointerup', to);
  }

  // A 2 SCU box stays on whole cells inside its grid, and four turns bring it back.
  await load();
  for (const i of [1, 2]) {
    const start = debug.itemPos(i);
    send('pointerdown', debug.screenXY(i));
    send('pointerup', debug.screenXY(i));
    check(debug.selectedIndex() === i, `rotate: could not select box ${i}`);
    for (let turn = 1; turn <= 4; turn++) {
      document.getElementById('rotateBtn').click();
      const [x, , y] = debug.itemPos(i), [width, length] = debug.itemDims(i);
      const corner = [x - width / 2, y - length / 2];
      check(corner.every(Number.isInteger), `rotate: turn ${turn} put box ${i} at ${corner}`);
      check(debug.itemInfo(i).grid === 'Main', `rotate: turn ${turn} took box ${i} out of its grid`);
    }
    if (i === 2) check(near(debug.itemPos(i), start), 'rotate: four turns moved the box');
  }

  // Turning a box while holding it without moving it must not leave it between cells either.
  await load();
  {
    const at = debug.screenXY(2);
    send('pointerdown', at);
    window.dispatchEvent(new KeyboardEvent('keydown', {key: 'r'}));
    send('pointerup', at);
    await wait(300);
    const [x, , y] = debug.itemPos(2), [width, length] = debug.itemDims(2);
    check(width === 1 && Number.isInteger(x - width / 2) && Number.isInteger(y - length / 2),
          `rotate: held box ended at ${[x - width / 2, y - length / 2]}`);
  }

  // A new result that arrives during a drag must give the camera back.
  await load();
  {
    const [x, y] = debug.screenXY(0);
    send('pointerdown', [x, y]);
    send('pointermove', [x + 30, y]);
    await load();
    check(debug.orbitEnabled() && canvas.style.cursor === 'default', 'reload: the camera stayed locked');
    send('pointerup', [x + 30, y]);
  }

  // A box that is too tall for a grid is refused and goes back; one that fits is accepted.
  await load();
  {
    const low = debug.gridOrigin(1), start = debug.itemPos(0);
    for (const side of [1, -0.4]) {
      const over = debug.screenAt([low.x + side, start[1], low.z + 2]);
      send('pointerdown', debug.screenXY(0));
      send('pointermove', over);
      const ghost = debug.ghost();
      check(ghost && !ghost.valid, `too tall: the preview says the box fits ${side} into the grid`);
      check(ghost && ghost.pos[1] >= 1, 'too tall: the preview is below the floor');
      send('pointerup', over);
      await wait(300);
      check(near(debug.itemPos(0), start), `too tall: the box ended at ${debug.itemPos(0)}`);
    }

    const small = debug.itemPos(2), fits = debug.screenAt([low.x + 1, small[1], low.z + 1.5]);
    send('pointerdown', debug.screenXY(2));
    send('pointermove', fits);
    check(debug.ghost() && debug.ghost().valid, 'fits: the preview refuses the box');
    send('pointerup', fits);
    await wait(300);
    check(debug.itemInfo(2).grid === 'Low', `fits: the box ended in ${debug.itemInfo(2).grid}`);
  }

  // A 2 SCU box only fits the narrow grid lengthwise, so there it can't be turned.
  await load();
  {
    const turn = () => window.dispatchEvent(new KeyboardEvent('keydown', {key: 'r'}));
    const pose = () => JSON.stringify([debug.itemPos(2), debug.itemDims(2), debug.itemInfo(2)]);
    const narrow = debug.gridOrigin(2), into = debug.screenAt([narrow.x + 0.5, 0.5, narrow.z + 2]);
    send('pointerdown', debug.screenXY(2));
    send('pointermove', into);
    check(debug.ghost() && !debug.ghost().valid, 'narrow: the preview accepts the box crosswise');
    turn();
    check(debug.ghost() && debug.ghost().valid, 'narrow: the preview refuses the box lengthwise');
    send('pointerup', into);
    await wait(300);
    const placed = pose();
    check(debug.itemInfo(2).grid === 'Narrow', `narrow: the box ended in ${debug.itemInfo(2).grid}`);
    turn();
    check(pose() === placed, `narrow: turning it changed ${placed} to ${pose()}`);
    send('pointerdown', debug.screenXY(2));
    turn();
    send('pointerup', debug.screenXY(2));
    await wait(300);
    check(pose() === placed, `narrow: turning it while held changed ${placed} to ${pose()}`);
  }

  // Clicking a box takes the keyboard back from a dropdown.
  await load();
  document.getElementById('paletteSelect').focus();
  send('pointerdown', debug.screenXY(0));
  send('pointerup', debug.screenXY(0));
  check(document.activeElement.tagName !== 'SELECT', 'keys: they still go to the dropdown');

  return JSON.stringify(errors);
})().catch(error => JSON.stringify([`interactions: ${error.stack}`])).then(result => { window.__smokeResult = result; });"""


def check_reset(result):
    poses = json.loads(result or "{}")
    if not poses.get("selected") or poses["rotated"] == poses["before"]:
        page.errors.append(f"could not rotate a box: {poses}")

    def compare(after):
        if after != poses.get("before"):
            page.errors.append(f"Reset Positions left {after}, expected {poses.get('before')}")
        page.runJavaScript(INTERACTIONS)
        check_interactions()

    # The reset animation takes 400 ms.
    QTimer.singleShot(1000, lambda: page.runJavaScript("window.__smokePose()", compare))


def check_interactions(result=None):
    """Wait for the script above, then report what it found."""
    if result:
        page.errors.extend(json.loads(result))
        finish()
    else:
        QTimer.singleShot(250, lambda: page.runJavaScript("window.__smokeResult || ''", check_interactions))


def finish():
    image = view.grab()
    saved = image.save(str(OUTPUT))
    print(json.dumps({"saved": saved, "size": [image.width(), image.height()], "errors": page.errors}))
    app.exit(1 if page.errors or not saved else 0)


def loaded(ok):
    if not ok:
        print("viewer load failed")
        app.exit(1)
        return
    encoded = json.dumps(payload)
    script = f"window.loadPacking({encoded}); window.loadPacking({encoded}); 'loaded';"
    page.runJavaScript(script, lambda _result: QTimer.singleShot(
        1200, lambda: page.runJavaScript(ROTATE_THEN_RESET, check_reset)))


view.loadFinished.connect(loaded)
view.load(QUrl.fromLocalFile(str(ROOT / "frontend" / "viewer.html")))
QTimer.singleShot(30000, lambda: app.exit(2))
sys.exit(app.exec())
