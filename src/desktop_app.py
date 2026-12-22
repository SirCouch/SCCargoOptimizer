import ctypes
import json
import os
import sys
import time
import traceback
from pathlib import Path
from urllib.parse import unquote

from PySide6.QtCore import Qt, QThread, QTimer, Signal, QUrl, QSettings, QStandardPaths
from PySide6.QtGui import QFont, QFontMetrics, QIcon
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QComboBox, QPushButton, QTableWidget, QTableWidgetItem, QSpinBox,
    QTextEdit, QSplitter, QMessageBox, QHeaderView, QGroupBox, QStatusBar,
    QTabWidget, QInputDialog, QToolButton, QSizePolicy, QProgressBar, QStyle,
)
from PySide6.QtWebEngineWidgets import QWebEngineView


def _resource_root() -> Path:
    """Locate bundled read-only resources.
    - Frozen (PyInstaller --onefile): sys._MEIPASS
    - Frozen (PyInstaller --onedir): dir containing the exe
    - Dev: project root (parent of src/)
    """
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent.parent


APP_ORG = "StarCitizen"
APP_NAME = "CargoOptimizer"


def _user_data_dir() -> Path:
    """Per-user writable directory under platform AppData. Resolved without
    Qt so it works at import time, before QApplication exists."""
    base = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
    if not base:
        base = str(Path.home() / "AppData" / "Roaming")
    p = Path(base) / APP_ORG / APP_NAME
    p.mkdir(parents=True, exist_ok=True)
    return p


# In dev, src/ is alongside the resources; in frozen, src/ ships next to resources too.
sys.path.insert(0, str(_resource_root() / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scu_manifest_generator import SCU_DEFINITIONS
from packing_core.grid_utils import grid_usable_volume, serialize_grid

RESOURCE_ROOT = _resource_root()
APP_VERSION = (RESOURCE_ROOT / "VERSION").read_text(encoding="utf-8").strip()
SHIPS_FILE = RESOURCE_ROOT / "ships_cargo_grids.json"
VIEWER_HTML = RESOURCE_ROOT / "frontend" / "viewer.html"
APP_ICON = RESOURCE_ROOT / "assets" / "app_icon.ico"
PRESETS_FILE = _user_data_dir() / "presets.json"
MAX_PRIORITY = 5
SPLITTER_HANDLE_WIDTH = 8
SPLITTER_CARGO_MIN_WIDTH = 320
SPLITTER_RESULTS_MIN_WIDTH = 360

# App-wide theme palettes. Keys and colors mirror the PALETTES `css` blocks in
# frontend/viewer.html — keep the two in sync. The viewer broadcasts theme
# changes through its page title ("sc-theme|<style>|<palette>") and the main
# window restyles the whole app to match.
THEME_STYLE_LABELS = {"modern": "Modern", "retro": "8-Bit"}
THEME_PALETTE_LABELS = {
    "default": "Default", "drake": "Drake", "origin": "Origin", "rsi": "RSI",
    "aegis": "Aegis", "misc": "MISC", "crusader": "Crusader", "argo": "Argo",
}
THEME_PALETTES = {
    "default": {"bg": "#0d1117", "border": "#30363d", "fg": "#e6edf3", "muted": "#8b949e",
                "accent": "#58a6ff", "warn": "#d29922", "bad": "#f85149", "good": "#3fb950",
                "btn": "#21262d", "btn_hover": "#30363d"},
    "drake":   {"bg": "#120c07", "border": "#4a3524", "fg": "#f2e7da", "muted": "#a68d75",
                "accent": "#ff6a2b", "warn": "#e0a33c", "bad": "#ff4633", "good": "#4fa866",
                "btn": "#251a10", "btn_hover": "#3a2818"},
    "origin":  {"bg": "#eef1f4", "border": "#c3ccd6", "fg": "#1c2733", "muted": "#5f6b78",
                "accent": "#0289a8", "warn": "#9a6700", "bad": "#c93a31", "good": "#1a7f37",
                "btn": "#ffffff", "btn_hover": "#dfe6ec"},
    "rsi":     {"bg": "#06121f", "border": "#1d4062", "fg": "#dcebfa", "muted": "#7fa3c4",
                "accent": "#3fb6ff", "warn": "#d9a03c", "bad": "#ff5d5d", "good": "#35d07f",
                "btn": "#0d2438", "btn_hover": "#16334e"},
    "aegis":   {"bg": "#0b100d", "border": "#2c3b32", "fg": "#dde8df", "muted": "#8ba392",
                "accent": "#4fd1a5", "warn": "#d0a136", "bad": "#e5484d", "good": "#62c462",
                "btn": "#16211b", "btn_hover": "#24352b"},
    "misc":    {"bg": "#0c1416", "border": "#29444a", "fg": "#e2f1f0", "muted": "#86a8a6",
                "accent": "#35d0ba", "warn": "#d99e35", "bad": "#ef476f", "good": "#6ede8a",
                "btn": "#12262a", "btn_hover": "#1d3a40"},
    "crusader": {"bg": "#081226", "border": "#24406e", "fg": "#e8eefc", "muted": "#8fa3cc",
                 "accent": "#ffa62b", "warn": "#dcae4a", "bad": "#ff4f58", "good": "#43d17c",
                 "btn": "#101f3e", "btn_hover": "#1b2f57"},
    "argo":    {"bg": "#0f0f0d", "border": "#4a452c", "fg": "#f0eee3", "muted": "#a3a08a",
                "accent": "#ffd60a", "warn": "#d9a03c", "bad": "#ff4438", "good": "#7ac74f",
                "btn": "#211f16", "btn_hover": "#35321f"},
}
THEME_STYLES = ("modern", "retro")

PRIORITY_COLOR_OPTIONS = [
    ("Blue", "#0072B2"),
    ("Orange", "#E69F00"),
    ("Bluish Green", "#009E73"),
    ("Vermilion", "#D55E00"),
    ("Reddish Purple", "#CC79A7"),
    ("Sky Blue", "#56B4E9"),
    ("Yellow", "#F0E442"),
    ("Neutral Gray", "#8A8A8A"),
]
DEFAULT_PRIORITY_COLORS = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
]


def _mix(hex_a, hex_b, t):
    """Blend two #rrggbb colors; t=0 -> a, t=1 -> b."""
    a = [int(hex_a[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(hex_b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def _text_on(hex_color):
    """Black or white, whichever reads better on the given color."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#0d1117" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#ffffff"


def build_qss(style_key, palette_key):
    p = THEME_PALETTES.get(palette_key, THEME_PALETTES["default"])
    retro = style_key == "retro"
    c = dict(p)
    c["surface"] = _mix(p["bg"], p["btn"], 0.5)
    c["sel"] = p["accent"]
    c["sel_fg"] = _text_on(p["accent"])
    c["good_fg"] = _text_on(p["good"])
    c["good_hi"] = _mix(p["good"], "#ffffff", 0.15)
    c["good_lo"] = _mix(p["good"], "#000000", 0.2)
    c["good_dis"] = _mix(p["good"], p["bg"], 0.7)
    c["bad_dim"] = _mix(p["bad"], p["bg"], 0.85)
    c["splitter_handle"] = f"{SPLITTER_HANDLE_WIDTH}px"
    c["font"] = ('Consolas, "Courier New", monospace' if retro
                 else '"Segoe UI", system-ui, sans-serif')
    # Retro: chunky square corners to match the viewer's 8-bit chrome.
    c["r4"] = c["r5"] = c["r6"] = "0px" if retro else None
    if not retro:
        c["r4"], c["r5"], c["r6"] = "4px", "5px", "6px"
    return """
QMainWindow, QWidget#central {{ background-color: {bg}; }}
QWidget {{ color: {fg}; font-family: {font}; font-size: 12px; }}
QLabel {{ color: {fg}; }}
QLabel#hint {{ color: {muted}; font-size: 11px; }}
QLabel#capacity_ok {{ color: {good}; font-weight: 600; }}
QLabel#capacity_warn {{ color: {warn}; font-weight: 600; }}
QLabel#capacity_full {{ color: {bad}; font-weight: 600; }}
QLabel#status_dot_loading {{ color: {warn}; font-size: 14px; }}
QLabel#status_dot_ready {{ color: {good}; font-size: 14px; }}
QLabel#status_dot_warning {{ color: {warn}; font-size: 14px; }}
QLabel#status_dot_error {{ color: {bad}; font-size: 14px; }}
QGroupBox {{
    border: 1px solid {border}; border-radius: {r6};
    margin-top: 14px; padding: 10px 8px 8px 8px;
    background-color: {bg};
    font-weight: 600;
}}
QGroupBox::title {{
    color: {muted}; subcontrol-origin: margin;
    left: 12px; padding: 0 6px; background-color: {bg};
}}
QPushButton {{
    background-color: {btn}; color: {fg};
    border: 1px solid {border}; border-radius: {r5};
    padding: 6px 14px; min-height: 22px;
}}
QPushButton:hover {{ background-color: {btn_hover}; border-color: {muted}; }}
QPushButton:pressed {{ background-color: {surface}; }}
QPushButton:disabled {{ color: {muted}; background-color: {surface}; }}
QPushButton#optimize_btn {{
    background-color: {good}; color: {good_fg};
    font-size: 14px; font-weight: 800;
    border: 2px solid {good_hi}; border-radius: {r6};
    padding: 10px 18px; min-height: 42px;
}}
QPushButton#optimize_btn:hover {{ background-color: {good_hi}; border-color: {fg}; }}
QPushButton#optimize_btn:pressed {{ background-color: {good_lo}; padding-top: 12px; padding-bottom: 8px; }}
QPushButton#optimize_btn:disabled {{ background-color: {good_dis}; color: {muted}; border-color: {border}; }}
QProgressBar#optimize_progress {{
    background-color: {surface}; color: {fg};
    border: 2px solid {good}; border-radius: {r6};
    min-height: 42px; text-align: center;
    font-size: 13px; font-weight: 800;
}}
QProgressBar#optimize_progress::chunk {{
    background-color: {good}; border-radius: {r4}; margin: 3px;
}}
QPushButton#danger {{ color: {bad}; }}
QPushButton#danger:hover {{ background-color: {bad_dim}; border-color: {bad}; }}
QToolButton {{
    background-color: transparent; color: {fg};
    border: 1px solid {border}; border-radius: {r4}; padding: 3px 6px;
}}
QToolButton:hover {{ background-color: {btn_hover}; }}
QToolButton#row_remove {{ color: {bad}; border-color: transparent; padding: 2px; }}
QToolButton#row_remove:hover {{ background-color: {bad_dim}; border-color: {bad}; }}
QComboBox, QSpinBox, QLineEdit {{
    background-color: {surface}; color: {fg};
    border: 1px solid {border}; border-radius: {r4};
    padding: 3px 6px; min-height: 22px;
    selection-background-color: {sel}; selection-color: {sel_fg};
}}
QComboBox:hover, QSpinBox:hover, QLineEdit:hover {{ border-color: {muted}; }}
QComboBox:focus, QSpinBox:focus, QLineEdit:focus {{ border-color: {accent}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{
    background-color: {surface}; color: {fg};
    border: 1px solid {border}; selection-background-color: {sel};
    selection-color: {sel_fg};
    outline: 0;
}}
QSpinBox::up-button, QSpinBox::down-button {{ width: 14px; border: none; background: {btn}; }}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {{ background: {btn_hover}; }}
QTableWidget {{
    background-color: {bg}; alternate-background-color: {surface};
    gridline-color: {btn}; color: {fg};
    selection-background-color: {sel}; selection-color: {sel_fg};
    border: 1px solid {border}; border-radius: {r4};
}}
QTableWidget::item {{ padding: 2px; }}
QHeaderView::section {{
    background-color: {surface}; color: {muted};
    padding: 6px 8px; border: none;
    border-right: 1px solid {border}; border-bottom: 1px solid {border};
    font-weight: 600; text-transform: uppercase; font-size: 10px;
    letter-spacing: 0.5px;
}}
QHeaderView::section:last {{ border-right: none; }}
QTabWidget::pane {{ border: 1px solid {border}; border-radius: {r4}; background: {bg}; top: -1px; }}
QTabBar::tab {{
    background: {surface}; color: {muted};
    padding: 7px 18px; border: 1px solid {border};
    border-bottom: none; border-top-left-radius: {r4}; border-top-right-radius: {r4};
    margin-right: 2px;
}}
QTabBar::tab:selected {{ background: {bg}; color: {fg}; border-color: {border}; }}
QTabBar::tab:hover:!selected {{ color: {fg}; }}
QTextEdit {{
    background-color: {bg}; color: {fg};
    border: 1px solid {border}; border-radius: {r4};
    selection-background-color: {sel}; selection-color: {sel_fg};
}}
QStatusBar {{ background-color: {surface}; color: {muted}; border-top: 1px solid {border}; }}
QStatusBar::item {{ border: none; }}
QSplitter::handle {{
    background-color: {surface};
    border: 1px solid {border};
    border-radius: 3px;
}}
QSplitter::handle:horizontal {{ width: {splitter_handle}; margin: 0 3px; }}
QSplitter::handle:vertical {{ height: {splitter_handle}; margin: 3px 0; }}
QSplitter::handle:hover {{ background-color: {btn_hover}; border-color: {accent}; }}
QMessageBox, QInputDialog {{ background-color: {surface}; }}
QMessageBox QLabel, QInputDialog QLabel {{ color: {fg}; }}
QScrollBar:vertical {{ background: {bg}; width: 12px; border: none; }}
QScrollBar::handle:vertical {{ background: {border}; border-radius: {r5}; min-height: 20px; }}
QScrollBar::handle:vertical:hover {{ background: {muted}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: {bg}; height: 12px; border: none; }}
QScrollBar::handle:horizontal {{ background: {border}; border-radius: {r5}; min-width: 20px; }}
QScrollBar::handle:horizontal:hover {{ background: {muted}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
""".format(**c)


def load_presets():
    """
    Return (presets, warning).

    A damaged file is renamed, never overwritten, so its presets can still be recovered.
    Raises OSError if the file exists but can't be read or renamed.
    """
    try:
        raw = PRESETS_FILE.read_bytes()
    except FileNotFoundError:
        return {}, None
    try:
        presets = json.loads(raw.decode("utf-8"))
        if not isinstance(presets, dict) or not all(isinstance(p, dict) for p in presets.values()):
            raise ValueError("unexpected contents")
        return presets, None
    except ValueError as exc:
        damaged = PRESETS_FILE.with_name(f"presets.damaged-{time.strftime('%Y%m%d-%H%M%S')}.json")
        os.replace(PRESETS_FILE, damaged)
        return {}, (
            f"Your saved presets couldn't be read ({exc}).\n\n"
            f"The damaged file was kept as:\n{damaged}"
        )


def save_presets(presets):
    """Write presets so that a crash part-way leaves the old file intact."""
    partial = PRESETS_FILE.with_name(PRESETS_FILE.name + ".tmp")
    with open(partial, "w", encoding="utf-8") as f:
        json.dump(presets, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(partial, PRESETS_FILE)


def _allowed_priority_colors():
    return {color.upper() for _name, color in PRIORITY_COLOR_OPTIONS}


def _validated_priority_colors(colors):
    allowed = _allowed_priority_colors()
    try:
        normalized = [str(color).upper() for color in colors]
    except TypeError:
        return None
    if len(normalized) != MAX_PRIORITY:
        return None
    if len(set(normalized)) != MAX_PRIORITY:
        return None
    if any(color not in allowed for color in normalized):
        return None
    return normalized


def _normalize_priority_colors(colors):
    return _validated_priority_colors(colors) or list(DEFAULT_PRIORITY_COLORS)


def _load_priority_colors(settings):
    raw = settings.value("priority_colors", "")
    if not raw:
        return list(DEFAULT_PRIORITY_COLORS)
    try:
        return _normalize_priority_colors(json.loads(str(raw)))
    except Exception:
        return list(DEFAULT_PRIORITY_COLORS)


def model_status(load_errors):
    """Status bar (kind, text, details) for the models that failed to load."""
    if not load_errors:
        return "ready", "Models loaded · Ready to optimize", ""
    details = "\n".join(load_errors.values())
    if len(load_errors) == 3:
        return "warning", "Models unavailable · Ready, using built-in search", details
    names = " or ".join(load_errors)
    return "warning", f"Ready · No {names} model, using built-in search for those ships", details


class ModelLoader(QThread):
    ready = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            from ensemble_inference import EnsembleRouter
            router = EnsembleRouter(base_dir=str(RESOURCE_ROOT))
            router.load_models()
            self.ready.emit(router)
        except Exception as e:
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")


class PackingCancelled(Exception):
    """Raised between boxes to stop a packing run."""


class PackingWorker(QThread):
    done = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    progress = Signal(int)  # percent of boxes processed

    def __init__(self, router, ship_grids, manifest):
        super().__init__()
        self.router = router
        self.ship_grids = ship_grids
        self.manifest = manifest
        self._percent = None

    def run(self):
        try:
            result = self.router.route_manifest(
                self.ship_grids, self.manifest, diagnose=True, on_step=self._on_step)
            self.done.emit(result)
        except PackingCancelled:
            self.cancelled.emit()
        except Exception as e:
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")

    def _on_step(self, boxes_done, total_boxes):
        if self.isInterruptionRequested():
            raise PackingCancelled
        percent = boxes_done * 100 // total_boxes
        if percent != self._percent:
            self._percent = percent
            self.progress.emit(percent)


class CompressibleLabel(QLabel):
    """Single-line label that reduces its font before allowing text clipping."""

    def __init__(self, text="", minimum_pixel_size=9, parent=None):
        self.minimum_pixel_size = minimum_pixel_size
        self.base_pixel_size = 12
        self._fitted_pixel_size = None
        super().__init__(text, parent)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setToolTip(text)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)
        self._fit_text()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_text()

    def _fit_text(self):
        available = self.contentsRect().width()
        if available <= 0:
            return
        font = QFont(self.font())
        pixel_size = self.base_pixel_size
        while pixel_size > self.minimum_pixel_size:
            font.setPixelSize(pixel_size)
            if QFontMetrics(font).horizontalAdvance(self.text()) <= available:
                break
            pixel_size -= 1
        if pixel_size != self._fitted_pixel_size:
            self._fitted_pixel_size = pixel_size
            self.setStyleSheet(f"font-size: {pixel_size}px;")


class CargoTable(QTableWidget):
    COLUMNS = ["SCU Type", "Qty", "P", "Volume", ""]
    capacity_changed = Signal()

    def __init__(self):
        super().__init__(0, len(self.COLUMNS))
        self.setHorizontalHeaderLabels(self.COLUMNS)
        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.setAlternatingRowColors(True)
        h = self.horizontalHeader()
        h.setSectionResizeMode(0, QHeaderView.Stretch)
        for column in range(1, 5):
            h.setSectionResizeMode(column, QHeaderView.Fixed)
        self.setColumnWidth(1, 48)
        self.setColumnWidth(2, 48)
        self.setColumnWidth(3, 62)
        self.setColumnWidth(4, 30)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.verticalHeader().setDefaultSectionSize(36)
        self.verticalHeader().setVisible(False)

    def add_row(self, scu_type="1 SCU", quantity=1, priority=1):
        row = self.rowCount()
        self.insertRow(row)

        combo = QComboBox()
        combo.addItems(list(SCU_DEFINITIONS.keys()))
        combo.setCurrentText(scu_type)
        combo.setMinimumWidth(0)
        combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        combo.currentTextChanged.connect(self._on_row_changed)
        self.setCellWidget(row, 0, combo)

        qty_spin = QSpinBox()
        qty_spin.setRange(1, 999)
        qty_spin.setValue(quantity)
        qty_spin.setMinimumWidth(0)
        qty_spin.valueChanged.connect(self._on_row_changed)
        self.setCellWidget(row, 1, qty_spin)

        prio_spin = QSpinBox()
        prio_spin.setRange(1, MAX_PRIORITY)
        prio_spin.setValue(priority)
        prio_spin.setPrefix("P")
        prio_spin.setMinimumWidth(0)
        prio_spin.valueChanged.connect(self._on_row_changed)
        self.setCellWidget(row, 2, prio_spin)

        vol_item = QTableWidgetItem()
        vol_item.setFlags(Qt.ItemIsEnabled)
        vol_item.setTextAlignment(Qt.AlignCenter)
        self.setItem(row, 3, vol_item)

        remove_btn = QToolButton()
        remove_btn.setObjectName("row_remove")
        remove_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TrashIcon))
        remove_btn.setToolTip("Remove this cargo row")
        remove_btn.setAutoRaise(True)
        remove_btn.setFixedSize(24, 24)
        remove_btn.clicked.connect(
            lambda _checked=False, button=remove_btn: self._remove_button_row(button)
        )
        self.setCellWidget(row, 4, remove_btn)
        self._update_row_volume(row)

        self.capacity_changed.emit()

    def _remove_button_row(self, button):
        for row in range(self.rowCount()):
            if self.cellWidget(row, 4) is button:
                self.removeRow(row)
                self.capacity_changed.emit()
                return

    def _on_row_changed(self):
        sender = self.sender()
        for r in range(self.rowCount()):
            for c in range(3):
                if self.cellWidget(r, c) is sender:
                    self._update_row_volume(r)
                    break
        self.capacity_changed.emit()

    def _update_row_volume(self, row):
        combo = self.cellWidget(row, 0)
        qty = self.cellWidget(row, 1)
        if not combo or not qty:
            return
        unit = SCU_DEFINITIONS.get(combo.currentText(), {}).get("volume", 0)
        total = unit * qty.value()
        item = self.item(row, 3)
        if item:
            item.setText(f"{total} SCU")

    def total_volume(self):
        total = 0
        for r in range(self.rowCount()):
            combo = self.cellWidget(r, 0)
            qty = self.cellWidget(r, 1)
            if combo and qty:
                unit = SCU_DEFINITIONS.get(combo.currentText(), {}).get("volume", 0)
                total += unit * qty.value()
        return total

    def total_items(self):
        return sum(self.cellWidget(r, 1).value() for r in range(self.rowCount())
                   if self.cellWidget(r, 1))

    def remove_selected(self):
        rows = sorted({idx.row() for idx in self.selectedIndexes()}, reverse=True)
        for r in rows:
            self.removeRow(r)
        self.capacity_changed.emit()

    def duplicate_selected(self):
        rows = sorted({idx.row() for idx in self.selectedIndexes()})
        for r in rows:
            scu = self.cellWidget(r, 0).currentText()
            q = self.cellWidget(r, 1).value()
            p = self.cellWidget(r, 2).value()
            self.add_row(scu, q, p)

    def set_priority_selected(self, priority):
        rows = sorted({idx.row() for idx in self.selectedIndexes()})
        if not rows:
            return False
        for r in rows:
            self.cellWidget(r, 2).setValue(priority)
        return True

    def move_selected(self, delta):
        rows = sorted({idx.row() for idx in self.selectedIndexes()})
        if not rows:
            return
        if delta < 0 and rows[0] == 0:
            return
        if delta > 0 and rows[-1] == self.rowCount() - 1:
            return
        ordered = rows if delta < 0 else list(reversed(rows))
        for r in ordered:
            self._swap_rows(r, r + delta)
        # Reselect moved rows
        self.clearSelection()
        for r in rows:
            self.selectRow(r + delta)

    def _swap_rows(self, a, b):
        scu_a = self.cellWidget(a, 0).currentText()
        q_a = self.cellWidget(a, 1).value()
        p_a = self.cellWidget(a, 2).value()
        scu_b = self.cellWidget(b, 0).currentText()
        q_b = self.cellWidget(b, 1).value()
        p_b = self.cellWidget(b, 2).value()
        self.cellWidget(a, 0).setCurrentText(scu_b)
        self.cellWidget(a, 1).setValue(q_b)
        self.cellWidget(a, 2).setValue(p_b)
        self.cellWidget(b, 0).setCurrentText(scu_a)
        self.cellWidget(b, 1).setValue(q_a)
        self.cellWidget(b, 2).setValue(p_a)

    def to_manifest(self):
        return [
            {
                "scu_type": self.cellWidget(r, 0).currentText(),
                "quantity": self.cellWidget(r, 1).value(),
                "priority": self.cellWidget(r, 2).value(),
            }
            for r in range(self.rowCount())
        ]

    def clear_all(self):
        while self.rowCount():
            self.removeRow(0)
        self.capacity_changed.emit()


class MainWindow(QMainWindow):
    SETTINGS_ORG = APP_ORG
    SETTINGS_APP = APP_NAME

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Star Citizen Cargo Optimizer v{APP_VERSION}")
        self.resize(1200, 800)

        self.settings = QSettings(self.SETTINGS_ORG, self.SETTINGS_APP)
        self.router = None
        self.loader = None
        self.worker = None
        self.ships_data = self._load_ships()
        self.presets = {}
        self._presets_loaded = False
        self._load_presets_at_startup()
        self._viewer_messages_ready = False

        self.theme_style = str(self.settings.value("theme_style", "modern"))
        self.theme_palette = str(self.settings.value("theme_palette", "default"))
        if self.theme_style not in THEME_STYLES:
            self.theme_style = "modern"
        if self.theme_palette not in THEME_PALETTES:
            self.theme_palette = "default"
        self.priority_colors = _load_priority_colors(self.settings)
        self._apply_app_theme()

        self._build_ui()
        self._refresh_preset_combo()
        self._restore_state()
        self._start_model_load()

    def _load_presets_at_startup(self):
        try:
            self.presets, warning = load_presets()
            self._presets_loaded = True
        except OSError as exc:
            warning = f"Your saved presets couldn't be opened:\n{exc}"
        if warning:
            # Wait for the window to appear, so the message isn't shown on its own.
            QTimer.singleShot(0, lambda: QMessageBox.warning(self, "Presets", warning))

    def _load_ships(self):
        try:
            with open(SHIPS_FILE, "r") as f:
                return json.load(f)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load ships_cargo_grids.json:\n{e}")
            return {"ships": []}

    def _build_ui(self):
        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 6)
        root.setSpacing(8)

        # Top row: ship + presets + status indicator
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        # Ship
        ship_box = QGroupBox("Ship")
        ship_layout = QVBoxLayout(ship_box)
        ship_layout.setContentsMargins(8, 4, 8, 8)
        self.ship_combo = QComboBox()
        ship_names = sorted(s["name"] for s in self.ships_data.get("ships", []))
        self.ship_combo.addItems(ship_names)
        self.ship_combo.currentTextChanged.connect(self._on_ship_changed)
        ship_layout.addWidget(self.ship_combo)
        self.grid_info = QLabel("")
        self.grid_info.setObjectName("hint")
        self.grid_info.setWordWrap(True)
        ship_layout.addWidget(self.grid_info)
        top_row.addWidget(ship_box, 2)

        # Presets
        preset_box = QGroupBox("Presets")
        preset_layout = QVBoxLayout(preset_box)
        preset_layout.setContentsMargins(8, 4, 8, 8)
        self.preset_combo = QComboBox()
        preset_layout.addWidget(self.preset_combo)
        preset_btns = QHBoxLayout()
        preset_btns.setSpacing(4)
        load_btn = QPushButton("Load")
        load_btn.clicked.connect(self._on_load_preset)
        save_btn = QPushButton("Save…")
        save_btn.clicked.connect(self._on_save_preset)
        del_btn = QPushButton("Delete")
        del_btn.setObjectName("danger")
        del_btn.clicked.connect(self._on_delete_preset)
        preset_btns.addWidget(load_btn)
        preset_btns.addWidget(save_btn)
        preset_btns.addWidget(del_btn)
        preset_layout.addLayout(preset_btns)
        top_row.addWidget(preset_box, 2)

        # Theme — applies to the whole app (Qt chrome + 3D viewer, kept in sync)
        theme_box = QGroupBox("Theme")
        theme_layout = QVBoxLayout(theme_box)
        theme_layout.setContentsMargins(8, 4, 8, 8)
        theme_layout.setSpacing(4)
        self.style_combo = QComboBox()
        for key in THEME_STYLES:
            self.style_combo.addItem(THEME_STYLE_LABELS[key], key)
        self.style_combo.setToolTip("Rendering style — Modern or chunky 8-Bit")
        self.palette_combo = QComboBox()
        for key in THEME_PALETTES:
            self.palette_combo.addItem(THEME_PALETTE_LABELS.get(key, key), key)
        self.palette_combo.setToolTip("Color palette inspired by ship manufacturers")
        self._sync_theme_combos()
        self.style_combo.currentIndexChanged.connect(self._on_theme_picked)
        self.palette_combo.currentIndexChanged.connect(self._on_theme_picked)
        theme_layout.addWidget(self.style_combo)
        theme_layout.addWidget(self.palette_combo)
        top_row.addWidget(theme_box, 1)

        root.addLayout(top_row)

        # Cargo + viewer split
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setHandleWidth(SPLITTER_HANDLE_WIDTH)

        # Cargo pane
        cargo_box = QGroupBox("Cargo Manifest")
        cargo_box.setMinimumWidth(SPLITTER_CARGO_MIN_WIDTH)
        cargo_layout = QVBoxLayout(cargo_box)
        cargo_layout.setContentsMargins(8, 4, 8, 8)
        cargo_layout.setSpacing(6)

        self.cargo_table = CargoTable()
        self.cargo_table.add_row()
        self.cargo_table.capacity_changed.connect(self._update_capacity_label)
        cargo_layout.addWidget(self.cargo_table, 1)

        # Compact command grid remains usable at the cargo pane's minimum width.
        bar1 = QGridLayout()
        bar1.setSpacing(4)
        add_btn = QPushButton("Add Row")
        add_btn.clicked.connect(lambda: self.cargo_table.add_row())
        rm_btn = QPushButton("Remove Selected")
        rm_btn.clicked.connect(self.cargo_table.remove_selected)
        dup_btn = QPushButton("Duplicate")
        dup_btn.clicked.connect(self.cargo_table.duplicate_selected)
        clear_btn = QPushButton("Clear All")
        clear_btn.setObjectName("danger")
        clear_btn.clicked.connect(self._on_clear_cargo)
        up_btn = QToolButton()
        up_btn.setText("▲")
        up_btn.setToolTip("Move selected rows up")
        up_btn.clicked.connect(lambda: self.cargo_table.move_selected(-1))
        dn_btn = QToolButton()
        dn_btn.setText("▼")
        dn_btn.setToolTip("Move selected rows down")
        dn_btn.clicked.connect(lambda: self.cargo_table.move_selected(1))
        bar1.addWidget(add_btn, 0, 0)
        bar1.addWidget(dup_btn, 0, 1)
        bar1.addWidget(up_btn, 0, 2)
        bar1.addWidget(dn_btn, 0, 3)
        bar1.addWidget(rm_btn, 1, 0, 1, 2)
        bar1.addWidget(clear_btn, 1, 2, 1, 2)
        cargo_layout.addLayout(bar1)

        bar2 = QHBoxLayout()
        bar2.setSpacing(4)
        bar2.addWidget(QLabel("Set P:"))
        for p in range(1, MAX_PRIORITY + 1):
            b = QToolButton()
            b.setText(f"P{p}")
            b.setToolTip(f"Set priority {p} for selected rows")
            b.clicked.connect(lambda _checked=False, prio=p: self._on_bulk_priority(prio))
            bar2.addWidget(b)
        bar2.addStretch()
        cargo_layout.addLayout(bar2)

        self.capacity_label = CompressibleLabel("Total: 0 SCU")
        self.capacity_label.setObjectName("capacity_ok")
        self.capacity_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        cargo_layout.addWidget(self.capacity_label)

        hint = QLabel(
            "Tip: same-priority rows cluster together (easier to unload). "
            "Drag the splitter to resize panels."
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        cargo_layout.addWidget(hint)

        self.splitter.addWidget(cargo_box)

        # Results: 3D View + Summary tabs
        results_tabs = QTabWidget()
        results_tabs.setMinimumWidth(SPLITTER_RESULTS_MIN_WIDTH)
        self.viewer = QWebEngineView()
        # Viewer settings sync: the page title is used as a small message bus.
        self.viewer.titleChanged.connect(self._on_viewer_title_changed)
        self.viewer.loadFinished.connect(self._on_viewer_loaded)
        self.viewer.load(QUrl.fromLocalFile(str(VIEWER_HTML)))
        results_tabs.addTab(self.viewer, "3D View")
        self.results_view = QTextEdit()
        self.results_view.setReadOnly(True)
        self.results_view.setFont(QFont("Consolas", 10))
        results_tabs.addTab(self.results_view, "Summary")
        self.splitter.addWidget(results_tabs)
        self.splitter.setSizes([500, 700])

        root.addWidget(self.splitter, 1)

        # Optimize button
        self.optimize_btn = QPushButton("OPTIMIZE PACKING")
        self.optimize_btn.setObjectName("optimize_btn")
        self.optimize_btn.setToolTip("Run the cargo packing optimizer for the selected ship and manifest")
        self.optimize_btn.setCursor(Qt.PointingHandCursor)
        self.optimize_btn.setEnabled(False)
        self.optimize_btn.clicked.connect(self._on_optimize)
        self.optimize_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        root.addWidget(self.optimize_btn)

        self.optimize_progress = QProgressBar()
        self.optimize_progress.setObjectName("optimize_progress")
        self.optimize_progress.setTextVisible(True)
        self.optimize_progress.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("danger")
        self.cancel_btn.setToolTip("Stop packing and keep the previous result")
        self.cancel_btn.clicked.connect(self._on_cancel_packing)
        busy_row = QHBoxLayout()
        busy_row.setSpacing(8)
        busy_row.addWidget(self.optimize_progress, 1)
        busy_row.addWidget(self.cancel_btn)
        root.addLayout(busy_row)
        self._set_packing_busy(False)

        # Status bar with model indicator
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status_dot = QLabel("●")
        self.status_dot.setObjectName("status_dot_loading")
        self.status_text = CompressibleLabel("Loading models…", minimum_pixel_size=8)
        self.status.addWidget(self.status_dot)
        self.status.addWidget(self.status_text, 1)

        if ship_names:
            self._on_ship_changed(ship_names[0])
        self._update_capacity_label()

    def _restore_state(self):
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        sizes = self.settings.value("splitter")
        if sizes:
            try:
                self.splitter.setSizes([int(x) for x in sizes])
            except Exception:
                pass

    def closeEvent(self, event):
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("splitter", self.splitter.sizes())
        # Qt aborts the process if a thread is destroyed while it's still running.
        self.hide()
        for thread in (self.loader, self.worker):
            if thread is not None and thread.isRunning():
                thread.requestInterruption()
                thread.wait(15000)
        super().closeEvent(event)

    def _palette(self):
        return THEME_PALETTES.get(self.theme_palette, THEME_PALETTES["default"])

    def _apply_app_theme(self):
        app = QApplication.instance()
        if app:
            app.setStyleSheet(build_qss(self.theme_style, self.theme_palette))
        # Re-render rich-text labels that embed palette colors inline.
        if hasattr(self, "ship_combo"):
            self._on_ship_changed(self.ship_combo.currentText())

    def _set_theme(self, style, palette, from_viewer=False):
        """Single entry point for theme changes, wherever they originate:
        the app's Theme box, the viewer's Style/Palette pickers (via the
        page-title channel), or the saved setting at startup."""
        if style not in THEME_STYLES or palette not in THEME_PALETTES:
            return
        changed = (style, palette) != (self.theme_style, self.theme_palette)
        self.theme_style = style
        self.theme_palette = palette
        self._sync_theme_combos()
        if not changed:
            return
        self.settings.setValue("theme_style", style)
        self.settings.setValue("theme_palette", palette)
        self._apply_app_theme()
        if not from_viewer:
            self._push_theme_to_viewer()

    def _sync_theme_combos(self):
        if not hasattr(self, "style_combo"):
            return
        for combo, key in ((self.style_combo, self.theme_style),
                           (self.palette_combo, self.theme_palette)):
            idx = combo.findData(key)
            if idx >= 0 and idx != combo.currentIndex():
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)

    def _on_theme_picked(self):
        self._set_theme(self.style_combo.currentData(), self.palette_combo.currentData())

    def _push_theme_to_viewer(self):
        if not hasattr(self, "viewer"):
            return
        js = (f"window.setTheme && window.setTheme("
              f"{json.dumps(self.theme_style)}, {json.dumps(self.theme_palette)});")
        self.viewer.page().runJavaScript(js)

    def _push_priority_colors_to_viewer(self):
        if not hasattr(self, "viewer"):
            return
        js = f"window.setPriorityColors && window.setPriorityColors({json.dumps(self.priority_colors)});"
        self.viewer.page().runJavaScript(js)

    def _on_viewer_loaded(self, ok):
        if ok:
            self._push_theme_to_viewer()
            self._push_priority_colors_to_viewer()
            self._viewer_messages_ready = True

    def _on_viewer_title_changed(self, title):
        title = str(title)
        if title.startswith("sc-theme|"):
            if not self._viewer_messages_ready:
                return
            parts = title.split("|", 2)
            if len(parts) == 3:
                self._set_theme(parts[1], parts[2], from_viewer=True)
            return
        if title.startswith("sc-priority-colors|"):
            try:
                raw = unquote(title.split("|", 1)[1])
                colors = _validated_priority_colors(json.loads(raw))
            except Exception:
                colors = None
            if not colors or colors == self.priority_colors:
                return
            self.priority_colors = colors
            self.settings.setValue("priority_colors", json.dumps(colors))
            self._set_status("ready", "Priority colors updated")

    def _selected_ship(self):
        name = self.ship_combo.currentText()
        for s in self.ships_data.get("ships", []):
            if s["name"] == name:
                return s
        return None

    def _on_ship_changed(self, _name):
        ship = self._selected_ship()
        if not ship:
            self.grid_info.setText("")
            return
        pal = self._palette()
        grids = ship.get("grids", [])
        total_vol = sum(grid_usable_volume(g) for g in grids)
        parts = [f"<b style='color:{pal['fg']}'>{len(grids)}</b> grid(s) · "
                 f"<b style='color:{pal['accent']}'>{total_vol:g}</b> usable SCU"]
        for g in grids:
            d = g["dimensions"]
            bounding_vol = d[0] * d[1] * d[2]
            usable_vol = grid_usable_volume(g)
            blocked_vol = bounding_vol - usable_vol
            blocked_note = f", {blocked_vol:g} blocked" if blocked_vol > 0 else ""
            parts.append(f"&nbsp;&nbsp;<span style='color:{pal['muted']}'>{g['name']}:</span> "
                         f"{d[0]}×{d[1]}×{d[2]} ({usable_vol:g} usable{blocked_note})")
        self.grid_info.setText("<br>".join(parts))
        self._update_capacity_label()
        self.setWindowTitle(f"Star Citizen Cargo Optimizer v{APP_VERSION} — {ship['name']}")

    def _ship_capacity(self):
        ship = self._selected_ship()
        if not ship:
            return 0
        return sum(grid_usable_volume(g) for g in ship.get("grids", []))

    def _update_capacity_label(self):
        cap = self._ship_capacity()
        total = self.cargo_table.total_volume()
        if cap <= 0:
            self.capacity_label.setText(f"Total: {total} SCU")
            self.capacity_label.setObjectName("capacity_ok")
        else:
            ratio = total / cap
            pct = ratio * 100
            self.capacity_label.setText(f"Total: {total} / {cap:g} SCU ({pct:.0f}%)")
            if total > cap:
                self.capacity_label.setObjectName("capacity_full")
            elif ratio > 0.85:
                self.capacity_label.setObjectName("capacity_warn")
            else:
                self.capacity_label.setObjectName("capacity_ok")
        # Re-apply stylesheet so objectName change takes effect
        self.capacity_label.style().unpolish(self.capacity_label)
        self.capacity_label.style().polish(self.capacity_label)

    def _start_model_load(self):
        self.loader = ModelLoader()
        self.loader.ready.connect(self._on_models_ready)
        self.loader.failed.connect(self._on_models_failed)
        self.loader.start()

    def _on_models_ready(self, router):
        self.router = router
        self._set_packing_busy(False)
        self.optimize_btn.setEnabled(True)
        kind, text, details = model_status(router.load_errors)
        self._set_status(kind, text)
        if details:
            self.status_text.setToolTip(f"{text}\n{details}")

    def _on_models_failed(self, msg):
        self._set_status("error", "Model load failed")
        QMessageBox.critical(self, "Model Load Error", msg)

    def _set_status(self, kind, text):
        # kind in {"loading", "ready", "warning", "error"}
        self.status_dot.setObjectName(f"status_dot_{kind}")
        self.status_dot.style().unpolish(self.status_dot)
        self.status_dot.style().polish(self.status_dot)
        self.status_text.setText(text)

    def _set_packing_busy(self, busy):
        self.optimize_btn.setVisible(not busy)
        self.optimize_progress.setVisible(busy)
        self.cancel_btn.setVisible(busy)
        self.cancel_btn.setEnabled(busy)
        self.optimize_progress.setRange(0, 100)
        self.optimize_progress.setValue(0)
        self.optimize_progress.setFormat("Packing cargo... %p%")

    def _on_cancel_packing(self):
        self.cancel_btn.setEnabled(False)
        self.optimize_progress.setFormat("Cancelling...")
        self.worker.requestInterruption()

    def _refresh_preset_combo(self):
        self.preset_combo.clear()
        self.preset_combo.addItems(sorted(self.presets.keys()))

    def _store_presets(self, change):
        """Apply change(presets) and save. On failure, report it and keep the old presets."""
        try:
            if not self._presets_loaded:
                # They couldn't be opened at startup. Saving now would erase them, so retry.
                self.presets, warning = load_presets()
                self._presets_loaded = True
                if warning:
                    QMessageBox.warning(self, "Presets", warning)
            updated = dict(self.presets)
            change(updated)
            save_presets(updated)
        except OSError as exc:
            QMessageBox.critical(self, "Presets", f"Your presets weren't saved:\n{exc}")
            return False
        self.presets = updated
        return True

    def _on_save_preset(self):
        name, ok = QInputDialog.getText(self, "Save Preset", "Preset name:")
        name = name.strip()
        if not ok or not name:
            return
        if name in self.presets:
            confirm = QMessageBox.question(
                self, "Overwrite?",
                f"Preset '{name}' already exists. Overwrite?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if confirm != QMessageBox.Yes:
                return
        preset = {
            "ship": self.ship_combo.currentText(),
            "manifest": self.cargo_table.to_manifest(),
        }
        if not self._store_presets(lambda presets: presets.update({name: preset})):
            return
        self._refresh_preset_combo()
        self.preset_combo.setCurrentText(name)
        self._set_status("ready", f"Saved preset '{name}'")

    def _on_load_preset(self):
        name = self.preset_combo.currentText()
        if not name or name not in self.presets:
            return
        data = self.presets[name]
        ship = data.get("ship")
        if ship:
            idx = self.ship_combo.findText(ship)
            if idx >= 0:
                self.ship_combo.setCurrentIndex(idx)
            else:
                QMessageBox.warning(self, "Ship Missing",
                                    f"Ship '{ship}' from preset not found. Keeping current ship.")
        self.cargo_table.clear_all()
        for row in data.get("manifest", []):
            self.cargo_table.add_row(
                scu_type=row.get("scu_type", "1 SCU"),
                quantity=int(row.get("quantity", 1)),
                priority=int(row.get("priority", 1)),
            )
        self._set_status("ready", f"Loaded preset '{name}'")

    def _on_delete_preset(self):
        name = self.preset_combo.currentText()
        if not name or name not in self.presets:
            return
        confirm = QMessageBox.question(
            self, "Delete?", f"Delete preset '{name}'?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return
        if not self._store_presets(lambda presets: presets.pop(name, None)):
            return
        self._refresh_preset_combo()
        self._set_status("ready", f"Deleted preset '{name}'")

    def _on_clear_cargo(self):
        if self.cargo_table.rowCount() == 0:
            return
        confirm = QMessageBox.question(
            self, "Clear all cargo?", "Remove all rows from the manifest?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if confirm == QMessageBox.Yes:
            self.cargo_table.clear_all()

    def _on_bulk_priority(self, p):
        if not self.cargo_table.set_priority_selected(p):
            self._set_status("ready", "Select rows first to set priority")

    def _on_optimize(self):
        ship = self._selected_ship()
        if not ship:
            QMessageBox.warning(self, "No Ship", "Select a ship first.")
            return
        manifest = self.cargo_table.to_manifest()
        if not manifest:
            QMessageBox.warning(self, "No Cargo", "Add at least one cargo row.")
            return
        ship_grids = [serialize_grid(g) for g in ship["grids"]]

        self.optimize_btn.setEnabled(False)
        self._set_packing_busy(True)
        self._set_status("loading", "Optimizing…")

        if self.worker is not None:
            self.worker.wait()
        self.worker = PackingWorker(self.router, ship_grids, manifest)
        self.worker.done.connect(self._on_pack_done)
        self.worker.failed.connect(self._on_pack_failed)
        self.worker.cancelled.connect(self._on_pack_cancelled)
        self.worker.progress.connect(self.optimize_progress.setValue)
        self.worker.start()

    def _on_pack_done(self, result):
        self._set_packing_busy(False)
        self.optimize_btn.setEnabled(True)
        sr = result.get("metrics", {}).get("success_rate", 0) * 100
        ut = result.get("metrics", {}).get("volume_utilization", 0) * 100
        text = f"Done · SR {sr:.1f}% · Util {ut:.1f}%"
        if result.get("routing", {}).get("problem"):
            self._set_status("warning", f"{text} · Built-in search, no model")
        else:
            self._set_status("ready", text)
        self.results_view.setPlainText(self._format_result(result))
        self._push_to_viewer(result)

    def _push_to_viewer(self, result):
        payload = {
            "ship_grids": result.get("ship_grids", []),
            "placements": result.get("placements", []),
            "unplaced_items": result.get("unplaced_items", []),
            "metrics": result.get("metrics", {}),
        }
        data_json = json.dumps(payload, default=float)
        js = (
            "(function(){"
            "  if (!window.__rendererReady) {"
            "    return 'not-ready: ' + (window.__err || 'loadPacking undefined');"
            "  }"
            f"  try {{ window.loadPacking({data_json}); return 'ok'; }}"
            "  catch (e) { return 'err: ' + (e.message || e); }"
            "})();"
        )
        def _cb(msg):
            if msg != 'ok':
                print(f"[viewer] {msg}", flush=True)
                self._set_status("error", f"3D view: {msg}")
        self.viewer.page().runJavaScript(js, 0, _cb)

    def _on_pack_cancelled(self):
        self._set_packing_busy(False)
        self.optimize_btn.setEnabled(True)
        self._set_status("ready", "Packing cancelled")

    def _on_pack_failed(self, msg):
        self._set_packing_busy(False)
        self.optimize_btn.setEnabled(True)
        self._set_status("error", "Packing failed")
        QMessageBox.critical(self, "Packing Error", msg)

    def _format_result(self, result):
        lines = []
        metrics = result.get("metrics", {})
        sr = metrics.get("success_rate", 0) * 100
        util = metrics.get("volume_utilization", 0) * 100
        placed = len(result.get("placements", []))
        unplaced = result.get("unplaced_items", [])

        lines.append("=" * 60)
        lines.append(f"Success rate:       {sr:.1f}% ({placed} placed)")
        lines.append(f"Volume utilization: {util:.1f}%")
        lines.append(f"Unplaced items:     {len(unplaced)}")
        routing = result.get("routing")
        if routing:
            if routing["model"]:
                lines.append(f"Packed by:          {routing['model']} model")
            elif routing["problem"]:
                lines.append("Packed by:          built-in search")
                lines.append(f"The {routing['expected_model']} model for this ship couldn't be used:")
                lines.append(f"  {routing['problem']}")
            else:
                lines.append(f"Packed by:          built-in search (beat the {routing['expected_model']} model on this load)")
        lines.append("=" * 60)

        by_grid = {}
        for p in result.get("placements", []):
            by_grid.setdefault(p["grid_name"], []).append(p)

        for grid_name, items in by_grid.items():
            lines.append(f"\n[Grid: {grid_name}]  {len(items)} items")
            items.sort(key=lambda x: (x["priority"], x["position"][1]))
            for p in items:
                pos = p["position"]
                dims = p["dimensions"]
                lines.append(
                    f"  P{p['priority']}  {p['scu_type']:>8}  "
                    f"pos=({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f})  "
                    f"dims=({dims[0]:.0f}×{dims[1]:.0f}×{dims[2]:.0f})"
                )

        if unplaced:
            lines.append("\n[Unplaced]")
            for u in unplaced:
                lines.append(f"  P{u['priority']}  {u['scu_type']}")

        diag = result.get("diagnostics")
        if diag:
            missed = diag.get("missed_placements", [])
            repaired = diag.get("repaired_placements", [])
            truly = diag.get("skipped_items", [])
            if missed or repaired or truly:
                lines.append("\n" + "=" * 60)
                lines.append("DIAGNOSTICS")
                lines.append("=" * 60)
            if repaired:
                if routing and not routing["model"]:
                    lines.append(f"\n{len(repaired)} item(s) only fit out of priority order:")
                else:
                    lines.append(f"\nFallback placed {len(repaired)} item(s) the model would have skipped:")
                for r in repaired:
                    priority_note = " [placed out of priority order]" if r.get("priority_relaxed") else ""
                    lines.append(
                        f"  item#{r['item_idx']} dims={r['dims']} P{r['priority']} "
                        f"-> placed at {r['feasible_position']} on '{r['grid_name']}' "
                        f"(rot={r['rotation']}){priority_note}"
                    )
            if missed:
                lines.append(f"\nMER tracking missed {len(missed)} feasible placement(s):")
                for m in missed:
                    lines.append(
                        f"  item#{m['item_idx']} dims={m['dims']} P{m['priority']} "
                        f"→ could fit at {m['feasible_position']} on '{m['grid_name']}' (rot={m['rotation']})"
                    )
            if truly:
                lines.append(f"\nNo-fit given current layout (upstream packing likely suboptimal): {len(truly)}")
                for s in truly:
                    lines.append(f"  item#{s['item_idx']} dims={s['dims']} P{s['priority']}")

        return "\n".join(lines)


def main():
    if sys.platform == "win32" and not getattr(sys, "frozen", False):
        # Run from source, the taskbar would group the window under Python and show its icon.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"{APP_ORG}.{APP_NAME}")
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(APP_ICON)))
    app.setApplicationName("Star Citizen Cargo Optimizer")
    app.setStyle("Fusion")
    win = MainWindow()  # applies the saved theme's stylesheet app-wide
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
