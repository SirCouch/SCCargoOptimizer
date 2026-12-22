import json
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication

import desktop_app
from desktop_app import MainWindow, PackingWorker, load_presets, model_status, save_presets

APP = QApplication.instance() or QApplication([])
PRESETS = {"Haul": {"ship": "RAFT", "manifest": [{"scu_type": "8 SCU", "quantity": 2, "priority": 1}]}}


@pytest.fixture
def presets_file(tmp_path, monkeypatch):
    path = tmp_path / "presets.json"
    monkeypatch.setattr(desktop_app, "PRESETS_FILE", path)
    return path


def test_presets_round_trip_and_leave_no_partial_file(presets_file):
    assert load_presets() == ({}, None)

    save_presets(PRESETS)

    assert load_presets() == (PRESETS, None)
    assert [path.name for path in presets_file.parent.iterdir()] == ["presets.json"]


@pytest.mark.parametrize("contents", ['{"Haul": {"ship": "RA', "", "[1, 2]", '{"Haul": 3}'])
def test_damaged_presets_are_kept_when_new_ones_are_saved(presets_file, contents):
    presets_file.write_text(contents)

    presets, warning = load_presets()
    save_presets(PRESETS)

    kept = list(presets_file.parent.glob("presets.damaged-*.json"))
    assert presets == {}
    assert [path.read_text() for path in kept] == [contents]
    assert str(kept[0]) in warning


def test_failed_save_keeps_the_old_file(presets_file, monkeypatch):
    save_presets(PRESETS)

    def disk_full(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(desktop_app.json, "dump", disk_full)
    with pytest.raises(OSError):
        save_presets({})

    assert json.loads(presets_file.read_text()) == PRESETS


def test_saving_does_not_erase_presets_that_could_not_be_opened_at_startup(presets_file):
    save_presets(PRESETS)
    window = SimpleNamespace(presets={}, _presets_loaded=False)

    assert MainWindow._store_presets(window, lambda presets: presets.update(New={"ship": "RAFT"}))

    assert set(load_presets()[0]) == {"Haul", "New"}


def test_model_status_reports_what_actually_loaded():
    assert model_status({}) == ("ready", "Models loaded · Ready to optimize", "")

    kind, text, details = model_status({"medium": "medium_actor_model.pt: missing"})
    assert (kind, details) == ("warning", "medium_actor_model.pt: missing")
    assert "medium" in text and "Models loaded" not in text

    kind, text, _details = model_status({"small": "a", "medium": "b", "large": "c"})
    assert kind == "warning" and "Models unavailable" in text


def run_worker(boxes, cancel_after=None):
    """Run a worker on this thread, optionally asking it to stop after some boxes."""
    events, done = [], 0

    def route_manifest(_grids, _manifest, diagnose, on_step):
        nonlocal done
        for done in range(boxes):
            on_step(done, boxes)
        return "result"

    worker = PackingWorker(SimpleNamespace(route_manifest=route_manifest), [], [])
    worker.isInterruptionRequested = lambda: cancel_after is not None and done >= cancel_after
    worker.done.connect(lambda result: events.append(("done", result)))
    worker.cancelled.connect(lambda: events.append(("cancelled", done)))
    worker.failed.connect(lambda message: events.append(("failed", message)))
    worker.progress.connect(lambda percent: events.append(("progress", percent)))
    worker.run()
    return events


def test_worker_reports_progress_once_per_percent():
    events = run_worker(boxes=1000)

    assert events == [("progress", percent) for percent in range(100)] + [("done", "result")]


def test_worker_stops_at_the_next_box_when_cancelled():
    assert run_worker(boxes=1000, cancel_after=25)[-1] == ("cancelled", 25)


def test_summary_names_the_fallback_and_its_reason():
    result = {
        "placements": [], "metrics": {},
        "routing": {"model": None, "expected_model": "large", "problem": "large_actor_model.pt: missing"},
    }
    summary = MainWindow._format_result(None, result)

    assert "built-in search" in summary
    assert "large_actor_model.pt: missing" in summary
    assert "large model" in MainWindow._format_result(None, {
        **result, "routing": {"model": "large", "expected_model": "large", "problem": None}})
    assert "built-in search (beat the large model on this load)" in MainWindow._format_result(None, {
        **result, "routing": {"model": None, "expected_model": "large", "problem": None}})
