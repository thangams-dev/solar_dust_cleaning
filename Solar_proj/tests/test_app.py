import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

from ui.common import COLOR_VALUES
from ui.live import _live_badge


PAGES = ("Control", "Live", "History", "Model", "Logs")
CLEANING_FIELDS = (
    "time", "p_dusty", "outcome", "before_V", "before_mA", "before_mW",
    "after_V", "after_mA", "after_mW", "power_change_pct",
)


def _write_sample_captures(captures: Path) -> None:
    captures.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    (captures / "status.json").write_text(json.dumps({
        "time": now,
        "p_dusty": 0.75,
        "decision": "WOULD_CLEAN",
        "mode": "dry",
        "loop_state": "running",
        "last_clean_time": now,
        "last_clean_outcome": "DRY",
        "voltage_v": 5.1,
        "current_ma": 20,
        "power_mw": 102,
        "reading_time": now,
    }), encoding="utf-8")
    Image.new("RGB", (4, 4), COLOR_VALUES["surface-light"]).save(captures / "latest.png")

    with (captures / "cleanings.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CLEANING_FIELDS)
        writer.writeheader()
        writer.writerow({
            "time": now, "p_dusty": "0.75", "outcome": "DRY",
            "before_V": "5.1", "before_mA": "20", "before_mW": "102",
            "after_V": "5.2", "after_mA": "21", "after_mW": "109",
            "power_change_pct": "6.9",
        })
        writer.writerow({
            "time": now, "p_dusty": "0.8", "outcome": "REJECT,COOLDOWN",
        })
    with (captures / "decisions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("time", "status", "brightness", "p_dusty_mean",
                        "label", "decision", "note"),
        )
        writer.writeheader()
        writer.writerow({
            "time": now, "status": "ok", "brightness": "120",
            "p_dusty_mean": "0.75", "label": "dusty", "decision": "WAIT",
        })
    with (captures / "checks.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("time", "brightness", "status", "p_dusty_frames",
                        "p_dusty_mean", "label"),
        )
        writer.writeheader()
        writer.writerow({
            "time": now, "brightness": "120", "status": "ok",
            "p_dusty_frames": "0.75", "p_dusty_mean": "0.75", "label": "dusty",
        })
    with (captures / "eval_sample.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("file", "true", "score"))
        writer.writeheader()
        writer.writerows([
            {"file": "clean/a.jpg", "true": "clean", "score": "0.1"},
            {"file": "dusty/a.jpg", "true": "dusty", "score": "0.9"},
        ])
    (captures / "loop.log").write_text(
        "could not open port\nREJECT,COOLDOWN\n", encoding="utf-8"
    )


def test_live_badge_distinguishes_stopped_and_stale():
    assert _live_badge("stopped", False) == ("Loop stopped", True)
    assert _live_badge("stale", False) == ("Stale", True)
    assert _live_badge("running", True) == ("Stale", True)
    assert _live_badge("running", False) == ("Running", False)


def test_dashboard_pages_render_with_sample_and_missing_files(tmp_path, monkeypatch):
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    for with_samples in (True, False):
        captures = tmp_path / ("sample-captures" if with_samples else "empty-captures")
        captures.mkdir()
        if with_samples:
            _write_sample_captures(captures)
        monkeypatch.setenv("SOLAR_CAPTURES_DIR", str(captures))
        monkeypatch.delenv("SOLAR_LEGACY", raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))

        for page in PAGES:
            app = AppTest.from_file(str(app_path), default_timeout=15).run()
            assert not app.exception
            labels = app.radio(key="navigation").options
            assert tuple(label.split("  ", 1)[1] for label in labels) == PAGES
            if page != "Control":
                app.radio(key="navigation").set_value(page).run()
            assert not app.exception
            if page == "Live":
                assert any("Loop stopped" in element.value for element in app.markdown)
            if page in {"Live", "History", "Model"}:
                app.toggle(key="dark_mode").set_value(True).run()
                assert not app.exception
