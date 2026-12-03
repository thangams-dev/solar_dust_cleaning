import csv
import json
from datetime import datetime, timedelta, timezone

from core.data_files import (
    age_seconds,
    format_age,
    latest_image_path,
    list_eval_files,
    read_model_name,
)
from core.data_files import log_banners, model_metrics, read_checks, read_cleanings
from core.data_files import read_decisions, read_eval, read_status, read_threshold, tail_log


def test_missing_empty_and_malformed_files_return_empty_data(tmp_path):
    assert read_status(tmp_path)["has_data"] is False
    assert read_cleanings(tmp_path) == []
    assert read_decisions(tmp_path) == []
    assert read_checks(tmp_path) == []
    assert read_eval(captures_dir=tmp_path) == []
    assert tail_log(tmp_path) == ""
    assert latest_image_path(tmp_path) is None

    for filename in ("cleanings.csv", "decisions.csv", "checks.csv", "eval_empty.csv"):
        (tmp_path / filename).write_text("", encoding="utf-8")
    (tmp_path / "status.json").write_text("{half", encoding="utf-8")
    assert read_cleanings(tmp_path) == []
    assert read_decisions(tmp_path) == []
    assert read_checks(tmp_path) == []
    assert read_eval(captures_dir=tmp_path) == []
    assert read_status(tmp_path)["has_data"] is False


def test_csv_readers_keep_headers_blank_cells_and_repair_unquoted_rejects(tmp_path):
    (tmp_path / "cleanings.csv").write_text(
        "time,p_dusty,outcome,before_V,before_mA,before_mW,after_V,after_mA,after_mW,power_change_pct\n"
        "2026-12-01T10:00:00,0.8,REJECT,COOLDOWN,5,20,100,5,20,100,0\n"
        "2026-12-01T11:00:00,0.2,DONE,,,,,,,\n"
        "2026-12-01T12:00:00,0.4",
        encoding="utf-8",
    )
    (tmp_path / "decisions.csv").write_text(
        "time,status,brightness,p_dusty_mean,label,decision,note\n"
        "2026-12-01T10:00:00,ok,120,0.8,dusty,WAIT_CONFIRM,\n",
        encoding="utf-8",
    )
    (tmp_path / "checks.csv").write_text(
        "time,brightness,status,p_dusty_frames,p_dusty_mean,label\n"
        "20261201_100000,120,ok,0.8,0.8,dusty\n",
        encoding="utf-8",
    )

    cleanings = read_cleanings(tmp_path)
    assert cleanings[0]["outcome"] == "REJECT,COOLDOWN"
    assert cleanings[1]["before_mW"] == ""
    assert cleanings[2]["p_dusty"] == "0.4"
    assert read_decisions(tmp_path)[0]["p_dusty_mean"] == "0.8"
    assert read_checks(tmp_path)[0]["p_dusty_frames"] == "0.8"


def test_status_age_staleness_and_null_cells(tmp_path):
    now = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)
    payload = {
        "time": (now - timedelta(seconds=60)).isoformat(),
        "p_dusty": None,
        "decision": None,
        "mode": "dry",
        "loop_state": "running",
        "last_clean_time": None,
        "last_clean_outcome": None,
        "voltage_v": None,
        "current_ma": None,
        "power_mw": None,
        "reading_time": None,
    }
    status_path = tmp_path / "status.json"
    status_path.write_text(json.dumps(payload), encoding="utf-8")
    fresh = read_status(tmp_path, now=now)
    assert fresh["time_age_seconds"] == 60
    assert fresh["stale"] is False
    assert fresh["p_dusty"] is None
    assert fresh["voltage_v"] is None

    payload["time"] = (now - timedelta(seconds=60.5)).isoformat()
    status_path.write_text(json.dumps(payload), encoding="utf-8")
    older = read_status(tmp_path, now=now)
    assert older["time_age_seconds"] == 60
    assert older["stale"] is True
    payload["time"] = now.isoformat()
    payload["loop_state"] = "waiting"
    status_path.write_text(json.dumps(payload), encoding="utf-8")
    assert read_status(tmp_path, now=now)["stale"] is True


def test_format_age_uses_minute_hour_and_day_units():
    assert format_age(59) == "0 min ago"
    assert format_age(60) == "1 min ago"
    assert format_age(79975) == "22 h ago"
    assert format_age(86400) == "1 day ago"
    assert format_age(172800) == "2 days ago"
    assert format_age(None) == "no data yet"


def test_eval_accuracy_confusion_and_threshold_sweep(tmp_path):
    path = tmp_path / "eval_tiny.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("file", "true", "score"))
        writer.writeheader()
        writer.writerows([
            {"file": "clean-a.jpg", "true": "clean", "score": "0.1"},
            {"file": "clean-b.jpg", "true": "clean", "score": "0.6"},
            {"file": "dusty-a.jpg", "true": "dusty", "score": "0.4"},
            {"file": "dusty-b.jpg", "true": "dusty", "score": "0.9"},
            {"file": "blank.jpg", "true": "", "score": ""},
        ])

    rows = read_eval(path)
    metrics = model_metrics(rows, threshold=0.50)
    assert metrics["count"] == 4
    assert metrics["accuracy"] == 0.5
    assert metrics["confusion_matrix"] == {
        "clean": {"clean": 1, "dusty": 1},
        "dusty": {"clean": 1, "dusty": 1},
    }
    sweep = metrics["threshold_sweep"]
    assert [row["threshold"] for row in sweep] == [
        0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    ]
    assert [(row["misses"], row["false_alarms"]) for row in sweep] == [
        (0, 1), (0, 1), (1, 1), (1, 1), (1, 0), (1, 0), (1, 0),
    ]
    assert list_eval_files(tmp_path) == [path]


def test_threshold_is_read_from_source_text(tmp_path):
    source = tmp_path / "config.py"
    source.write_text("OTHER = 0.7\nDUSTY_THRESHOLD = 0.50\n", encoding="utf-8")
    assert read_threshold(source) == 0.5
    source.write_text("DUSTY_THRESHOLD = invalid\n", encoding="utf-8")
    assert read_threshold(source) == 0.5


def test_model_name_is_read_from_capture_script_text(tmp_path):
    source = tmp_path / "capture_check.py"
    source.write_text(
        'MODEL_PATH = PROJECT_ROOT / "model" / "model_v4_own.pt"\n',
        encoding="utf-8",
    )
    assert read_model_name(source) == "model_v4_own.pt"

    source.write_text("OTHER_PATH = 'model_v4_own.pt'\n", encoding="utf-8")
    assert read_model_name(source) == "unknown"


def test_log_tail_and_banners_tolerate_missing_files(tmp_path):
    (tmp_path / "loop.log").write_text(
        "\n".join(f"line {index}" for index in range(205))
        + "\ncould not open port\nCannot open camera\n"
        + "REJECT,COOLDOWN\nREJECT,LIMIT\nTIMEOUT\n",
        encoding="utf-8",
    )
    lines = tail_log(tmp_path, lines=200).splitlines()
    assert len(lines) == 200
    assert lines[0] == "line 10"
    assert [banner["message"] for banner in log_banners("\n".join(lines))] == [
        "ESP32 not connected",
        "Camera error",
        "Cleaning rejected: cooldown",
        "Cleaning rejected: limit",
        "Cleaning timed out",
    ]
    assert age_seconds("bad-time") is None
