"""Safe, file-only readers for the deployed dashboard."""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
LATEST_IMAGE_FILENAME = "latest.png"
EVAL_HEADERS = ("file", "true", "score")


def captures_path(captures_dir: str | Path | None = None) -> Path:
    if captures_dir is not None:
        return Path(captures_dir).expanduser()
    return Path(os.environ.get("SOLAR_CAPTURES_DIR", ROOT / "captures")).expanduser()


def _parse_time(value: Any) -> datetime | None:
    if value is None or not str(value).strip():
        return None
    text = str(value).strip()
    try:
        timestamp = float(text)
    except ValueError:
        timestamp = None
    if timestamp is not None and math.isfinite(timestamp):
        try:
            return datetime.fromtimestamp(timestamp, timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone() if parsed.tzinfo is None else parsed


def _age_seconds_precise(value: Any, now: datetime | None = None) -> float | None:
    timestamp = _parse_time(value)
    if timestamp is None:
        return None
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.astimezone()
    return max(0.0, (current - timestamp).total_seconds())


def age_seconds(value: Any, now: datetime | None = None) -> int | None:
    age = _age_seconds_precise(value, now)
    return int(age) if age is not None else None


def format_age(seconds: int | float | None) -> str:
    try:
        age = float(seconds)
    except (TypeError, ValueError, OverflowError):
        return "no data yet"
    if not math.isfinite(age):
        return "no data yet"
    age = max(0, age)
    if age < 3600:
        return f"{int(age // 60)} min ago"
    if age < 86400:
        return f"{int(age // 3600)} h ago"
    days = int(age // 86400)
    return f"{days} {'day' if days == 1 else 'days'} ago"


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            reader = csv.reader(handle)
            raw_headers = next(reader, None)
            if not raw_headers:
                return []
            headers = [header.strip() for header in raw_headers]
            if not any(headers):
                return []
            outcome_index = next(
                (index for index, header in enumerate(headers)
                 if header.casefold() == "outcome"),
                None,
            )
            rows = []
            for raw_row in reader:
                if not any(cell.strip() for cell in raw_row):
                    continue
                if (
                    outcome_index is not None
                    and len(raw_row) > len(headers)
                    and outcome_index + 1 < len(raw_row)
                    and raw_row[outcome_index].strip().upper() == "REJECT"
                    and raw_row[outcome_index + 1].strip().upper() in {"COOLDOWN", "LIMIT"}
                ):
                    raw_row[outcome_index:outcome_index + 2] = [
                        f"{raw_row[outcome_index].strip()},{raw_row[outcome_index + 1].strip()}"
                    ]
                raw_row = (raw_row + [""] * len(headers))[:len(headers)]
                rows.append(dict(zip(headers, (cell.strip() for cell in raw_row))))
            return rows
    except (OSError, UnicodeError, csv.Error):
        return []


def read_status(
    captures_dir: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    path = captures_path(captures_dir) / "status.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}

    fields = (
        "time", "p_dusty", "decision", "mode", "loop_state",
        "last_clean_time", "last_clean_outcome", "voltage_v", "current_ma",
        "power_mw", "reading_time",
    )
    result = {field: data.get(field) for field in fields}
    for field in ("p_dusty", "voltage_v", "current_ma", "power_mw"):
        try:
            number = float(result[field]) if result[field] not in (None, "") else None
        except (TypeError, ValueError, OverflowError):
            number = None
        if number is not None and not math.isfinite(number):
            number = None
        if field == "p_dusty" and number is not None and not 0 <= number <= 1:
            number = None
        result[field] = number
    precise_age = _age_seconds_precise(result["time"], now)
    result["time_age_seconds"] = int(precise_age) if precise_age is not None else None
    result["timestamp_stale"] = precise_age is None or precise_age > 60
    result["reading_age_seconds"] = age_seconds(result["reading_time"], now)
    result["has_data"] = bool(data)
    result["stale"] = (
        result["timestamp_stale"]
        or str(result["loop_state"] or "").strip().casefold() != "running"
    )
    return result


def read_cleanings(captures_dir: str | Path | None = None) -> list[dict[str, str]]:
    return _read_csv(captures_path(captures_dir) / "cleanings.csv")


def read_decisions(captures_dir: str | Path | None = None) -> list[dict[str, str]]:
    return _read_csv(captures_path(captures_dir) / "decisions.csv")


def read_checks(captures_dir: str | Path | None = None) -> list[dict[str, str]]:
    return _read_csv(captures_path(captures_dir) / "checks.csv")


def list_eval_files(captures_dir: str | Path | None = None) -> list[Path]:
    folder = captures_path(captures_dir)
    try:
        paths = [path for path in folder.glob("eval_*.csv") if path.is_file()]
    except OSError:
        return []

    def modified(path: Path) -> tuple[float, str]:
        try:
            return path.stat().st_mtime, path.name
        except OSError:
            return 0.0, path.name

    return sorted(paths, key=modified, reverse=True)


def read_eval(
    eval_file: str | Path | None = None,
    captures_dir: str | Path | None = None,
) -> list[dict[str, str]]:
    folder = captures_path(captures_dir)
    if eval_file is None:
        files = list_eval_files(folder)
        if not files:
            return []
        path = files[0]
    else:
        path = Path(eval_file).expanduser()
        if not path.is_absolute():
            path = folder / path
    return _read_csv(path)


def tail_log(
    captures_dir: str | Path | None = None,
    lines: int = 200,
) -> str:
    if lines <= 0:
        return ""
    try:
        with (captures_path(captures_dir) / "loop.log").open(
            "r", encoding="utf-8", errors="replace"
        ) as handle:
            return "".join(deque(handle, maxlen=lines)).rstrip("\n")
    except OSError:
        return ""


def latest_image_path(captures_dir: str | Path | None = None) -> Path | None:
    path = captures_path(captures_dir) / LATEST_IMAGE_FILENAME
    try:
        return path if path.is_file() else None
    except OSError:
        return None


def read_threshold(config_path: str | Path | None = None) -> float:
    path = Path(config_path) if config_path is not None else ROOT / "app" / "config.py"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0.50
    match = re.search(
        r"^\s*DUSTY_THRESHOLD\s*=\s*([0-9]+(?:\.[0-9]*)?|\.[0-9]+)",
        text,
        re.MULTILINE,
    )
    if not match:
        return 0.50
    try:
        threshold = float(match.group(1))
    except ValueError:
        return 0.50
    return threshold if math.isfinite(threshold) and 0 <= threshold <= 1 else 0.50


def read_model_name(source_path: str | Path | None = None) -> str:
    path = (
        Path(source_path)
        if source_path is not None
        else ROOT / "app" / "capture_check.py"
    )
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "unknown"
    assignment = re.search(
        r"^\s*MODEL_PATH\s*=\s*(.+)$",
        text,
        re.MULTILINE,
    )
    if assignment is None:
        return "unknown"
    candidates = re.findall(r"""['"]([^'"]+)['"]""", assignment.group(1))
    for candidate in reversed(candidates):
        filename = Path(candidate).name
        if filename.casefold().endswith((".pt", ".pth")):
            return filename
    return "unknown"


def model_metrics(
    records: list[dict[str, Any]],
    threshold: float = 0.50,
) -> dict[str, Any]:
    try:
        threshold = float(threshold)
    except (TypeError, ValueError, OverflowError):
        threshold = 0.50
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        threshold = 0.50

    samples = []
    for row in records:
        label = str(row.get("true", "")).strip().casefold()
        try:
            score = float(row.get("score"))
        except (TypeError, ValueError, OverflowError):
            continue
        if (
            label not in {"clean", "dusty"}
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            continue
        samples.append((label, score))

    matrix = {
        "clean": {"clean": 0, "dusty": 0},
        "dusty": {"clean": 0, "dusty": 0},
    }

    def predicted(score: float, cutoff: float) -> str:
        return "dusty" if score >= cutoff else "clean"

    for label, score in samples:
        matrix[label][predicted(score, threshold)] += 1

    sweep = []
    for step in range(3, 10):
        cutoff = step / 10
        misses = sum(label == "dusty" and score < cutoff for label, score in samples)
        false_alarms = sum(label == "clean" and score >= cutoff for label, score in samples)
        sweep.append({
            "threshold": cutoff,
            "misses": misses,
            "false_alarms": false_alarms,
        })

    correct = matrix["clean"]["clean"] + matrix["dusty"]["dusty"]
    return {
        "count": len(samples),
        "accuracy": correct / len(samples) if samples else None,
        "confusion_matrix": matrix,
        "threshold_sweep": sweep,
    }


def log_banners(log_text: str) -> list[dict[str, str]]:
    text = log_text.casefold()
    banners = []
    rules = (
        ("could not open port", "error", "ESP32 not connected"),
        ("cannot open camera", "error", "Camera error"),
        ("reject,cooldown", "warning", "Cleaning rejected: cooldown"),
        ("reject,limit", "warning", "Cleaning rejected: limit"),
        ("timeout", "error", "Cleaning timed out"),
    )
    for needle, level, message in rules:
        if needle in text:
            banners.append({"level": level, "message": message})
    return banners
