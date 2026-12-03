from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from typing import Any


DECISIONS = {
    "NO_ACTION": "The panel looks clean. Nothing to do.",
    "WAIT_CONFIRM 1/2": (
        "Dust seen once. It needs 2 dusty checks in a row, to avoid false alarms."
    ),
    "WAIT_CONFIRM": (
        "Dust seen once. It needs 2 dusty checks in a row, to avoid false alarms."
    ),
    "WOULD_CLEAN (confirmed)": (
        "Dust seen twice in a row. A cleaning is triggered (in dry run nothing moves)."
    ),
    "WOULD_CLEAN (manual)": "You pressed Clean Now.",
    "WAIT_COOLDOWN": "A cleaning was just decided. It waits before the next one.",
    "SKIP (dark)": (
        "Camera picture too dark. Check the camera view and lighting, "
        "or choose a test image (dry run)."
    ),
    "SKIP (...)": "This check was skipped. The reason is in brackets.",
}

OUTCOMES = {
    "DONE": "The brush finished its 3 passes.",
    "DRY": "Dry run. The request was logged, nothing was sent to the brush.",
    "REJECT,COOLDOWN": "The ESP32 refused: too soon after the last cleaning.",
    "REJECT,LIMIT": "The ESP32 refused: the hourly cleaning limit is reached.",
    "TIMEOUT": "The ESP32 did not answer within 90 seconds.",
    "NO_SENSOR_DATA": "No voltage or current reading, so the cleaning was skipped.",
}

TERMS = {
    "p_dusty": (
        "The AI's confidence that the panel is dusty, from 0 (clean) to 1 (dusty). "
        "{threshold:.2f} or more counts as dusty."
    ),
    "Threshold": (
        "The dusty cut-off, read from app/config.py (currently {threshold:.2f})."
    ),
    "Dry run vs Live": (
        "Dry run only decides and logs; nothing moves. Live sends real cleaning "
        "commands, so the brush moves; it needs the ESP32 plugged in."
    ),
    "Presets": (
        "Normal checks every 5 min, with 30 min between cleanings. Demo checks "
        "every 5 s, with 60 s between cleanings. Demo stops after 10 min and "
        "needs demo firmware. Custom uses your own numbers."
    ),
    "Test image": "Use a saved photo instead of the camera (dry run only).",
    "Clean Now": (
        "Asks the running loop to clean once. It skips the AI check, but the "
        "ESP32 still enforces its minimum gap and hourly limit."
    ),
    "Power": (
        "Measured by the ESP32 current sensor. Shown only when the panel is "
        "connected to a load; otherwise power is not measured."
    ),
    "Uptime": "How long the loop has been running.",
    "PID": "The loop's process number. It can help with support.",
}

PAGE_TEXT = {
    "Control": {
        "title": "Control",
        "what": "Start or stop the loop, choose a preset, and choose a run mode.",
    },
    "Live": {
        "title": "Live",
        "what": "See the latest picture, decision, loop state, and power readings.",
    },
    "History": {
        "title": "History",
        "what": "Review past cleaning requests and dusty scores.",
    },
    "Model": {
        "title": "Model",
        "what": "See how the AI scored held-out clean and dusty photos.",
    },
    "Logs": {
        "title": "Logs",
        "what": "Read recent loop messages and look for errors.",
    },
    "Help": {
        "title": "Help",
        "what": "Learn how the system works and what its messages mean.",
    },
}

METRIC_HELP = {
    "PID": TERMS["PID"],
    "Uptime": TERMS["Uptime"],
    "Mode": TERMS["Dry run vs Live"],
    "Decision": "The latest result from the camera check.",
    "Voltage": "The panel's voltage from the latest sensor reading.",
    "Current": "The panel's current from the latest sensor reading.",
    "Power": TERMS["Power"],
    "Last clean time": "When the last cleaning request finished or was refused.",
    "Last clean outcome": "What happened to the last cleaning request.",
    "Total cleans": "All cleaning requests recorded in the history file.",
    "DONE": OUTCOMES["DONE"],
    "Rejects": "Requests refused by the ESP32.",
    "Accuracy": "The share of held-out photos the AI classified correctly.",
}

CLEANING_TABLE_COLUMNS = (
    ("time", "Time", "When the cleaning request was recorded."),
    ("p_dusty", "Dust confidence", TERMS["p_dusty"]),
    ("outcome", "Outcome", "Plain words for the result."),
    ("outcome_code", "Code", "The original outcome code from the log."),
    ("before_V", "Before voltage", "Voltage before the cleaning request."),
    ("before_mA", "Before current", "Current before the cleaning request."),
    ("before_mW", "Before power", "Power before the cleaning request."),
    ("after_V", "After voltage", "Voltage after the cleaning request."),
    ("after_mA", "After current", "Current after the cleaning request."),
    ("after_mW", "After power", "Power after the cleaning request."),
    ("power_change_pct", "Power change", "Change in measured power."),
)

CONFUSION_COLUMNS = (
    ("True class", "The known class of each photo."),
    ("Predicted clean", "Photos the AI called clean."),
    ("Predicted dusty", "Photos the AI called dusty."),
)

SWEEP_COLUMNS = (
    ("Cut-off", "The p_dusty value counted as dusty."),
    ("Dust missed", "Dusty photos called clean at this cut-off."),
    ("False alarms", "Clean photos called dusty at this cut-off."),
)

GLOSSARY_TABLE_HELP = {
    "Kind": "Whether the row is a decision, outcome, or term.",
    "Code or term": "The short code or name used on the dashboard.",
    "Plain words": "What the code or term means.",
}

HELP_TEXT = {
    "how_it_works_title": "How it works",
    "how_it_works": (
        "Camera takes a picture -> AI scores it -> two dusty checks in a row -> "
        "ESP32 moves the brush -> power is measured before and after."
    ),
    "demo_title": "How to run a demo",
    "demo_steps": (
        "Plug in the ESP32 and camera.",
        "Open Control and choose the Demo preset.",
        "Turn Live mode on.",
        "Press Start.",
        "Put sand on the panel, then watch Live and History.",
        "Press Stop.",
    ),
    "glossary_title": "Glossary",
    "troubleshooting_title": "Troubleshooting",
    "troubleshooting": (
        ("Loop stops right after Start", "Check the camera and ESP32. Read Logs."),
        ("SKIP (dark)", DECISIONS["SKIP (dark)"]),
        ("REJECT,COOLDOWN", "Wait 60 s before trying again."),
        ("power not measured", "Connect the panel to a load."),
        ("Stale data", "The loop is stopped or its status has stopped updating."),
    ),
    "model_meaning_title": "What does this mean?",
    "confusion_help": (
        "Rows are the true class. Columns are what the AI said. The diagonal is "
        "correct. A false alarm is clean called dusty. A missed dust is dusty "
        "called clean."
    ),
    "sweep_help": "See how the mistakes change when the dusty cut-off changes.",
    "histogram_help": (
        "Scores for clean photos should sit near 0. Scores for dusty photos "
        "should sit near 1."
    ),
    "history_help": (
        "DRY rows are dry runs. Power comparisons appear only when both readings "
        "were measured."
    ),
}

TABLE_HELP = {
    "confusion": {
        "True class": CONFUSION_COLUMNS[0][1],
        "Predicted clean": CONFUSION_COLUMNS[1][1],
        "Predicted dusty": CONFUSION_COLUMNS[2][1],
    },
    "sweep": {
        "threshold": SWEEP_COLUMNS[0][1],
        "misses": SWEEP_COLUMNS[1][1],
        "false_alarms": SWEEP_COLUMNS[2][1],
    },
}


def _raw_code(value: Any) -> str:
    if value is None:
        return ""
    try:
        raw = str(value).strip()
    except (TypeError, ValueError):
        return ""
    return "" if raw.casefold() in {"", "none", "null"} else raw


def display_value(value: Any) -> str:
    raw = _raw_code(value)
    if not raw:
        return "—"
    if isinstance(value, float) and math.isfinite(value):
        return f"{value:g}"
    return raw


def decision_description(code: Any, context: Any = None) -> str:
    raw = _raw_code(code)
    if not raw:
        return "—"
    normalized = re.sub(r"\s+", " ", raw).upper()
    context_text = ""
    if isinstance(context, dict):
        context_text = " ".join(str(value) for value in context.values())
    elif context is not None:
        context_text = str(context)
    if normalized == "NO_ACTION":
        return DECISIONS["NO_ACTION"]
    if normalized.startswith("WAIT_CONFIRM"):
        return DECISIONS["WAIT_CONFIRM 1/2"]
    if normalized.startswith("WOULD_CLEAN"):
        variant = "manual" if "MANUAL" in normalized or "MANUAL" in context_text.upper() else "confirmed"
        return DECISIONS[f"WOULD_CLEAN ({variant})"]
    if normalized == "WAIT_COOLDOWN":
        return DECISIONS["WAIT_COOLDOWN"]
    if normalized == "SKIP (DARK)":
        return DECISIONS["SKIP (dark)"]
    if normalized.startswith("SKIP (") and normalized.endswith(")"):
        return DECISIONS["SKIP (...)"]
    return f"{raw} (no description yet)"


def outcome_description(code: Any) -> str:
    raw = _raw_code(code)
    if not raw:
        return "—"
    normalized = re.sub(r"\s*,\s*", ",", raw).upper()
    if normalized in OUTCOMES:
        return OUTCOMES[normalized]
    return f"{raw} (no description yet)"


def code_description(code: Any, kind: str, context: Any = None) -> str:
    if kind.casefold() == "decision":
        return decision_description(code, context)
    if kind.casefold() == "outcome":
        return outcome_description(code)
    raw = _raw_code(code)
    return f"{raw} (no description yet)" if raw else "—"


def term_description(term: str, threshold: float = 0.50) -> str:
    wording = TERMS.get(term)
    if wording is None:
        return f"{term} (no description yet)"
    return wording.format(threshold=threshold)


def glossary_rows(threshold: float = 0.50) -> list[dict[str, str]]:
    rows = [
        {"Kind": "Decision", "Code or term": code, "Plain words": wording}
        for code, wording in DECISIONS.items()
    ]
    rows.extend(
        {"Kind": "Outcome", "Code or term": code, "Plain words": wording}
        for code, wording in OUTCOMES.items()
    )
    rows.extend(
        {
            "Kind": "Term",
            "Code or term": term,
            "Plain words": term_description(term, threshold),
        }
        for term in TERMS
    )
    return rows


def page_summary(loop_state: Any, status: dict[str, Any]) -> str:
    state = _raw_code(loop_state).casefold()
    if state == "stale":
        return "Stale. The loop process has stopped updating. Check Logs."
    if state != "running":
        return "Stopped. Press Start to begin."
    if status.get("timestamp_stale", True):
        return "Stale. The loop is running, but its latest status is old."
    mode = _raw_code(status.get("mode")).casefold()
    if mode == "live":
        return "Live mode: the brush will move. The ESP32 must be connected."
    if mode in {"dry", "dry run", "dry-run"}:
        return "Running in dry-run mode. It only decides and logs; nothing moves."
    return "The loop is running. Its mode is not reported yet."


def format_timestamp(value: Any, now: datetime | None = None) -> str:
    raw = _raw_code(value)
    if not raw:
        return "—"
    parsed = None
    try:
        if isinstance(value, (int, float)) or re.fullmatch(r"\d{10}(?:\.\d+)?", raw):
            epoch = float(raw)
            if math.isfinite(epoch):
                parsed = datetime.fromtimestamp(epoch).astimezone()
        else:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (OverflowError, OSError, TypeError, ValueError):
        for time_format in ("%Y%m%d_%H%M%S", "%Y%m%d"):
            try:
                parsed = datetime.strptime(raw, time_format).astimezone()
                break
            except ValueError:
                continue
    if parsed is None:
        return "—"
    parsed = parsed.astimezone() if parsed.tzinfo else parsed.astimezone()
    current = now or datetime.now().astimezone()
    current = current.astimezone() if current.tzinfo else current.astimezone()
    if parsed.date() == current.date():
        return f"{parsed:%H:%M:%S} today"
    if parsed.date() == (current.date() - timedelta(days=1)):
        return f"yesterday {parsed:%H:%M}"
    return f"{parsed.day} {parsed:%b %H:%M}"
