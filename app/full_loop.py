"""Full loop: camera -> AI -> decide -> CLEAN on the ESP32 -> before/after power.

Run from ~/solar_project with the venv active (close guvcview first):
    python app/full_loop.py --once                 # one real check, clean if dusty
    python app/full_loop.py --once --force         # skip the AI, clean now (tests the hardware loop)
    python app/full_loop.py --once --dry           # decide only, never send CLEAN
    python app/full_loop.py --port /dev/ttyUSB0    # repeat every 5 min

Reads both ESP32 output styles (labeled terminal lines and DATA,... lines).
Needs: pip install pyserial
Stop with Ctrl-C (sends ABORT if a cleaning is running).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import serial

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.auto_check import (  # noqa: E402
    CHECK_INTERVAL_S,
    COOLDOWN_S,
    LATEST_CROP,
    Decider,
    log_decision,
    run_cycle,
)
from app.capture_check import OUTPUT_DIR, load_model  # noqa: E402

CLEAN_LOG = OUTPUT_DIR / "cleanings.csv"
STATUS_LOG = OUTPUT_DIR / "status.json"
PID_LOG = OUTPUT_DIR / "loop.pid"
MANUAL_REQUEST = OUTPUT_DIR / "clean_now.request"
SAMPLE_SECONDS = 10      # power is averaged over this many seconds
SETTLE_SECONDS = 10      # wait after CLEAN_DONE before measuring "after"
CLEAN_WAIT_SECONDS = 90  # max wait for EVT,CLEAN_DONE (firmware aborts at 40 s)

_cleaning_running = False
_esp_link = None


def write_status(p_dusty, decision, mode, loop_state,
                 last_clean_time, last_clean_outcome, esp):
    """Atomically publish the latest loop state for dashboard readers."""
    reading = esp.latest_reading if esp is not None else None
    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "p_dusty": p_dusty,
        "decision": decision,
        "mode": mode,
        "loop_state": loop_state,
        "last_clean_time": last_clean_time,
        "last_clean_outcome": last_clean_outcome,
        "voltage_v": reading["volt"] if reading else None,
        "current_ma": reading["cur"] if reading else None,
        "power_mw": reading["pow"] if reading else None,
        "reading_time": esp.latest_reading_time if esp is not None else None,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = OUTPUT_DIR / f".status.json.{os.getpid()}.tmp"
    temp_path.write_text(json.dumps(row), encoding="utf-8")
    os.replace(temp_path, STATUS_LOG)


def pid_is_live():
    if not PID_LOG.is_file():
        return None
    try:
        pid = int(PID_LOG.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if pid == os.getpid():
        return pid
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return None
    return pid


def remove_pid():
    try:
        if PID_LOG.is_file() and PID_LOG.read_text(encoding="utf-8").strip() == str(os.getpid()):
            PID_LOG.unlink()
    except OSError:
        pass

# DATA,volt,current,power,avg,STATE   or   Vol: x V | Cur: y mA | Pow: z mW | ...
DATA_RE = re.compile(r"^DATA,([-\d.]+),([-\d.]+),([-\d.]+),([-\d.]+),(\w+)")
HUMAN_RE = re.compile(
    r"Vol:\s*([-\d.]+) V \| Cur:\s*([-\d.]+) mA \| Pow:\s*([-\d.]+) mW"
    r" \| Avg10s:\s*([-\d.]+) mW \| (\w+)"
)


class EspLink:
    """Small wrapper around the ESP32 serial port."""

    def __init__(self, port: str, baud: int = 115200) -> None:
        self.ser = serial.Serial(port, baud, timeout=0.5)
        self.latest_reading = None
        self.latest_reading_time = None
        time.sleep(2.0)  # opening the port resets the ESP32
        self.ser.reset_input_buffer()

    def read_line(self) -> str:
        return self.ser.readline().decode("utf-8", errors="ignore").strip()

    def drain(self) -> None:
        """Read and parse every currently available serial line without blocking."""
        while self.ser.in_waiting:
            line = self.read_line()
            if line:
                self.parse_data(line)

    def send(self, command: str) -> None:
        self.ser.write((command + "\n").encode())

    def parse_data(self, line: str) -> dict | None:
        match = DATA_RE.match(line) or HUMAN_RE.search(line)
        if not match:
            return None
        volt, cur, pow_, avg, state = match.groups()
        reading = {
            "volt": float(volt),
            "cur": float(cur),
            "pow": float(pow_),
            "avg": float(avg),
            "state": state,
        }
        self.latest_reading = reading
        self.latest_reading_time = datetime.now().isoformat(timespec="seconds")
        return reading

    def measure(self, seconds: float = SAMPLE_SECONDS) -> dict | None:
        """Average voltage, current and power over a window of fresh samples."""
        self.ser.reset_input_buffer()
        samples = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            data = self.parse_data(self.read_line())
            if data:
                samples.append(data)
        if not samples:
            return None
        return {
            "volt": statistics.mean(s["volt"] for s in samples),
            "cur": statistics.mean(s["cur"] for s in samples),
            "pow": statistics.mean(s["pow"] for s in samples),
            "n": len(samples),
        }

    def clean(self) -> str:
        """Send CLEAN and wait. Returns DONE, or the reject/abort reason."""
        self.ser.reset_input_buffer()
        self.send("CLEAN")
        end = time.monotonic() + CLEAN_WAIT_SECONDS
        while time.monotonic() < end:
            line = self.read_line()
            self.parse_data(line)
            if line.startswith("REJECT,"):
                return line
            if line.startswith("EVT,CLEAN_ABORT"):
                return line
            if line.startswith("EVT,CLEAN_DONE"):
                return "DONE"
        return "TIMEOUT"

    def close(self) -> None:
        self.ser.close()


def log_cleaning(before: dict | None, after: dict | None, outcome: str,
                 p_dusty: float | None) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    change = ""
    if after and before and before["pow"] > 0:
        change = round((after["pow"] - before["pow"]) / before["pow"] * 100, 1)
    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "p_dusty": round(p_dusty, 3) if p_dusty is not None else "",
        "outcome": outcome,
        "before_V": round(before["volt"], 3) if before else "",
        "before_mA": round(before["cur"], 2) if before else "",
        "before_mW": round(before["pow"], 2) if before else "",
        "after_V": round(after["volt"], 3) if after else "",
        "after_mA": round(after["cur"], 2) if after else "",
        "after_mW": round(after["pow"], 2) if after else "",
        "power_change_pct": change,
    }
    is_new = not CLEAN_LOG.is_file()
    with CLEAN_LOG.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    print(f"  power {row['before_mW']} -> {row['after_mW']} mW ({change}%)")


def do_cleaning(esp: EspLink, p_dusty: float | None) -> str:
    global _cleaning_running
    print("  measuring power BEFORE (10 s)...")
    before = esp.measure()
    if before is None:
        print("  no sensor data from the ESP32; cleaning skipped")
        log_cleaning(None, None, "NO_SENSOR_DATA", p_dusty)
        return "NO_SENSOR_DATA"
    print(f"  before: {before['volt']:.2f} V, {before['cur']:.1f} mA, {before['pow']:.1f} mW")

    print("  sending CLEAN...")
    _cleaning_running = True
    try:
        outcome = esp.clean()
    finally:
        _cleaning_running = False
    print(f"  result: {outcome}")
    if outcome != "DONE":
        log_cleaning(before, None, outcome, p_dusty)
        return outcome

    print(f"  waiting {SETTLE_SECONDS} s to settle, then measuring AFTER...")
    time.sleep(SETTLE_SECONDS)
    after = esp.measure()
    log_cleaning(before, after, outcome, p_dusty)
    return outcome


def handle_sigterm(signum, frame) -> None:
    global _cleaning_running
    print("\nSIGTERM received.")
    if _cleaning_running and _esp_link is not None:
        _esp_link.send("ABORT")
    raise SystemExit(128 + signum)


def wait_for_next_check(seconds: float, esp, mode: str,
                        last_clean_time: str | None,
                        last_clean_outcome: str | None,
                        last_p_dusty: float | None,
                        last_decision: str):
    remaining = max(0.0, float(seconds))
    while remaining > 0:
        time.sleep(min(1.0, remaining))
        remaining -= 1.0
        if esp is not None:
            esp.drain()
        write_status(
            last_p_dusty, last_decision, mode, "waiting",
            last_clean_time, last_clean_outcome, esp,
        )
        if MANUAL_REQUEST.is_file():
            try:
                MANUAL_REQUEST.unlink()
            except OSError:
                continue

            decision = "WOULD_CLEAN (manual)"
            print("[manual] clean requested")
            write_status(
                last_p_dusty, decision, mode, "cleaning",
                last_clean_time, last_clean_outcome, esp,
            )
            if esp is None:
                print("  dry mode: manual clean not sent")
                last_clean_time = datetime.now().isoformat(timespec="seconds")
                last_clean_outcome = "DRY"
            else:
                outcome = do_cleaning(esp, last_p_dusty)
                last_clean_time = datetime.now().isoformat(timespec="seconds")
                last_clean_outcome = outcome
            write_status(
                last_p_dusty, decision, mode, "waiting",
                last_clean_time, last_clean_outcome, esp,
            )
            remaining = max(0.0, remaining)
    return last_clean_time, last_clean_outcome


def main() -> None:
    global _esp_link
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_A5069RR4-if00-port0")
    parser.add_argument("--interval", type=float, default=CHECK_INTERVAL_S)
    parser.add_argument("--cooldown", type=float, default=COOLDOWN_S)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--image", type=Path, help="Use a saved photo, no camera")
    parser.add_argument("--force", action="store_true", help="Skip the AI, clean now")
    parser.add_argument("--dry", action="store_true", help="Never send CLEAN")
    arguments = parser.parse_args()

    existing_pid = pid_is_live()
    if existing_pid is not None:
        print(f"Refusing to start: full_loop.py is already running with PID {existing_pid}.")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        MANUAL_REQUEST.unlink()
    except FileNotFoundError:
        pass
    PID_LOG.write_text(str(os.getpid()), encoding="utf-8")
    signal.signal(signal.SIGTERM, handle_sigterm)

    try:
        esp = None if arguments.dry else EspLink(arguments.port)
        _esp_link = esp
        bundle = None if arguments.force else load_model()
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Unable to start full loop: {error}")
        remove_pid()
        return 1
    decider = Decider(arguments.cooldown)
    mode = "dry" if arguments.dry else ("force" if arguments.force else "live")
    last_clean_time = None
    last_clean_outcome = None
    last_p_dusty = None
    print("Full loop. Ctrl-C to stop.")

    try:
        while True:
            if arguments.force:
                result = {"status": "ok", "mean": 1.0, "label": "dusty"}
                decision = "WOULD_CLEAN (forced)"
            else:
                result = run_cycle(bundle, arguments.image)
                decision = decider.update(result)
                if "crop" in result:
                    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(LATEST_CROP), result["crop"])
                log_decision(result, decision)

            p_dusty = result.get("mean") if result["status"] == "ok" else None
            last_p_dusty = p_dusty
            write_status(
                p_dusty, decision, mode, "checking",
                last_clean_time, last_clean_outcome, esp,
            )
            stamp = datetime.now().strftime("%H:%M:%S")
            detail = (
                f"p_dusty {result['mean']:.3f} -> {result['label']}"
                if result["status"] == "ok"
                else result["status"]
            )
            print(f"[{stamp}] {detail} | {decision}")

            if decision.startswith("WOULD_CLEAN"):
                if esp is None:
                    print("  dry mode: CLEAN not sent")
                    write_status(
                        p_dusty, decision, mode, "cleaning",
                        last_clean_time, last_clean_outcome, esp,
                    )
                else:
                    write_status(
                        p_dusty, decision, mode, "cleaning",
                        last_clean_time, last_clean_outcome, esp,
                    )
                    last_clean_outcome = do_cleaning(esp, result.get("mean", 0.0))
                    last_clean_time = datetime.now().isoformat(timespec="seconds")
                write_status(
                    p_dusty, decision, mode, "waiting",
                    last_clean_time, last_clean_outcome, esp,
                )

            if arguments.once:
                break
            write_status(
                p_dusty, decision, mode, "waiting",
                last_clean_time, last_clean_outcome, esp,
            )
            last_clean_time, last_clean_outcome = wait_for_next_check(
                arguments.interval, esp, mode,
                last_clean_time, last_clean_outcome,
                last_p_dusty, decision,
            )
    except KeyboardInterrupt:
        print("\nStopped.")
        if esp is not None:
            esp.send("ABORT")
    finally:
        if esp is not None:
            esp.close()
        remove_pid()


if __name__ == "__main__":
    raise SystemExit(main())
