import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CAPTURE_DIR = ROOT / "captures"
PID_FILE = CAPTURE_DIR / "loop.pid"
LOG_FILE = CAPTURE_DIR / "loop.log"
STATUS_FILE = CAPTURE_DIR / "status.json"
REQUEST_FILE = CAPTURE_DIR / "clean_now.request"
SERIAL_DEVICE = "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_A5069RR4-if00-port0"


def set_paths(root: Path = ROOT, captures_dir: Path | None = None) -> None:
    global ROOT, CAPTURE_DIR, PID_FILE, LOG_FILE, STATUS_FILE, REQUEST_FILE
    ROOT = Path(root)
    CAPTURE_DIR = Path(captures_dir) if captures_dir is not None else ROOT / "captures"
    PID_FILE = CAPTURE_DIR / "loop.pid"
    LOG_FILE = CAPTURE_DIR / "loop.log"
    STATUS_FILE = CAPTURE_DIR / "status.json"
    REQUEST_FILE = CAPTURE_DIR / "clean_now.request"


def validate_settings(mode: str, interval: int, cooldown: int) -> str | None:
    if interval < 2 or interval > 3600:
        return "Interval must be between 2 and 3600 seconds."
    if cooldown < 60:
        return "Cooldown must be at least 60 seconds."
    if mode == "Live" and not os.path.exists(SERIAL_DEVICE):
        return f"Live mode requires the configured device: {SERIAL_DEVICE}"
    return None


def _read_pid() -> int | None:
    try:
        return int(PID_FILE.read_text(encoding="utf-8").strip())
    except (FileNotFoundError, OSError, ValueError):
        return None


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return raw.replace(b"\0", b" ").decode("utf-8", errors="replace")
    except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
        return ""


def _pid_is_full_loop(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return "full_loop.py" in _cmdline(pid)


def status() -> dict:
    pid = _read_pid()
    if pid is not None and not _pid_is_full_loop(pid):
        try:
            os.kill(pid, 0)
            alive_without_loop = True
        except (ProcessLookupError, PermissionError):
            alive_without_loop = False
        if alive_without_loop:
            return {"state": "stale", "pid": pid, "uptime": None, "status": {}}
        return {"state": "stale", "pid": pid, "uptime": None, "status": {}}
    if pid is not None:
        uptime = None
        try:
            started = Path(f"/proc/{pid}/stat").read_text().split()[21]
            ticks = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
            system_uptime = float(Path("/proc/uptime").read_text().split()[0])
            uptime = max(0, int(system_uptime - int(started) / ticks))
        except (OSError, IndexError, ValueError):
            pass
        status_data = {}
        try:
            status_data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            pass
        cmdline = _cmdline(pid)
        if "--image" in cmdline:
            try:
                status_data["test_image"] = cmdline.split("--image", 1)[1].strip().split()[0]
            except IndexError:
                pass
        return {"state": "running", "pid": pid, "uptime": uptime, "status": status_data}
    return {"state": "stopped", "pid": None, "uptime": None, "status": {}}


def remove_stale_pid() -> str:
    current = status()
    if current["state"] != "stale":
        return "There is no stale PID file."
    try:
        PID_FILE.unlink()
        return "Stale PID file removed."
    except FileNotFoundError:
        return "Stale PID file already removed."
    except OSError as error:
        return f"Could not remove stale PID file: {error}"


def _tail_log(lines: int = 30) -> str:
    try:
        entries = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(entries[-lines:])
    except (FileNotFoundError, OSError):
        return ""


def validate_image_path(image_path: str | None) -> str | None:
    if image_path is None:
        return None
    try:
        path = Path(image_path).expanduser().resolve()
        project_root = ROOT.resolve()
        path.relative_to(project_root)
    except (OSError, ValueError):
        return "Test image must be inside the project folder."
    if not path.is_file():
        return "Test image does not exist."
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        return "Test image must end in .jpg, .jpeg or .png."
    return None


def start(mode: str, interval: int, cooldown: int, preset: str | None = None,
          image_path: str | None = None) -> dict:
    error = validate_settings(mode, interval, cooldown)
    if error:
        return {"ok": False, "error": error}
    if image_path:
        if mode == "Live":
            return {"ok": False, "error": "Test images are not allowed in Live mode."}
        error = validate_image_path(image_path)
        if error:
            return {"ok": False, "error": error}
    if status()["state"] == "running":
        return {"ok": False, "error": "Full loop is already running."}
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    args = [
        sys.executable, "-u", "app/full_loop.py",
        "--interval", str(interval), "--cooldown", str(cooldown),
    ]
    if mode == "Dry":
        args.append("--dry")
    if image_path:
        args.extend(["--image", str(Path(image_path).expanduser().resolve())])
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    with LOG_FILE.open("a", encoding="utf-8") as log:
        log.write(f"=== start {stamp} {' '.join(args)} ===\n")
        process = subprocess.Popen(
            args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        pid = _read_pid()
        if pid == process.pid and _pid_is_full_loop(pid):
            if preset == "Demo" or mode == "Demo":
                _start_watchdog(process.pid)
            return {"ok": True, "pid": pid}
        if process.poll() is not None:
            tail = _tail_log(30)
            return {"ok": False, "error": tail or f"Process exited with code {process.returncode}."}
        time.sleep(0.1)
    if process.poll() is not None:
        tail = _tail_log(30)
        return {"ok": False, "error": tail or f"Process exited with code {process.returncode}."}
    return {"ok": False, "error": "Loop did not create a usable PID within 10 seconds."}


def _start_watchdog(pid: int) -> None:
    code = (
        "import os,signal,time,sys\n"
        "time.sleep(600)\n"
        "pid=int(sys.argv[1])\n"
        "try:\n"
        " p=open('/proc/%d/cmdline'%pid,'rb').read().replace(b'\\0',b' ').decode('utf-8','replace')\n"
        " q=open('/proc/uptime').read().split()[0]\n"
        "except (OSError,IndexError): raise SystemExit(0)\n"
        "import pathlib\n"
        "try:\n"
        " held=int(pathlib.Path(sys.argv[2]).read_text().strip())\n"
        "except (OSError,ValueError): raise SystemExit(0)\n"
        "if held==pid and 'full_loop.py' in p:\n"
        " os.kill(pid,signal.SIGINT)\n"
    )
    subprocess.Popen(
        [sys.executable, "-c", code, str(pid), str(PID_FILE)],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def stop() -> dict:
    current = status()
    if current["state"] != "running":
        return {"ok": False, "error": "Full loop is not running."}
    pid = current["pid"]
    try:
        os.kill(pid, signal.SIGINT)
    except (ProcessLookupError, PermissionError, OSError) as error:
        return {"ok": False, "error": f"Could not stop the loop: {error}"}
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if not _pid_is_full_loop(pid):
            return {"ok": True, "message": "Full loop stopped."}
        time.sleep(0.25)
    return {
        "ok": False,
        "error": "still stopping, a cleaning may be running",
    }


def clean_now() -> dict:
    if status()["state"] != "running":
        return {"ok": False, "error": "Full loop is not running."}
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    temp = CAPTURE_DIR / f".clean_now.request.{os.getpid()}.tmp"
    temp.write_text("clean\n", encoding="utf-8")
    os.replace(temp, REQUEST_FILE)
    return {"ok": True, "message": "Manual clean request written."}


def log_tail(lines: int = 30) -> str:
    return _tail_log(lines)


def unexpected_exit_log(previous_running: bool, stop_pressed: bool,
                       current_state: str) -> str | None:
    if previous_running and not stop_pressed and current_state != "running":
        tail = _tail_log(15)
        return tail or "Full loop exited unexpectedly. No log lines were available."
    return None
