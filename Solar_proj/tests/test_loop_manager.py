import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from core import loop_manager


@pytest.fixture
def isolated_loop(tmp_path):
    root = tmp_path / "project"
    captures = root / "captures"
    captures.mkdir(parents=True)
    loop_manager.set_paths(root, captures)
    yield captures
    loop_manager.set_paths(
        Path(__file__).resolve().parents[2],
        Path(__file__).resolve().parents[2] / "captures",
    )


def test_status_parses_running_and_stale_pids(isolated_loop):
    status_file = isolated_loop / "status.json"
    status_file.write_text(
        '{"mode":"dry","decision":"NO_ACTION","p_dusty":0.1}',
        encoding="utf-8",
    )
    pid_file = isolated_loop / "loop.pid"
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    current = loop_manager.status()
    assert current["state"] in {"running", "stale"}
    pid_file.write_text("999999999", encoding="utf-8")
    assert loop_manager.status()["state"] == "stale"


def test_setting_validation():
    assert loop_manager.validate_settings("Dry", 1, 60)
    assert loop_manager.validate_settings("Dry", 3601, 60)
    assert loop_manager.validate_settings("Dry", 300, 59)
    assert loop_manager.validate_settings("Live", 300, 60)


def test_image_path_validation_and_live_refusal(isolated_loop):
    root = isolated_loop.parent
    photo = root / "own_photos" / "test.jpg"
    photo.parent.mkdir(parents=True, exist_ok=True)
    photo.write_bytes(b"test")

    assert loop_manager.validate_image_path(str(photo)) is None
    assert loop_manager.validate_image_path("/tmp/outside.jpg")
    bad_type = root / "own_photos" / "test.txt"
    bad_type.write_text("test", encoding="utf-8")
    assert loop_manager.validate_image_path(str(bad_type))

    assert loop_manager.start("Live", 300, 60, image_path=str(photo))["error"]


def test_start_appends_image_argument(isolated_loop, monkeypatch):
    root = isolated_loop.parent
    photo = root / "own_photos" / "test.png"
    photo.parent.mkdir(parents=True, exist_ok=True)
    photo.write_bytes(b"test")
    loop_manager.set_paths(root, isolated_loop)

    captured = {}

    class FakeProcess:
        pid = 424242

        def poll(self):
            return None

    def fake_popen(args, **kwargs):
        captured["args"] = args
        pid_calls["value"] = 424242
        return FakeProcess()

    pid_calls = {"value": None}
    monkeypatch.setattr(loop_manager.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(loop_manager, "_read_pid", lambda: pid_calls["value"])
    monkeypatch.setattr(loop_manager, "_pid_is_full_loop", lambda pid: True)

    result = loop_manager.start("Dry", 300, 60, image_path=str(photo))
    assert result["ok"] is True
    assert captured["args"][captured["args"].index("--image") + 1] == str(photo.resolve())


def test_unexpected_exit_helper(isolated_loop):
    log = isolated_loop / "loop.log"
    log.write_text("camera error\n", encoding="utf-8")
    assert "camera error" in loop_manager.unexpected_exit_log(True, False, "stopped")
    assert loop_manager.unexpected_exit_log(True, True, "stopped") is None
    assert loop_manager.unexpected_exit_log(False, False, "stopped") is None


def test_clean_request_written_only_when_running(isolated_loop, monkeypatch):
    assert loop_manager.clean_now()["ok"] is False

    pid_file = isolated_loop / "loop.pid"
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    monkeypatch.setattr(loop_manager, "_cmdline", lambda pid: "python app/full_loop.py")
    monkeypatch.setattr(loop_manager.os, "kill", lambda pid, sig=None: None)
    assert loop_manager.status()["state"] == "running"
    assert loop_manager.clean_now()["ok"] is True
    request = isolated_loop / "clean_now.request"
    assert request.is_file()
    request.unlink()
    pid_file.unlink()


def test_integration_full_loop_dry_image(tmp_path):
    root = Path(__file__).resolve().parents[2]
    captures = root / "captures"
    photo = root / "own_photos" / "outdoor" / "outdoor2_heavy" / "my_photo-252.jpg"
    assert photo.is_file()

    captures.mkdir(parents=True, exist_ok=True)
    log_path = captures / "loop.log"
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", "app/full_loop.py",
             "--dry", "--image", str(photo), "--interval", "2", "--cooldown", "60"],
            cwd=root, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    loop_manager.set_paths(root, captures)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if loop_manager._read_pid() == process.pid:
            break
        time.sleep(0.1)
    assert loop_manager._read_pid() == process.pid

    process_pid = process.pid
    deadline = time.monotonic() + 10
    status_file = captures / "status.json"
    while time.monotonic() < deadline:
        if status_file.is_file():
            break
        time.sleep(0.1)

    assert status_file.is_file()
    stop_result = loop_manager.stop()
    assert stop_result["ok"], stop_result
    assert loop_manager.status()["state"] != "running"
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pytest.fail("Full loop process did not exit after SIGINT")
    if loop_manager.status()["state"] == "stale":
        loop_manager.remove_stale_pid()
    try:
        os.kill(process_pid, 0)
    except (ProcessLookupError, PermissionError):
        return
    pytest.fail("Full loop process is still alive")
