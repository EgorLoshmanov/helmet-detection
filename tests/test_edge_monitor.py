from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
import http.client
import io
import json
import os
from pathlib import Path
import socket
import sqlite3
import stat
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from firefly_app.__main__ import load_startup_config, main as startup_main
from firefly_app.camera import Camera, Frame, WAITING_FOR_CAMERA
from firefly_app.config import Config, load_config, save_config
from firefly_app.inference import FP16_SHA256, RKNNDetector
from firefly_app.journal import Journal
from firefly_app.monitor import MAX_EPISODE_REASONS, Monitor, Result, WAITING_FOR_INFERENCE, observed_fps
from firefly_app.peripheral import Peripheral
from firefly_app.postprocess import decode, in_roi, letterbox
from firefly_app.safety_state import SafetyState
from firefly_app.web import host_allowed, make_server


class SafetyTests(unittest.TestCase):
    def test_confirmation_and_hysteresis(self):
        machine = SafetyState()
        update = lambda t, violation, fault=None: machine.update(t, violation, fault, 1, 2)
        self.assertEqual(update(0, False), "SAFE")
        self.assertEqual(update(1, True), "PENDING")
        self.assertEqual(update(1.5, False), "SAFE")
        self.assertEqual(update(2, True), "PENDING")
        self.assertEqual(update(3, True), "ALARM")
        self.assertEqual(update(4, False), "ALARM")
        self.assertEqual(update(5, True), "ALARM")
        self.assertEqual(update(6, False), "ALARM")
        self.assertEqual(update(8, False), "SAFE")

    def test_fault_discards_old_confirmation(self):
        machine = SafetyState()
        machine.update(0, True, None, 1, 2)
        self.assertEqual(machine.update(0.9, True, "camera lost", 1, 2), "FAULT")
        self.assertEqual(machine.update(5, True, None, 1, 2), "PENDING")
        self.assertEqual(machine.update(6, True, None, 1, 2), "ALARM")


class ConfigTests(unittest.TestCase):
    def test_invalid_settings(self):
        for values in [{"confidence": float("nan")}, {"confidence": True}, {"roi": [0, 0, 0, 1]},
                       {"roi": [0, 0, 2, 1]}, {"alarm_on_seconds": 0}, {"unexpected": 1}, []]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                Config.from_dict(values)

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            config = Config.from_dict({"roi": [0, 0, 1, 1], "confidence": 0.7})
            save_config(path, config)
            self.assertEqual(load_config(path), config)

    def test_huge_numbers_raise_value_error(self):
        for values in ({"confidence": 10**400}, {"roi": [0, 0, 10**400, 1]}):
            with self.assertRaises(ValueError):
                Config.from_dict(values)

    def test_save_syncs_file_before_replace_and_directory_after(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            original, updated = Config(), Config(confidence=0.6)
            save_config(path, original)
            real_fsync = os.fsync
            synced = []

            def observe_sync(fd):
                is_directory = stat.S_ISDIR(os.fstat(fd).st_mode)
                synced.append(is_directory)
                self.assertEqual(load_config(path), updated if is_directory else original)
                real_fsync(fd)

            with patch("firefly_app.config.os.fsync", side_effect=observe_sync):
                save_config(path, updated)
            self.assertEqual(synced, [False, True] if hasattr(os, "O_DIRECTORY") else [False])
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_corrupt_runtime_settings_are_backed_up(self):
        for broken in (b'{"roi":', b'{"confidence": "bad"}', b'\xff', b'[' * 2000 + b']' * 2000):
            with self.subTest(prefix=broken[:24]), tempfile.TemporaryDirectory() as directory:
                local = Path(directory) / "settings.json"
                fallback = local.with_name("defaults.json")
                local.write_bytes(broken)
                expected = Config(confidence=0.67)
                save_config(fallback, expected)
                warning = io.StringIO()
                with redirect_stderr(warning):
                    self.assertEqual(load_startup_config(local, fallback), expected)
                self.assertIn("Warning:", warning.getvalue())
                self.assertIn(str(fallback), warning.getvalue())
                self.assertFalse(local.exists())
                backup, = local.parent.glob("settings.json.broken-*")
                self.assertEqual(backup.read_bytes(), broken)

    def test_startup_does_not_write_runtime_settings(self):
        # A copy written at startup would outrank every later --config edit.
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "runtime"
            shipped = Path(directory) / "firefly.json"
            for confidence in (0.6, 0.7):
                save_config(shipped, Config(confidence=confidence))
                argv = ["firefly_app", "--demo", "--config", str(shipped), "--data-dir", str(data)]
                with patch("sys.argv", argv), \
                        patch("firefly_app.__main__.Monitor", side_effect=RuntimeError("stop")) as monitor, \
                        self.assertRaisesRegex(RuntimeError, "stop"):
                    startup_main()
                self.assertEqual(monitor.call_args.args[0], Config(confidence=confidence))
                self.assertFalse((data / "settings.json").exists())

    def test_saved_panel_settings_are_announced(self):
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory) / "settings.json"
            fallback = local.with_name("defaults.json")
            save_config(local, Config(confidence=0.8))
            save_config(fallback, Config())
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(load_startup_config(local, fallback), Config(confidence=0.8))
            self.assertIn(f"delete {local}", output.getvalue())


class ConfigureTests(unittest.TestCase):
    def test_slow_save_does_not_hold_the_monitor_lock_or_lose_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            monitor = Monitor(Config(), path / "settings.json", "0", path / "model", FP16_SHA256, path, True)
            saving = threading.Event()

            def slow_save(target, config):
                saving.set()
                time.sleep(0.3)  # an fsync on slow storage
                save_config(target, config)

            try:
                with patch("firefly_app.monitor.save_config", side_effect=slow_save):
                    writers = [threading.Thread(target=monitor.configure, args=(values,))
                               for values in ({"confidence": 0.6}, {"alarm_on_seconds": 3})]
                    writers[0].start()
                    self.assertTrue(saving.wait(1))
                    writers[1].start()
                    # Inference and the supervisor take this lock on every pass.
                    self.assertTrue(monitor.lock.acquire(timeout=0.05), "save held the monitor lock")
                    monitor.lock.release()
                    for writer in writers:
                        writer.join(2)
                settings = monitor.settings()
                self.assertEqual((settings["confidence"], settings["alarm_on_seconds"]), (0.6, 3))
                self.assertEqual(load_config(path / "settings.json").to_dict(), settings)
                self.assertEqual(monitor.config_version, 2)
            finally:
                monitor.journal.close()


class DecodeTests(unittest.TestCase):
    def test_nms_and_coordinate_restoration(self):
        image = np.zeros((360, 640, 3), np.uint8)
        padded, ratio, padding = letterbox(image)
        self.assertEqual(padded.shape, (640, 640, 3))
        raw = np.zeros((1, 6, 8400), np.float32)
        # Two overlapping same-class boxes, one other-class box at the same place.
        raw[0, :, 0] = [320, 320, 100, 80, 0.1, 0.95]
        raw[0, :, 1] = [321, 320, 100, 80, 0.1, 0.9]
        raw[0, :, 2] = [320, 320, 100, 80, 0.85, 0.1]
        results = decode([raw], image.shape[:2], ratio, padding, 0.5, 0.7)
        self.assertEqual(len(results), 2)
        self.assertEqual([r["class_id"] for r in results], [1, 0])
        np.testing.assert_allclose(results[0]["box"], [270, 140, 370, 220])
        self.assertTrue(in_roi(results[0]["box"], image.shape[:2], (0.4, 0.3, 0.6, 0.7)))
        self.assertFalse(in_roi([0, 0, 40, 40], image.shape[:2], (0.4, 0.3, 0.6, 0.7)))

    def test_empty_and_invalid_outputs(self):
        raw = np.zeros((1, 6, 8400), np.float32)
        self.assertEqual(decode([raw], (480, 640), 1, (0, 80), 0.5, 0.7), [])
        with self.assertRaises(ValueError):
            decode([raw[:, :4], raw[:, 4:]], (480, 640), 1, (0, 80), 0.5, 0.7)
        raw[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            decode([raw], (480, 640), 1, (0, 80), 0.5, 0.7)

    def test_model_hash_checked_before_runtime_import(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unaccepted.rknn"
            path.write_bytes(b"not a model")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                RKNNDetector(path, FP16_SHA256)


class JournalTests(unittest.TestCase):
    def test_episodes_retention_and_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            journal = Journal(path, max_events=2)
            first = journal.start("ALARM", "ROI", [], {}, b"snapshot")
            journal.end(first, 1.2, "safe")
            journal.start("FAULT", "camera", [], {}, None)
            third = journal.start("ALARM", "ROI", [], {}, b"new snapshot")
            self.assertEqual(len(journal.recent()), 2)
            self.assertFalse((path / "snapshots" / f"{first}.jpg").exists())
            self.assertEqual(journal.snapshot(third), b"new snapshot")
            journal.close()
            restarted = Journal(path)
            self.assertTrue(all(row["ended_at"] for row in restarted.recent()))
            self.assertEqual(restarted.recent()[0]["end_reason"], "process interrupted")
            restarted.close()

    def test_failed_commit_keeps_pruned_snapshots(self):
        class FailingCommit:
            def __init__(self, db):
                self.db = db

            def __getattr__(self, name):
                return getattr(self.db, name)

            def commit(self):
                raise sqlite3.OperationalError("database or disk is full")

        with tempfile.TemporaryDirectory() as directory:
            journal = Journal(Path(directory), max_events=1)
            try:
                first = journal.start("ALARM", "ROI", [], {}, b"first")
                journal.db = FailingCommit(journal.db)
                with self.assertRaisesRegex(sqlite3.OperationalError, "disk is full"):
                    journal.start("ALARM", "ROI", [], {}, b"second")
                journal.db = journal.db.db
                # The rollback keeps the old row, so its snapshot must still open.
                self.assertEqual([row["id"] for row in journal.recent()], [first])
                self.assertEqual(journal.snapshot(first), b"first")
            finally:
                journal.close()


class PeripheralTests(unittest.TestCase):
    def test_led_fault_pattern_and_sound_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "brightness"
            output = Peripheral(path, None, max_sound=2)
            self.assertTrue(output.update("ALARM", 0))
            self.assertFalse(output.update("ALARM", 2.1))
            self.assertEqual(path.read_text(), "1")
            output.update("FAULT", 3)
            self.assertEqual(path.read_text(), "1")
            output.update("FAULT", 3.5)
            self.assertEqual(path.read_text(), "0")
            self.assertTrue(output.update("ALARM", 4))
            output.close()
            self.assertEqual(path.read_text(), "0")

    def test_uart_keeps_alarm_after_sound_limit(self):
        output = Peripheral(None, None, max_sound=2)
        output.serial = FakeSerial()
        self.assertTrue(output.update("ALARM", 0))
        self.assertTrue(output.update("ALARM", 0.5))  # unchanged, under 1 s: not resent
        self.assertTrue(output.update("ALARM", 1.9))  # unchanged, but due as a heartbeat
        self.assertFalse(output.update("ALARM", 2.5))
        output.update("SAFE", 3)
        self.assertEqual(output.serial.records(), [
            ("ALARM:1", "SOUND:1", "FAULT:0"),
            ("ALARM:1", "SOUND:1", "FAULT:0"),  # periodic heartbeat at 1.9 s
            ("ALARM:1", "SOUND:0", "FAULT:0"),  # sound limit reached, alarm continues
            ("ALARM:0", "SOUND:0", "FAULT:0"),
        ])

    def test_broken_led_leaves_uart_signalling_fault(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Peripheral(Path(directory), None, max_sound=2)  # a directory: writes fail
            output.serial = FakeSerial()
            self.assertFalse(output.update("SAFE", 0))
            self.assertIn("LED write failed", output.error)
            self.assertIsNone(output.led)
            # The pass that discovers the failure already reports it.
            self.assertEqual(output.serial.records(), [("ALARM:0", "SOUND:0", "FAULT:1")])
            output.update("FAULT", 0.1)
            self.assertEqual(output.serial.lines()[-1], "FAULT:1")
            serial = output.serial
            output.close()
            self.assertEqual(serial.lines()[-3:], ["ALARM:0", "SOUND:0", "FAULT:1"])
            self.assertTrue(serial.closed)

    def test_led_failing_mid_run_never_sends_safe(self):
        # Recovery from a camera FAULT is exactly when the LED is written "0".
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "brightness"
            output = Peripheral(path, None, max_sound=2)
            output.serial = FakeSerial()
            output.update("FAULT", 0.0)
            sent_before = len(output.serial.records())
            path.unlink()
            path.mkdir()  # the node becomes unwritable
            for now, state in ((1.0, "SAFE"), (1.1, "ALARM"), (2.5, "SAFE")):
                self.assertFalse(output.update(state, now))
            self.assertIn("LED write failed", output.error)
            after = output.serial.records()[sent_before:]
            self.assertTrue(after)
            self.assertTrue(all(record == ("ALARM:0", "SOUND:0", "FAULT:1") for record in after), after)

    def test_broken_uart_leaves_led_blinking(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "brightness"
            output = Peripheral(path, None, max_sound=2)
            output.serial = broken = FakeSerial(fail=True)
            output.update("SAFE", 0)
            self.assertIn("UART write failed", output.error)
            self.assertIsNone(output.serial)
            self.assertTrue(broken.closed)
            output.update("FAULT", 1.0)
            self.assertEqual(path.read_text(), "1")
            output.update("FAULT", 1.5)
            self.assertEqual(path.read_text(), "0")

    def test_uart_open_failure_is_reported_not_raised(self):
        output = Peripheral(None, "/dev/does-not-exist-firefly", max_sound=2)
        self.assertIn("UART initialization failed", output.error)
        self.assertIsNone(output.serial)


class FakeSerial:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.written = b""
        self.closed = False

    def write(self, data: bytes) -> None:
        if self.fail:
            raise OSError("port gone")
        self.written += data

    def close(self) -> None:
        self.closed = True

    def lines(self) -> list[str]:
        return self.written.decode("ascii").splitlines()

    def records(self) -> list[tuple[str, ...]]:
        lines = self.lines()
        assert len(lines) % 3 == 0, lines
        return [tuple(lines[index:index + 3]) for index in range(0, len(lines), 3)]


class WebTests(unittest.TestCase):
    @contextmanager
    def serve(self, config=Config(), allowed_hosts=()):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            monitor = Monitor(config, path / "settings.json", "0", path / "model", FP16_SHA256, path, True)
            # The real listener whenever loopback is available, so binding, threads
            # and socket timeouts stay covered. Sandboxes that refuse the bind drive
            # the same production handler over a socket pair instead.
            try:
                server = make_server(monitor, "127.0.0.1", 0, allowed_hosts)
            except OSError:
                server = None
                with patch("firefly_app.web.ThreadingHTTPServer", side_effect=lambda address, handler: handler):
                    handler = make_server(monitor, "127.0.0.1", 0, allowed_hosts)
            else:
                # A short poll keeps shutdown() from waiting 0.5 s per test.
                threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

            @contextmanager
            def connect():
                if server is not None:
                    with socket.create_connection(("127.0.0.1", server.server_port), timeout=2) as client:
                        yield client
                    return
                client, peer = socket.socketpair()
                with client, peer:
                    client.settimeout(2)
                    thread = threading.Thread(target=handler, args=(peer, ("127.0.0.1", 0), None), daemon=True)
                    thread.start()
                    try:
                        yield client
                    finally:
                        thread.join(2)

            def call(method, route, body=None, headers=None):
                with connect() as client:
                    connection = http.client.HTTPConnection("127.0.0.1", timeout=2)
                    connection.sock = client
                    try:
                        connection.request(method, route, body, headers or {})
                        with connection.getresponse() as response:
                            return response.status, response.headers, response.read()
                    finally:
                        connection.close()

            def raw(request: bytes) -> int:
                # For requests http.client refuses to build: no Host, two Hosts.
                with connect() as client:
                    client.sendall(request)
                    response = http.client.HTTPResponse(client)
                    try:
                        response.begin()
                        return response.status
                    finally:
                        response.close()

            self.raw = raw
            try:
                yield call, monitor
            finally:
                if server is not None:
                    server.shutdown()
                    server.server_close()
                monitor.journal.close()

    def test_partial_post_preserves_current_settings(self):
        initial = Config.from_dict({"roi": [0, 0, 1, 1], "nms_iou": 0.35})
        with self.serve(initial) as (call, monitor):
            for patch_body in ({"max_frame_age_seconds": 5}, {"confidence": 0.6}):
                status, _, body = call("POST", "/api/settings", json.dumps(patch_body), {"Content-Type": "application/json"})
                self.assertEqual(status, 200)
                settings = Config.from_dict(json.loads(body))
            self.assertEqual(settings, Config.from_dict(initial.to_dict() | {"confidence": 0.6, "max_frame_age_seconds": 5}))
            self.assertEqual(load_config(monitor.config_path), settings)

    def test_incomplete_body_is_not_reported_as_a_save_failure(self):
        head = (b"POST /api/settings HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\nContent-Length: 100\r\n\r\n")
        with patch("firefly_app.web.SOCKET_TIMEOUT_SECONDS", 0.2), self.serve() as (call, monitor):
            # The client sends 10 of 100 promised bytes and then waits.
            self.assertEqual(self.raw(head + b'{"a": 1}  '), 408)
            self.assertEqual(monitor.settings(), Config().to_dict())
            self.assertFalse(monitor.config_path.exists())

    def test_malformed_numbers_deep_json_and_large_snapshot_ids_return_json(self):
        with self.serve() as (call, monitor):
            responses = [
                (call("POST", "/api/settings", body, {"Content-Type": "application/json"}), 400)
                for body in (json.dumps({"confidence": 10**400}), '[' * 2000 + ']' * 2000)
            ]
            responses.extend((call("GET", f"/snapshots/{event_id}.jpg"), 404)
                             for event_id in (str(1 << 63), "9" * 21, "9" * 5000))
            for (status, headers, body), expected in responses:
                self.assertEqual(status, expected)
                self.assertEqual(headers.get_content_type(), "application/json")
                self.assertIn("error", json.loads(body))
            self.assertEqual(monitor.settings(), Config().to_dict())

    def test_api_validation_and_snapshot_paths(self):
        with self.serve() as (call, monitor):
            status, _, body = call("GET", "/")
            self.assertEqual(status, 200)
            self.assertIn(b"Helmet Monitor", body)
            settings = Config.from_dict({"confidence": 0.65}).to_dict()
            headers = {"Content-Type": "application/json"}
            status, _, body = call("POST", "/api/settings", json.dumps(settings), headers)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["confidence"], 0.65)
            self.assertEqual(load_config(monitor.config_path).confidence, 0.65)
            bad_requests = [
                (("POST", "/api/settings", '{"confidence":-1}', headers), 400),
                (("POST", "/api/settings", '{}', headers | {"Origin": "https://elsewhere.example"}), 403),
                (("POST", "/api/settings", '{}', {"Content-Type": "text/plain"}), 415),
                (("GET", "/snapshots/../settings.json"), 404),
                (("GET", "/frame.jpg"), 503),
            ]
            for request, status in bad_requests:
                with self.subTest(status=status):
                    self.assertEqual(call(*request)[0], status)

    def test_foreign_host_names_are_rejected(self):
        # DNS rebinding: the browser sends the attacker's name with a matching Origin.
        with self.serve(allowed_hosts=("firefly.local",)) as (call, _):
            def call_host(method, route, host, body=None):
                headers = {"Host": host, "Origin": f"http://{host}", "Content-Type": "application/json"}
                return call(method, route, body, headers)[0]

            settings = json.dumps(Config().to_dict())
            self.assertEqual(call_host("GET", "/api/status", "attacker.example:8080"), 403)
            self.assertEqual(call_host("POST", "/api/settings", "attacker.example:8080", settings), 403)
            self.assertEqual(call_host("GET", "/api/status", "127.0.0.1.attacker.example"), 403)
            for host in ("127.0.0.1:9000", "localhost:9000", "[::1]:8080", "FIREFLY.local:8080"):
                with self.subTest(host=host):
                    self.assertEqual(call_host("GET", "/api/status", host), 200)
            self.assertEqual(call_host("POST", "/api/settings", "localhost:9000", settings), 200)

    def test_host_header_parsing(self):
        allowed = frozenset({"firefly.local"})
        self.assertTrue(host_allowed(None, allowed))
        self.assertTrue(host_allowed("192.168.1.20:8080", allowed))
        for header in ("evil.example", "user@127.0.0.1", "127.0.0.1/x", "", "[::1", "[127.0.0.1]:8080"):
            with self.subTest(header=header):
                self.assertFalse(host_allowed(header, allowed))

    def test_host_header_count_and_malformed_literals(self):
        with self.serve() as (call, _):
            self.assertEqual(call("GET", "/api/status", headers={"Host": "[127.0.0.1]:8080"})[0], 403)
            cases = [
                (b"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: attacker.example\r\n\r\n", 400),
                (b"GET /api/status HTTP/1.1\r\nConnection: close\r\n\r\n", 400),
                (b"GET /api/status HTTP/1.0\r\n\r\n", 200),
                (b"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:9000\r\nConnection: close\r\n\r\n", 200),
            ]
            for request, status in cases:
                with self.subTest(request=request.split(b"\r\n", 1)[1][:40]):
                    self.assertEqual(self.raw(request), status)


class RecordingSourceTests(unittest.TestCase):
    """A recording must play at its own rate and rewind without faulting.

    Read unpaced, a clip is consumed far faster than real time and every pass ends
    in a read failure, so the confirmation timers never see a violation held for
    the configured interval.
    """

    def test_recording_is_paced_and_rewinds_without_error(self):
        with tempfile.TemporaryDirectory() as directory:
            clip = Path(directory) / "clip.mp4"
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 12, (64, 64))
            self.assertTrue(writer.isOpened())
            for index in range(6):
                writer.write(np.full((64, 64, 3), index * 30, np.uint8))
            writer.release()

            stop = threading.Event()
            camera = Camera(str(clip), stop)
            camera.start()
            try:
                errors, published = 0, 0
                started = time.monotonic()
                while time.monotonic() - started < 1.2:
                    frame, error = camera.snapshot()
                    if error and published:
                        errors += 1
                    if frame is not None:
                        published = max(published, frame.sequence)
                    time.sleep(0.005)
            finally:
                stop.set()
                camera.thread.join(2)
            # 0.5 s of clip in 1.2 s of wall time: it must loop, but stay near 12 fps.
            self.assertGreater(published, 6,
                f"only {published} frames were observable; the recording must play and rewind")
            self.assertLess(published, 30,
                f"{published} frames in 1.2 s: the recording was read faster than its frame rate")
            self.assertEqual(errors, 0, "rewinding must not surface as a camera error")

    def test_unreadable_recording_still_reports_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            broken = Path(directory) / "broken.mp4"
            broken.write_bytes(b"not a video")
            stop = threading.Event()
            camera = Camera(str(broken), stop)
            camera.start()
            try:
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    if camera.snapshot()[1]:
                        break
                    time.sleep(0.01)
                self.assertTrue(camera.snapshot()[1], "a broken recording must report an error")
                self.assertIsNone(camera.snapshot()[0])
            finally:
                stop.set()
                camera.thread.join(2)


class SupervisorTests(unittest.TestCase):
    @contextmanager
    def supervise(self, config=Config()):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            monitor = Monitor(config, path / "settings.json", "0", path / "model", FP16_SHA256, path, True)
            monitor.threads[1].start()
            try:
                yield monitor
            finally:
                monitor.stop.set()
                monitor.result_ready.set()
                monitor.threads[1].join(2)
                monitor.journal.close()

    @staticmethod
    def publish_result(monitor, sequence):
        monitor.camera._publish(sequence, np.zeros((120, 160, 3), np.uint8))
        frame, _ = monitor.camera.snapshot()
        with monitor.lock:
            monitor.result = Result(frame, time.monotonic(), monitor.config_version, [], 1)
            monitor.worker_error = ""
        monitor.result_ready.set()

    def test_transient_startup_and_settings_waits_are_not_journaled(self):
        with self.supervise() as monitor:
            self.wait_state(monitor, "FAULT", WAITING_FOR_CAMERA)
            self.publish_result(monitor, 1)
            self.wait_state(monitor, "SAFE")
            monitor.configure({"confidence": 0.6})
            self.wait_state(monitor, "FAULT", WAITING_FOR_INFERENCE)
            self.publish_result(monitor, 2)
            self.wait_state(monitor, "SAFE")
            self.assertEqual(monitor.journal.recent(), [])

    def test_fault_episode_continues_across_reason_and_settings_changes(self):
        with self.supervise() as monitor:
            self.publish_result(monitor, 1)
            self.wait_state(monitor, "SAFE")
            monitor.camera._fail("camera disconnected")
            initial = self.wait_state(monitor, "FAULT", "camera disconnected")
            with monitor.lock:
                monitor.result.completed_at -= 5
            monitor.camera._publish(2, np.zeros((120, 160, 3), np.uint8))
            stale = self.wait_state(monitor, "FAULT", "Inference result is stale")
            monitor.configure({"confidence": 0.6})
            waiting = self.wait_state(monitor, "FAULT", WAITING_FOR_INFERENCE)
            self.assertIsNotNone(initial["event_id"])
            self.assertEqual(initial["event_id"], stale["event_id"])
            self.assertEqual(initial["event_id"], waiting["event_id"])
            self.publish_result(monitor, 3)
            self.wait_state(monitor, "SAFE")
            event, = monitor.journal.recent()
            self.assertEqual(event["kind"], "FAULT")
            self.assertEqual(event["reason"], " → ".join(
                ["camera disconnected", "Inference result is stale", WAITING_FOR_INFERENCE]))
            self.assertIsNotNone(event["ended_at"])

    def test_fault_reason_chain_is_bounded(self):
        with self.supervise() as monitor:
            self.publish_result(monitor, 1)
            self.wait_state(monitor, "SAFE")
            for index in range(MAX_EPISODE_REASONS + 3):
                monitor.camera._fail(f"read failed #{index}")
                self.wait_state(monitor, "FAULT", f"read failed #{index}")
            event, = monitor.journal.recent()
            reasons = event["reason"].split(" → ")
            self.assertEqual(reasons, [f"read failed #{i}" for i in range(MAX_EPISODE_REASONS)] + ["…"])

    def test_expired_startup_wait_is_backdated(self):
        before_start = datetime.now(timezone.utc)
        config = Config(max_result_age_seconds=0.3)
        with self.supervise(config) as monitor:
            initial = self.wait_state(monitor, "FAULT", WAITING_FOR_CAMERA)
            first_observed = datetime.now(timezone.utc)
            self.assertIsNone(initial["event_id"])
            deadline = time.monotonic() + 2
            while not monitor.journal.recent() and time.monotonic() < deadline:
                time.sleep(0.01)
            event, = monitor.journal.recent()
            started = datetime.fromisoformat(event["started_at"])
            self.assertGreaterEqual(started, before_start - timedelta(milliseconds=1))
            self.assertLessEqual(started, first_observed)
            self.publish_result(monitor, 1)
            self.wait_state(monitor, "SAFE")
            self.assertGreaterEqual(monitor.journal.recent()[0]["duration_seconds"], config.max_result_age_seconds)

    def test_one_frame_cannot_confirm_and_stale_stream_faults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config = Config.from_dict({"alarm_on_seconds": 0.1, "max_frame_age_seconds": 0.5,
                                       "max_result_age_seconds": 0.5, "roi": [0, 0, 1, 1]})
            monitor = Monitor(config, path / "settings.json", "0", path / "model", FP16_SHA256, path, True)
            frame = Frame(1, time.monotonic(), np.zeros((120, 160, 3), np.uint8))
            detection = {"box": [30, 30, 60, 60], "class_id": 1, "confidence": 0.9}
            with monitor.camera.lock:
                monitor.camera.latest, monitor.camera.error = frame, ""
            with monitor.lock:
                monitor.result, monitor.worker_error = Result(frame, time.monotonic(), 0, [detection], 1), ""
            monitor.threads[1].start()
            try:
                self.wait_state(monitor, "PENDING")
                time.sleep(0.2)
                self.assertEqual(monitor.snapshot()[0]["state"], "PENDING")
                # A second fresh result confirms the time interval.
                next_frame = Frame(2, time.monotonic(), frame.image)
                with monitor.camera.lock:
                    monitor.camera.latest = next_frame
                with monitor.lock:
                    monitor.result = Result(next_frame, time.monotonic(), 0, [detection], 1)
                self.wait_state(monitor, "ALARM")
                self.wait_state(monitor, "FAULT")
                self.assertIn("fresh", monitor.snapshot()[0]["reason"])
                alarms = [r for r in monitor.journal.recent() if r["kind"] == "ALARM"]
                self.assertEqual(len(alarms), 1)
                self.assertIsNotNone(alarms[0]["ended_at"])
            finally:
                monitor.stop.set()
                monitor.threads[1].join(2)
                monitor.journal.close()

    def test_output_failure_is_a_lasting_fault(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config = Config.from_dict({"roi": [0, 0, 1, 1]})
            # A directory as the LED node: every write fails.
            monitor = Monitor(config, path / "settings.json", "0", path / "model", FP16_SHA256, path, True, led=path)
            frame = Frame(1, time.monotonic(), np.zeros((120, 160, 3), np.uint8))
            with monitor.camera.lock:
                monitor.camera.latest, monitor.camera.error = frame, ""
            with monitor.lock:
                monitor.result, monitor.worker_error = Result(frame, time.monotonic(), 0, [], 1), ""
            monitor.threads[1].start()
            try:
                self.wait_state(monitor, "FAULT")
                time.sleep(0.2)
                status = monitor.snapshot()[0]
                self.assertEqual(status["state"], "FAULT")
                self.assertIn("LED write failed", status["reason"])
                self.assertTrue(status["supervisor_alive"])
            finally:
                monitor.stop.set()
                monitor.threads[1].join(2)
                monitor.journal.close()

    def test_supervisor_observes_results_faster_than_its_timeout(self):
        # A 50 ms poll capped observed FPS near 19 whatever the detector did.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            monitor = Monitor(Config(), path / "settings.json", "0", path / "model", FP16_SHA256, path, True)
            image = np.zeros((120, 160, 3), np.uint8)

            def fast_source():
                sequence = 0
                while not monitor.stop.is_set():
                    sequence += 1
                    monitor.camera._publish(sequence, image, [])
                    time.sleep(0.01)

            monitor.camera.thread = threading.Thread(target=fast_source, daemon=True)
            monitor.start()
            try:
                time.sleep(1.5)
                status = monitor.snapshot()[0]
            finally:
                monitor.close()
            self.assertEqual(status["state"], "SAFE")
            self.assertGreater(status["fps"], 30, status)

    def test_fps_survives_results_with_equal_timestamps(self):
        # Coarse clocks can stamp two results alike; the supervisor must not divide by zero.
        self.assertEqual(observed_fps([]), 0.0)
        self.assertEqual(observed_fps([5.0]), 0.0)
        self.assertEqual(observed_fps([5.0, 5.0]), 0.0)
        self.assertAlmostEqual(observed_fps([5.0, 5.0, 5.5]), 4.0)
        self.assertAlmostEqual(observed_fps([0.0, 0.1, 0.2, 0.3]), 10.0)

    @staticmethod
    def wait_state(monitor, state, reason=None):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            status = monitor.snapshot()[0]
            if status.get("state") == state and (reason is None or status["reason"] == reason):
                return status
            time.sleep(0.01)
        raise AssertionError(f"Expected {state} {reason or ''}, got {monitor.snapshot()[0]}")


if __name__ == "__main__":
    unittest.main()
