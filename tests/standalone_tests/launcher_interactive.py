#!/usr/bin/env python3
"""Focused regression checks for launcher terminal and topology behavior."""

import errno
import importlib.util
import os
import pty
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import suppress
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "recommend_gpu_topology", ROOT / "tools/recommend_gpu_topology.py"
)
topology = importlib.util.module_from_spec(spec)
spec.loader.exec_module(topology)


def run_tty(command, exchanges, timeout=10):
    pid, master = pty.fork()
    if pid == 0:
        os.chdir(ROOT)
        os.environ["TERM"] = "xterm"
        os.execv("/bin/bash", ["bash", "-c", command])
    output = b""
    search_start = 0
    status = None
    try:
        for marker, keys in exchanges:
            deadline = time.monotonic() + timeout
            while marker.encode() not in output[search_start:]:
                if time.monotonic() > deadline:
                    raise AssertionError(
                        f"PTY prompt not seen: {marker}; output={output[-800:]!r}"
                    )
                ready, _, _ = select.select([master], [], [], 0.1)
                if ready:
                    try:
                        output += os.read(master, 65536)
                    except OSError as exc:
                        if exc.errno != errno.EIO:
                            raise
                        raise AssertionError(
                            f"PTY child exited before prompt {marker}: "
                            f"{output[-800:]!r}"
                        ) from exc
            for key in keys:
                try:
                    os.write(master, key)
                except OSError as exc:
                    if exc.errno != errno.EIO:
                        raise
                    raise AssertionError(
                        f"PTY child exited before key input: {output[-800:]!r}"
                    ) from exc
                time.sleep(0.04)
            search_start = len(output)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            waited, child_status = os.waitpid(pid, os.WNOHANG)
            if waited == pid:
                status = child_status
                break
            ready, _, _ = select.select([master], [], [], 0.1)
            if ready:
                try:
                    output += os.read(master, 65536)
                except OSError as exc:
                    if exc.errno != errno.EIO:
                        raise
        if status is None:
            raise AssertionError(f"PTY child did not exit: {output[-800:]!r}")
        while select.select([master], [], [], 0)[0]:
            try:
                output += os.read(master, 65536)
            except OSError as exc:
                if exc.errno != errno.EIO:
                    raise
                break
        return output.decode(errors="replace"), os.waitstatus_to_exitcode(status)
    finally:
        if status is None:
            with suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGKILL)
            with suppress(ChildProcessError):
                os.waitpid(pid, 0)
        os.close(master)


class LauncherInteractiveTest(unittest.TestCase):
    def test_tty_runner_times_out_and_reaps_child(self):
        with self.assertRaisesRegex(AssertionError, "did not exit"):
            run_tty("sleep 30", [], timeout=0.2)

    def test_main_menu_wraps_with_split_escape_bytes(self):
        for start, arrow, expected in (
            (1, b"A", 0),
            (0, b"A", 10),
            (10, b"A", 9),
            (9, b"B", 10),
            (10, b"B", 0),
            (0, b"B", 1),
        ):
            with self.subTest(start=start, arrow=arrow):
                output, code = run_tty(
                    f"source ./launcher.sh; choice=$(read_main_menu_choice {start}); "
                    'printf "RESULT:%s\\n" "$choice"',
                    [("", [b"\x1b", b"[", arrow])],
                )
                self.assertEqual(code, 0, output)
                self.assertIn(f"RESULT:__INDEX__:{expected}", output)

    def test_main_menu_monitor_hotkey(self):
        output, code = run_tty(
            "source ./launcher.sh; choice=$(read_main_menu_choice 1); "
            'printf "RESULT:%s\\n" "$choice"',
            [("", [b"m"])],
        )
        self.assertEqual(code, 0, output)
        self.assertIn("RESULT:10", output)

    def test_startup_escape_requires_confirmation(self):
        with tempfile.NamedTemporaryFile() as log:
            output, code = run_tty(
                f"source ./launcher.sh; set +e; START_TIMEOUT=20; PORT=0; "
                f"CURRENT_SERVER_PID=$$; wait_for_ready {log.name} 127.0.0.1; "
                'printf "RESULT:%s\\n" "$?"',
                [
                    ("Press Esc to cancel startup.", [b"\x1b"]),
                    ("Terminate startup and stop the new service?", [b"y", b"\r"]),
                ],
            )
            self.assertEqual(code, 0, output)
            self.assertIn("RESULT:130", output)

    def test_startup_escape_declined_keeps_waiting(self):
        with tempfile.NamedTemporaryFile() as log:
            output, code = run_tty(
                f"source ./launcher.sh; set +e; START_TIMEOUT=20; PORT=0; "
                f"CURRENT_SERVER_PID=$$; wait_for_ready {log.name} 127.0.0.1; "
                'printf "RESULT:%s\\n" "$?"',
                [
                    ("Press Esc to cancel startup.", [b"\x1b"]),
                    ("Terminate startup and stop the new service?", [b"n", b"\r"]),
                    ("Press Esc to cancel startup.", [b"\x1b"]),
                    ("Terminate startup and stop the new service?", [b"y", b"\r"]),
                ],
            )
            self.assertEqual(code, 0, output)
            self.assertIn("RESULT:130", output)

    def test_model_history_is_bounded_and_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / str(index) for index in range(12)]
            for path in paths:
                path.mkdir()
            script = "source ./launcher.sh; " + " ".join(
                f"record_model_history target {path};" for path in paths
            )
            script += f" record_model_history target {paths[4]};"
            script += f" record_model_history draft {paths[0]}"
            subprocess.run(
                ["bash", "-c", script],
                cwd=ROOT,
                env={**os.environ, "LOG_DIR": directory},
                check=True,
            )
            target = (Path(directory) / "model-target-history").read_text().splitlines()
            draft = (Path(directory) / "model-draft-history").read_text().splitlines()
            self.assertEqual(len(target), 10)
            self.assertEqual(target[0], str(paths[4]))
            self.assertEqual(len(set(target)), 10)
            self.assertEqual(draft, [str(paths[0])])
            history = Path(directory) / "model-target-history"
            history.write_text(
                f"{paths[4]}\n{paths[4]}\n{directory}/missing\n{paths[5]}\n"
            )
            subprocess.run(
                ["bash", "-c", 'source ./launcher.sh; record_model_history target ""'],
                cwd=ROOT,
                env={**os.environ, "LOG_DIR": directory},
                check=True,
            )
            self.assertEqual(
                history.read_text().splitlines(), [str(paths[4]), str(paths[5])]
            )

    def test_cancel_cleanup_only_stops_recorded_process(self):
        with tempfile.TemporaryDirectory() as directory:
            startup = subprocess.Popen(["sleep", "30"], start_new_session=True)
            unrelated = subprocess.Popen(["sleep", "30"], start_new_session=True)
            pid_file = Path(directory) / "startup.pid"
            pid_file.write_text(f"{startup.pid}\n")
            try:
                subprocess.run(
                    [
                        "bash",
                        "-c",
                        'source ./launcher.sh; cleanup_cancelled_launch "$1"',
                        "_",
                        str(pid_file),
                    ],
                    cwd=ROOT,
                    check=True,
                )
                startup.wait(timeout=5)
                self.assertIsNone(unrelated.poll())
                self.assertFalse(pid_file.exists())
            finally:
                for process in (startup, unrelated):
                    if process.poll() is None:
                        process.terminate()
                    process.wait(timeout=5)

    def test_cancel_cleanup_finds_reparented_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            token = "launcher-test-orphan-worker"
            parent = subprocess.run(
                ["bash", "-c", 'sleep 30 >/dev/null 2>&1 & printf "%s\\n" "$!"'],
                capture_output=True,
                text=True,
                env={**os.environ, "VLLM_LAUNCH_TOKEN": token},
                start_new_session=True,
                check=True,
            )
            worker_pid = int(parent.stdout.strip())
            unrelated = subprocess.Popen(["sleep", "30"], start_new_session=True)
            pid_file = Path(directory) / "startup.pid"
            pid_file.write_text("999999\n")
            Path(f"{pid_file}.token").write_text(f"{token}\n")
            try:
                subprocess.run(
                    [
                        "bash",
                        "-c",
                        'source ./launcher.sh; cleanup_cancelled_launch "$1"',
                        "_",
                        str(pid_file),
                    ],
                    cwd=ROOT,
                    check=True,
                )
                self.assertIsNone(unrelated.poll())
                self.assertFalse(pid_file.exists())
                state = subprocess.run(
                    ["ps", "-o", "stat=", "-p", str(worker_pid)],
                    capture_output=True,
                    text=True,
                ).stdout.strip()
                self.assertTrue(not state or state.startswith("Z"), state)
            finally:
                if unrelated.poll() is None:
                    unrelated.terminate()
                unrelated.wait(timeout=5)
                with suppress(ProcessLookupError):
                    os.kill(worker_pid, 9)

    def test_stop_leaves_other_vllm_instances_running(self):
        prompts = (
            'menu_select() { printf "%s\\n" "$2"; }; '
            "read_line_with_esc() { echo y; }; "
            "pause_enter() { :; }; "
        )
        container = 'docker_stop_service() { kill "$(cat "$1")"; rm -f "$1"*; }; '
        cases = {
            "pid file": 'stop_pid_file "$1"',
            "menu": prompts + "stop_service",
            "container menu": prompts + container + "stop_service",
        }
        for name, command in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                managed = subprocess.Popen(["sleep", "30"], start_new_session=True)
                # Upstream vLLM gives its workers the same process names.
                other = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        "open('/proc/self/comm', 'w').write('VLLM::Worker_0'); "
                        "print(flush=True); input()",
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    start_new_session=True,
                )
                try:
                    other.stdout.readline()
                    pid_file = Path(directory) / "service.pid"
                    pid_file.write_text(f"{managed.pid}\n")
                    if name == "container menu":
                        Path(f"{pid_file}.container").write_text("container\n")
                    # Reap the service, as its launcher would.
                    reaper = threading.Thread(target=managed.wait)
                    reaper.start()
                    subprocess.run(
                        ["bash", "-c", f"source ./launcher.sh; {command}", "_", pid_file],
                        cwd=ROOT,
                        env={**os.environ, "LOG_DIR": directory},
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        check=True,
                    )
                    reaper.join(timeout=5)
                    self.assertIsNotNone(managed.returncode)
                    self.assertFalse(pid_file.exists())
                    self.assertIsNone(other.poll())
                finally:
                    for process in (managed, other):
                        if process.poll() is None:
                            process.kill()
                        process.wait(timeout=5)
                    other.stdin.close()
                    other.stdout.close()

    def test_recorded_pid_with_different_start_time_is_ignored(self):
        with subprocess.Popen(["sleep", "30"]) as child:
            try:
                result = subprocess.run(
                    ["bash", "-c",
                     'source ./launcher.sh; stop_recorded_pids "$1 0" force; kill -0 "$1"',
                     "_", str(child.pid)],
                    cwd=ROOT, capture_output=True, text=True, timeout=5,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIsNone(child.poll())
            finally:
                child.terminate()

    def test_stop_without_pid_file_ends_stubborn_workers(self):
        worker_code = (
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print(flush=True); time.sleep(30)"
        )
        server_code = (
            "import subprocess, sys; "
            f"worker = subprocess.Popen([sys.executable, '-c', {worker_code!r}], "
            "stdout=subprocess.PIPE); worker.stdout.readline(); "
            "print(worker.pid, flush=True); worker.wait()"
        )
        server = subprocess.Popen(
            [sys.executable, "-c", server_code, "vllm.entrypoints.openai.api_server"],
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        other = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "open('/proc/self/comm', 'w').write('VLLM::Worker_0'); "
                "print(flush=True); input()",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            start_new_session=True,
        )
        worker_pid = None
        # Reap the server, as its parent would.
        reaper = threading.Thread(target=server.wait)
        try:
            worker_pid = int(server.stdout.readline())
            other.stdout.readline()
            reaper.start()
            with tempfile.TemporaryDirectory() as directory:
                result = subprocess.run(
                    [
                        "bash",
                        "-c",
                        "source ./launcher.sh; "
                        'menu_select() { printf "%s\\n" "$@" | grep -m1 " pid=$SERVER$"; }; '
                        "read_line_with_esc() { echo y; }; "
                        "pause_enter() { :; }; "
                        "stop_service",
                    ],
                    cwd=ROOT,
                    env={**os.environ, "LOG_DIR": directory, "SERVER": str(server.pid)},
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                )
            self.assertIn("Stopped.", result.stdout)
            reaper.join(timeout=5)
            self.assertIsNotNone(server.returncode)
            state = subprocess.run(
                ["ps", "-o", "stat=", "-p", str(worker_pid)],
                capture_output=True,
                text=True,
            ).stdout.strip()
            self.assertTrue(not state or state.startswith("Z"), state)
            self.assertIsNone(other.poll())
        finally:
            if worker_pid:
                with suppress(ProcessLookupError):
                    os.kill(worker_pid, signal.SIGKILL)
            if server.returncode is None:
                server.kill()
            server.wait(timeout=5)
            other.kill()
            other.wait(timeout=5)
            server.stdout.close()
            other.stdin.close()
            other.stdout.close()

    def test_failed_cancel_keeps_record(self):
        with tempfile.TemporaryDirectory() as directory:
            pid_file = Path(directory) / "startup.pid"
            pid_file.write_text("999999\n")
            Path(f"{pid_file}.token").write_text("test-token\n")
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    "source ./launcher.sh; "
                    "launch_token_pids() { echo 999998; }; "
                    'cleanup_cancelled_launch "$1"',
                    "_",
                    str(pid_file),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(pid_file.exists())
            self.assertTrue(Path(f"{pid_file}.token").exists())

    def test_noninteractive_tty_does_not_read_startup_keys(self):
        output, code = run_tty(
            "source ./launcher.sh; NON_INTERACTIVE=1; "
            "if startup_can_read_tty; then echo RESULT:yes; else echo RESULT:no; fi",
            [],
        )
        self.assertEqual(code, 0, output)
        self.assertIn("RESULT:no", output)

    def test_startup_benchmark_prefers_bundled_helper(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = Path(directory) / "tools"
            tools.mkdir()
            (tools / "profile_request.py").touch()
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    "source ./launcher.sh; startup_performance_helper_path",
                ],
                cwd=ROOT,
                env={**os.environ, "RUNTIME_ROOT": directory},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(
                Path(result.stdout.strip()), ROOT / "tools" / "profile_request.py"
            )

    def test_startup_benchmark_uses_configured_concurrency(self):
        script = r"""
source "$LAUNCHER"
MAX_NUM_SEQS=$1
MODEL_FAMILY=muse_glimmer
MODEL_DIR=$PWD
SERVED_NAME=test-model
PORT=8000
LOG_DIR=$PWD
run_performance_helper() {
  "$PYTHON_TEST" - "$@" <<'PYTHON'
import json
import sys

args = sys.argv[2:]
def value(option, default):
    return args[args.index(option) + 1] if option in args else default

count = int(value("--concurrency", "1"))
prompt = int(value("--prompt-tokens", "0"))
output = int(value("--gen-tokens", "0"))
with open("bench-calls", "a", encoding="utf-8") as calls:
    print(prompt, output, count, file=calls)
assert "--pre-warmup" in args
print(json.dumps(dict(
    concurrency=count, prompt_tokens=prompt, completion_tokens=output,
    http_status=200, stream_done=True, repeat_text_matches=True,
    prefill_tok_s=640, decode_tok_s=700, decode_s=90,
)))
PYTHON
}
run_startup_performance_test 127.0.0.1
[[ "$LAST_PERF_STATUS" == completed ]]
show_startup_performance_report
save_manager_state
"""
        standard_calls = ["4096 128 1"] * 3 + ["32768 512 1"]
        for concurrency in (1, 8, 10):
            with self.subTest(concurrency=concurrency), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run(
                    ["bash", "-c", script,
                     "bash", str(concurrency)],
                    cwd=directory,
                    env={**os.environ, "LAUNCHER": str(ROOT / "launcher.sh"),
                         "PYTHON_TEST": sys.executable,
                         "STATE_FILE": str(Path(directory) / "state")},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                calls = (Path(directory) / "bench-calls").read_text().splitlines()
                state = (Path(directory) / "state").read_text()
                if concurrency == 1:
                    self.assertEqual(calls, standard_calls)
                    self.assertNotIn("128/8096", result.stdout)
                    self.assertIn("LAST_PERF_CONCURRENCY=''", state)
                else:
                    self.assertEqual(calls, standard_calls + [f"128 8096 {concurrency}"])
                    self.assertIn(f"{concurrency}-way 128/8096", result.stdout)
                    self.assertIn("shared decode 700.00 tok/s (90.00 s)", result.stdout)
                    self.assertIn(f"LAST_PERF_CONCURRENCY={concurrency}", state)

    def test_topology_groups_preserve_p2p(self):
        matrix = "\x1b[4mGPU0 GPU1 GPU2 GPU3 CPU Affinity\x1b[0m\n"
        matrix += "GPU0 X PHB PIX PHB 0-3\nGPU1 PHB X PHB PIX 0-3\n"
        matrix += "GPU2 PIX PHB X PHB 0-3\nGPU3 PHB PIX PHB X 0-3\n"
        links = topology.read_matrix(matrix)
        p2p = {
            a: {
                b: "OK"
                if a == b or {a, b} in ({"GPU0", "GPU2"}, {"GPU1", "GPU3"})
                else "CNS"
                for b in links
            }
            for a in links
        }
        result = topology.recommend(["0", "1", "2", "3"], 2, links, p2p)
        self.assertEqual(result["ordered_devices"], "0,2,1,3")

    def test_tp1_pipeline_stages_follow_fast_links(self):
        names = [f"GPU{index}" for index in range(4)]
        links = {
            left: {right: "X" if left == right else "SYS" for right in names}
            for left in names
        }
        for left, right in (("GPU0", "GPU2"), ("GPU2", "GPU1"), ("GPU1", "GPU3")):
            links[left][right] = links[right][left] = "NV2"
        result = topology.recommend(["0", "1", "2", "3"], 1, links, pp_size=4)
        self.assertEqual(result["ordered_devices"], "0,2,1,3")

    def test_equal_pipeline_links_keep_selected_order(self):
        names = [f"GPU{index}" for index in range(4)]
        links = {
            left: {right: "X" if left == right else "PIX" for right in names}
            for left in names
        }
        result = topology.recommend(["3", "1", "0", "2"], 1, links, pp_size=4)
        self.assertEqual(result["ordered_devices"], "3,1,0,2")

    def test_rank_layout_labels_pipeline_stages(self):
        result = subprocess.run(
            ["bash", "-c", 'source ./launcher.sh; format_tp_rank_groups "1,5,6,7" 2'],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "PP0(TP2)=[1,5]  PP1(TP2)=[6,7]")

    def test_rank_layout_labels_dp_replicas(self):
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source ./launcher.sh; format_tp_rank_groups "0,1,2,3" 2 2',
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "DP0(TP2)=[0,1]  DP1(TP2)=[2,3]")

    def test_rank_layout_labels_dp_and_pp_replicas(self):
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source ./launcher.sh; format_tp_rank_groups "0,1,2,3" 1 2',
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            result.stdout.strip(),
            "DP0 PP0(TP1)=[0]  DP0 PP1(TP1)=[1]  "
            "DP1 PP0(TP1)=[2]  DP1 PP1(TP1)=[3]",
        )

    def test_topology_recommendation_groups_dp_replicas(self):
        names = [f"GPU{index}" for index in range(4)]
        links = {
            left: {right: "X" if left == right else "PHB" for right in names}
            for left in names
        }
        p2p = {
            left: {right: "OK" if left == right else "CNS" for right in names}
            for left in names
        }
        for left, right in (("GPU0", "GPU1"), ("GPU2", "GPU3")):
            links[left][right] = links[right][left] = "PIX"
            p2p[left][right] = p2p[right][left] = "OK"
        result = topology.recommend(
            ["0", "1", "2", "3"], 2, links, p2p, pp_size=1, dp_size=2
        )
        self.assertEqual(result["ordered_devices"], "0,1,2,3")
        self.assertIn("DP0(TP2)=[0,1]", result["summary"])
        self.assertIn("DP1(TP2)=[2,3]", result["summary"])
        with self.assertRaisesRegex(ValueError, "DP size times TP size times PP size"):
            topology.recommend(["0", "1", "2", "3"], 2, links, p2p, 2, 2)

    def test_pipeline_links_are_scored_only_within_replicas(self):
        names = [f"GPU{index}" for index in range(4)]
        links = {
            left: {right: "X" if left == right else "SYS" for right in names}
            for left in names
        }
        for left, right, link in ((0, 1, "NV8"), (0, 2, "NV7"), (1, 3, "NV7")):
            links[names[left]][names[right]] = link
            links[names[right]][names[left]] = link
        result = topology.recommend(
            ["0", "1", "2", "3"], 1, links, pp_size=2, dp_size=2
        )
        devices = result["ordered_devices"].split(",")
        self.assertEqual(
            {frozenset(devices[:2]), frozenset(devices[2:])},
            {frozenset(("0", "2")), frozenset(("1", "3"))},
        )

    def test_pipeline_stages_align_corresponding_tp_ranks(self):
        names = [f"GPU{index}" for index in range(4)]
        links = {
            left: {right: "X" if left == right else "PHB" for right in names}
            for left in names
        }
        p2p = {
            left: {right: "OK" if left == right else "CNS" for right in names}
            for left in names
        }
        for left, right in (("GPU0", "GPU1"), ("GPU2", "GPU3")):
            links[left][right] = links[right][left] = "PIX"
            p2p[left][right] = p2p[right][left] = "OK"
        for left, right in (("GPU0", "GPU3"), ("GPU1", "GPU2")):
            links[left][right] = links[right][left] = "NV2"
        result = topology.recommend(["0", "1", "2", "3"], 2, links, p2p, 2)
        self.assertEqual(result["ordered_devices"], "0,1,3,2")

    def test_pipeline_stage_order_can_change_after_tp_grouping(self):
        names = [f"GPU{index}" for index in range(6)]
        links = {
            left: {right: "X" if left == right else "SYS" for right in names}
            for left in names
        }
        p2p = {
            left: {right: "OK" if left == right else "CNS" for right in names}
            for left in names
        }
        for left, right in (("GPU0", "GPU1"), ("GPU2", "GPU3"), ("GPU4", "GPU5")):
            links[left][right] = links[right][left] = "PIX"
            p2p[left][right] = p2p[right][left] = "OK"
        for left, right in (
            ("GPU0", "GPU4"),
            ("GPU1", "GPU5"),
            ("GPU4", "GPU2"),
            ("GPU5", "GPU3"),
        ):
            links[left][right] = links[right][left] = "NV2"
        result = topology.recommend(
            [str(index) for index in range(6)], 2, links, p2p, 3
        )
        self.assertEqual(result["ordered_devices"], "0,1,4,5,2,3")

    def test_topology_search_has_device_bound(self):
        with self.assertRaisesRegex(ValueError, "at most 12"):
            topology.recommend([str(index) for index in range(13)], 1, {})

    def test_single_gpu_topology_header(self):
        matrix = "\x1b[4mGPU0 CPU Affinity\x1b[0m\nGPU0 X 0-3\n"
        result = topology.recommend(["0"], 1, topology.read_matrix(matrix))
        self.assertEqual(result["ordered_devices"], "0")


if __name__ == "__main__":
    unittest.main()
