"""Offline tests for cloud orchestration. No torch, GPU or network needed."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from run_cloud_pipeline import (LoggedRunner, PipelineInterrupted, disk_check, inspect_stage, main,
    configure_sources, https_source, install_commands, nonnegative_finite, project_training_command,
    run_stage, termination_signals, validate_setup_bootstrap, workflow_lock,
    DEFAULT_PYPI_INDEX, DEFAULT_TORCH_INDEX, DEFAULT_HF_ENDPOINT)
from cloud_checks import validate_layout


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def checkpoint(output, step, total=16):
    folder = output / f"checkpoint-{step}"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (folder / name).write_bytes(b"fixture")
    write(folder / "trainer_state.json", {"global_step": step, "max_steps": total})
    write(folder / "run_manifest.json", {"fixture": "same"})
    write(output / "run_manifest.json", {"fixture": "same"})
    write(output / "trainer_state.json", {"global_step": step, "max_steps": total})
    return folder


def exports(output):
    for name in ("adapter", "merged"):
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ("adapter_model.safetensors" if name == "adapter" else "model.safetensors")).write_bytes(b"fixture")
        write(folder / ("adapter_config.json" if name == "adapter" else "config.json"), {})
        write(folder / "tokenizer_config.json", {})


class CloudPipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / "outputs/sft-mini-zh"
        self.calls = []

    def invoke(self, name, command):
        self.calls.append((name, command))
        if name.endswith("stop-at-2"):
            checkpoint(self.out, 2)
        elif name.endswith("resume-and-merge"):
            checkpoint(self.out, 16)
            exports(self.out)
        return ""

    def test_fresh_runs_stop_validate_resume_and_export_check(self):
        report = run_stage(self.root, Path(sys.executable), "sft", self.invoke)
        self.assertEqual([name for name, _ in self.calls], [
            "sft-stop-at-2", "sft-validate-checkpoint", "sft-resume-and-merge", "sft-verify-export"])
        self.assertEqual(report["resumed_from_step"], 2)
        self.assertTrue(report["exports_verified"])
        self.assertEqual(report["global_step"], 16)

    def test_existing_checkpoint_resumes_without_new_initial_training(self):
        checkpoint(self.out, 8)
        report = run_stage(self.root, Path(sys.executable), "sft", self.invoke)
        self.assertFalse(report["started_fresh"])
        self.assertEqual(report["resumed_from_step"], 8)
        self.assertNotIn("sft-stop-at-2", [n for n, _ in self.calls])

    def test_completed_run_is_validated_and_not_trained_again(self):
        checkpoint(self.out, 16)
        exports(self.out)
        report = run_stage(self.root, Path(sys.executable), "sft", self.invoke)
        self.assertEqual([n for n, _ in self.calls], ["sft-validate-checkpoint", "sft-verify-export"])
        self.assertIsNone(report["resumed_from_step"])

    def test_incomplete_latest_never_falls_back_or_starts_training(self):
        checkpoint(self.out, 2)
        folder = checkpoint(self.out, 8)
        (folder / "optimizer.pt").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            run_stage(self.root, Path(sys.executable), "sft", self.invoke)
        self.assertEqual(self.calls, [])

    def test_failed_checkpoint_validation_prevents_training(self):
        checkpoint(self.out, 2)
        def fail(name, command):
            self.calls.append((name, command))
            raise RuntimeError("active manifest changed")
        with self.assertRaisesRegex(RuntimeError, "manifest changed"):
            run_stage(self.root, Path(sys.executable), "sft", fail)
        self.assertEqual(len(self.calls), 1)

    def test_finished_training_with_missing_export_does_not_repeat_steps(self):
        checkpoint(self.out, 16)
        with self.assertRaisesRegex(ValueError, "exports are incomplete"):
            run_stage(self.root, Path(sys.executable), "sft", self.invoke)
        self.assertEqual([n for n, _ in self.calls], ["sft-validate-checkpoint"])

    def test_existing_model_without_checkpoint_is_preserved(self):
        exports(self.out)
        with self.assertRaisesRegex(ValueError, "no complete checkpoint"):
            inspect_stage(self.out)
        self.assertTrue((self.out / "merged/model.safetensors").exists())

    def test_failure_return_code_and_console_output_are_logged(self):
        runner = LoggedRunner(self.root, self.root / "logs", dict(os.environ))
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "exit 7"):
            runner.step("failing", [sys.executable, "-c", "print('diagnostic'); raise SystemExit(7)"])
        summary = json.loads((self.root / "logs/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["steps"][0]["exit_code"], 7)
        self.assertEqual(summary["steps"][0]["status"], "failed")
        self.assertIn("diagnostic", (self.root / "logs/01-failing.log").read_text(encoding="utf-8"))

    def test_lock_rejects_parallel_copy_and_releases_on_exit(self):
        path = self.root / "lock"
        with workflow_lock(path):
            with self.assertRaises(RuntimeError):
                with workflow_lock(path):
                    self.fail("parallel lock was accepted")
        with workflow_lock(path):
            pass

    def test_manual_training_detection_is_scoped_to_project(self):
        scripts = self.root / "scripts"
        scripts.mkdir()
        self.assertTrue(project_training_command(["python", "-u", "scripts/01_sft.py"], self.root, self.root))
        self.assertFalse(project_training_command(["python", "scripts/01_sft.py"], self.root / "another", self.root))
        self.assertFalse(project_training_command(["python", "scripts/run_cloud_pipeline.py"], self.root, self.root))

    def test_dpo_uses_its_own_config_and_output(self):
        self.out = self.root / "outputs/dpo-mini-zh"
        report = run_stage(self.root, Path(sys.executable), "dpo", self.invoke)
        training = [command for name, command in self.calls if not name.endswith("verify-export")]
        self.assertTrue(all("configs/mini_zh_dpo.yaml" in command for command in training))
        self.assertEqual(report["output"], "outputs/dpo-mini-zh")
        self.assertEqual(report["resumed_from_step"], 2)

    def test_check_only_fresh_validates_without_starting_training(self):
        report = run_stage(self.root, Path(sys.executable), "sft", self.invoke, check_only=True)
        self.assertEqual([n for n, _ in self.calls], ["sft-validate-inputs"])
        self.assertIn("--validate_only", self.calls[0][1])
        self.assertTrue(report["inputs_verified"])
        self.assertFalse(self.out.exists())

    def test_check_only_paused_validates_without_resume(self):
        checkpoint(self.out, 8)
        report = run_stage(self.root, Path(sys.executable), "sft", self.invoke, check_only=True)
        self.assertEqual([n for n, _ in self.calls], ["sft-validate-checkpoint"])
        self.assertEqual(report["global_step"], 8)

    def test_check_only_rejects_broken_existing_export(self):
        checkpoint(self.out, 16)
        with self.assertRaisesRegex(ValueError, "exports are incomplete"):
            run_stage(self.root, Path(sys.executable), "sft", self.invoke, check_only=True)
        self.assertEqual(len(self.calls), 1)

    def test_root_state_ahead_of_checkpoint_does_not_overwrite_exports(self):
        checkpoint(self.out, 8)
        exports(self.out)
        write(self.out / "trainer_state.json", {"global_step": 16, "max_steps": 16})
        with self.assertRaisesRegex(ValueError, "ahead of the latest checkpoint"):
            run_stage(self.root, Path(sys.executable), "sft", self.invoke)
        self.assertEqual(self.calls, [])

    def test_one_and_two_step_configs_finish_without_invalid_resume(self):
        for total in (1, 2):
            with self.subTest(total=total):
                self.out = self.root / f"outputs/short-{total}"
                from run_cloud_pipeline import STAGES
                with patch.dict(STAGES, {"sft": ("scripts/01_sft.py", "configs/mini_zh_sft.yaml", f"outputs/short-{total}")}):
                    self.calls = []
                    def short(name, command):
                        self.calls.append((name, command))
                        if name.endswith("stop-at-2"):
                            self.assertIn("--merge", command)
                            checkpoint(self.out, total, total)
                            exports(self.out)
                    report = run_stage(self.root, Path(sys.executable), "sft", short)
                    self.assertIsNone(report["resumed_from_step"])
                    self.assertFalse(any("resume-and-merge" in n for n, _ in self.calls))

    def test_no_space_prevents_any_training(self):
        with patch("run_cloud_pipeline.shutil.disk_usage") as usage:
            usage.return_value.free = 1024
            with self.assertRaisesRegex(ValueError, "Insufficient disk space"):
                run_stage(self.root, Path(sys.executable), "sft", self.invoke, minimum_free=10)
        self.assertEqual(self.calls, [])

    def test_finite_nonnegative_limits(self):
        import argparse
        for value in ("nan", "inf", "-inf", "-1"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                nonnegative_finite(value)
        self.assertEqual(nonnegative_finite("0"), 0)

    def test_mirrors_apply_only_to_child_environment_and_clear_other_indices(self):
        original = {"PIP_INDEX_URL": "https://old.example/simple", "PIP_EXTRA_INDEX_URL": "https://extra.example/simple",
                    "PIP_TRUSTED_HOST": "old.example", "HF_ENDPOINT": "https://old.example"}
        env = dict(original)
        sources = configure_sources(env, DEFAULT_PYPI_INDEX, DEFAULT_TORCH_INDEX, DEFAULT_HF_ENDPOINT)
        self.assertEqual(original["HF_ENDPOINT"], "https://old.example")
        self.assertEqual(env["HF_ENDPOINT"], DEFAULT_HF_ENDPOINT)
        self.assertEqual(env["PIP_CONFIG_FILE"], os.devnull)
        self.assertEqual(env["PIP_EXTRA_INDEX_URL"], "")
        self.assertNotIn("PIP_TRUSTED_HOST", env)
        self.assertEqual(sources["torch_index"], DEFAULT_TORCH_INDEX.rstrip("/"))

    def test_install_steps_use_correct_mirror_and_exact_cuda_build(self):
        sources = configure_sources({}, DEFAULT_PYPI_INDEX, DEFAULT_TORCH_INDEX, DEFAULT_HF_ENDPOINT)
        commands = dict(install_commands(sys.executable, sys.executable, self.root / ".venv", sources))
        for name in ("bootstrap-pip", "install-profile"):
            command = commands[name]
            self.assertEqual(command[command.index("--index-url") + 1], sources["pypi_index"])
        torch_command = commands["install-torch-cu124"]
        self.assertIn("torch==2.6.0+cu124", torch_command)
        self.assertIn("--no-deps", torch_command)
        self.assertEqual(torch_command[torch_command.index("--index-url") + 1], sources["torch_index"])

    def test_source_options_reject_credentials_in_logs_and_invalid_urls(self):
        import argparse
        for value in ("http://mirror.example/simple", "https://user:secret@example.com/simple",
                      "https://example.com/?token=secret", "https://example.com/\n", "https://"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                https_source(value)
        self.assertEqual(https_source("https://mirror.example/simple/"), "https://mirror.example/simple")

    def test_source_urls_can_be_overridden_to_official_services(self):
        sources = configure_sources({}, "https://pypi.org/simple", "https://download.pytorch.org/whl/cu124",
                                    "https://huggingface.co")
        self.assertEqual(sources["hf_endpoint"], "https://huggingface.co")

    def test_setup_cannot_rebuild_its_own_interpreter(self):
        with self.assertRaisesRegex(ValueError, "destination venv"):
            validate_setup_bootstrap(Path(sys.prefix))

    def test_timeout_stops_silent_child_and_records_exit(self):
        runner = LoggedRunner(self.root, self.root / "timeout-logs", dict(os.environ), timeout_seconds=0.3)
        started = time.monotonic()
        with redirect_stdout(io.StringIO()), self.assertRaises(TimeoutError):
            runner.step("silent", [sys.executable, "-c", "import time; time.sleep(60)"])
        self.assertLess(time.monotonic() - started, 10)
        item = runner.summary["steps"][0]
        self.assertTrue(item["timed_out"])
        self.assertIsNotNone(item["exit_code"])
        self.assertEqual(item["status"], "failed")

    def test_large_logs_are_not_captured_by_default(self):
        runner = LoggedRunner(self.root, self.root / "stream-logs", dict(os.environ))
        with redirect_stdout(io.StringIO()):
            value = runner.step("stream", [sys.executable, "-c", "print('x' * 100000)"])
            captured = runner.step("capture", [sys.executable, "-c", "print('lock-line')"], capture=True)
        self.assertEqual(value, "")
        self.assertIn("lock-line", captured)
        self.assertGreater((self.root / "stream-logs/01-stream.log").stat().st_size, 100000)

    def test_signal_handlers_are_restored(self):
        previous = signal.getsignal(signal.SIGTERM)
        with self.assertRaises(PipelineInterrupted):
            with termination_signals():
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_interrupt_during_child_run_cleans_up_and_records_status(self):
        runner = LoggedRunner(self.root, self.root / "interrupt-logs", dict(os.environ))
        with redirect_stdout(io.StringIO()), \
                patch("run_cloud_pipeline.queue.Queue.get", side_effect=PipelineInterrupted(signal.SIGTERM)), \
                self.assertRaises(PipelineInterrupted):
            runner.step("interrupted", [sys.executable, "-c", "import time; time.sleep(60)"])
        self.assertEqual(runner.summary["steps"][0]["status"], "interrupted")
        self.assertIsNotNone(runner.summary["steps"][0]["exit_code"])

    @unittest.skipUnless(os.name == "posix" and Path("/proc").is_dir(), "Requires Linux process groups and /proc")
    def test_timeout_kills_descendant_even_if_leader_exits_first(self):
        child_pid = self.root / "child.pid"
        script = ("import subprocess, sys, time; from pathlib import Path; "
                  "p = subprocess.Popen([sys.executable, '-c', "
                  "'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)']); "
                  f"Path({str(child_pid)!r}).write_text(str(p.pid)); time.sleep(60)")
        runner = LoggedRunner(self.root, self.root / "group-logs", dict(os.environ), timeout_seconds=1)
        with redirect_stdout(io.StringIO()), self.assertRaises(TimeoutError):
            runner.step("group", [sys.executable, "-c", script])
        pid = int(child_pid.read_text())
        status = Path(f"/proc/{pid}/stat")
        for _ in range(20):
            try:
                process_state = status.read_text().split()[2]
            except (FileNotFoundError, ProcessLookupError):
                # /proc can disappear between lookup/open/read after successful cleanup.
                break
            if process_state == "Z":
                break
            time.sleep(0.05)
        else:
            os.kill(pid, signal.SIGKILL)
            self.fail("Descendant survived process-group cleanup")

    def test_layout_rejects_silent_output_override_and_wrong_dpo_source(self):
        configs = {"sft": {"out_dir": "outputs/sft-mini-zh"},
                   "dpo": {"out_dir": "outputs/dpo-mini-zh", "model": "outputs/sft-mini-zh/merged"}}
        validate_layout(self.root, configs)
        configs["sft"]["out_dir"] = "outputs/another-run"
        with self.assertRaisesRegex(ValueError, "config out_dir"):
            validate_layout(self.root, configs)
        configs["sft"]["out_dir"] = "outputs/sft-mini-zh"
        configs["dpo"]["model"] = "some-other-model"
        with self.assertRaisesRegex(ValueError, "DPO model"):
            validate_layout(self.root, configs)

    def test_unwritable_log_summary_does_not_hide_original_error(self):
        runner = LoggedRunner(self.root, self.root / "errors", dict(os.environ))
        from contextlib import redirect_stderr
        with redirect_stderr(io.StringIO()) as console, patch.object(runner, "save", side_effect=OSError("disk full")):
            runner.save_best_effort()
        self.assertIn("disk full", console.getvalue())

    def test_main_reports_startup_write_failure_without_traceback(self):
        from contextlib import redirect_stderr
        with patch("sys.argv", ["pipeline", "--check-only"]), patch("run_cloud_pipeline.ROOT", self.root), \
                patch("run_cloud_pipeline.LoggedRunner", side_effect=OSError("read-only filesystem")), \
                redirect_stderr(io.StringIO()) as console:
            result = main()
        self.assertEqual(result, 1)
        self.assertIn("read-only filesystem", console.getvalue())

    def test_check_only_main_defers_fresh_dpo_until_sft_exists(self):
        from run_cloud_pipeline import LoggedRunner as RealRunner
        with patch("sys.argv", ["pipeline", "--check-only", "--with-dpo", "--python", sys.executable]), \
                patch("run_cloud_pipeline.ROOT", self.root), patch("run_cloud_pipeline.disk_check"), \
                patch("run_cloud_pipeline.ensure_no_manual_training"), \
                patch.object(RealRunner, "step", return_value="freeze\n"), redirect_stdout(io.StringIO()):
            result = main()
        self.assertEqual(result, 0)
        summary = next((self.root / "outputs/cloud-runs").glob("*/summary.json"))
        state = json.loads(summary.read_text(encoding="utf-8"))
        self.assertEqual(state["stages"]["dpo"]["status"], "pending_sft_export")
        self.assertFalse(state["stages"]["dpo"]["inputs_verified"])

    def test_existing_cache_settings_cannot_redirect_downloads_to_system_disk(self):
        environments = []
        def record(name, command, capture=False):
            return "freeze\n"
        from run_cloud_pipeline import LoggedRunner as RealRunner
        original_init = RealRunner.__init__
        def remember(instance, root, log_dir, environment, timeout_seconds=1800):
            environments.append(dict(environment))
            original_init(instance, root, log_dir, environment, timeout_seconds)
        old = {"HF_HUB_CACHE": "/root/old-hub", "HF_DATASETS_CACHE": "/root/old-data",
               "TRANSFORMERS_CACHE": "/root/old-models", "HUGGINGFACE_HUB_CACHE": "/root/old-legacy"}
        with patch.dict(os.environ, old), patch("sys.argv", ["pipeline", "--check-only", "--python", sys.executable]), \
                patch("run_cloud_pipeline.ROOT", self.root), patch("run_cloud_pipeline.disk_check"), \
                patch("run_cloud_pipeline.ensure_no_manual_training"), patch.object(RealRunner, "__init__", remember), \
                patch.object(RealRunner, "step", side_effect=record), redirect_stdout(io.StringIO()):
            self.assertEqual(main(), 0)
            self.assertEqual(os.environ["HF_HUB_CACHE"], old["HF_HUB_CACHE"])
        env = environments[0]
        for name in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "XDG_CACHE_HOME", "TMPDIR"):
            self.assertTrue(Path(env[name]).is_relative_to(self.root))
        self.assertNotIn("TRANSFORMERS_CACHE", env)
        self.assertNotIn("HUGGINGFACE_HUB_CACHE", env)


if __name__ == "__main__":
    unittest.main()
