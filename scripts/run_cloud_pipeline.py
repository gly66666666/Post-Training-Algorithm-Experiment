#!/usr/bin/env python
"""Run the CUDA 12.4 Chinese pilot with checks, logs and checkpoint recovery."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from urllib.parse import urlsplit

from training_runtime import resolve_resume, weight_files, write_json

ROOT = Path(__file__).resolve().parents[1]
STAGES = {
    "sft": ("scripts/01_sft.py", "configs/mini_zh_sft.yaml", "outputs/sft-mini-zh"),
    "dpo": ("scripts/05_dpo.py", "configs/mini_zh_dpo.yaml", "outputs/dpo-mini-zh"),
}
DEFAULT_PYPI_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
DEFAULT_TORCH_INDEX = "https://mirror.sjtu.edu.cn/pytorch-wheels/cu124/"
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"


class PipelineInterrupted(KeyboardInterrupt):
    def __init__(self, signum):
        self.signum = signum
        super().__init__(f"Received signal {signum}")


@contextmanager
def termination_signals():
    """Convert terminal/service shutdown into normal cleanup of the child group."""
    previous = {}
    def stop(signum, frame):
        signal.signal(signum, signal.SIG_IGN)
        raise PipelineInterrupted(signum)
    try:
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            signum = getattr(signal, name, None)
            if signum is not None:
                previous[signum] = signal.signal(signum, stop)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def nonnegative_finite(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be a finite, non-negative number")
    return number


def https_source(value):
    try:
        parts = urlsplit(value)
        valid = (parts.scheme == "https" and parts.hostname and not parts.username and not parts.password
                 and not parts.query and not parts.fragment and not any(c.isspace() for c in value))
    except ValueError:
        valid = False
    if not valid:
        raise argparse.ArgumentTypeError("use an HTTPS index/endpoint URL without credentials, query or fragment")
    return value.rstrip("/")


def configure_sources(environment, pypi, torch, hf):
    sources = {"pypi_index": https_source(pypi), "torch_index": https_source(torch),
               "hf_endpoint": https_source(hf)}
    # Limit this configuration to our subprocesses; do not change ~/.pip or shell profiles.
    environment.update(PIP_CONFIG_FILE=os.devnull, PIP_INDEX_URL=sources["pypi_index"],
                       PIP_EXTRA_INDEX_URL="", PIP_FIND_LINKS="", PIP_NO_INDEX="0",
                       HF_ENDPOINT=sources["hf_endpoint"])
    environment.pop("PIP_TRUSTED_HOST", None)
    environment.setdefault("HF_HUB_DISABLE_XET", "1")
    environment.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    environment.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    environment.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    return sources


def install_commands(bootstrap, python, env_dir, sources):
    common = ["install", "--no-cache-dir", "--timeout", "60", "--retries", "3"]
    return [
        ("create-venv", [str(bootstrap), "-m", "venv", "--without-pip", str(env_dir)]),
        ("bootstrap-pip", [str(bootstrap), "-m", "pip", "--python", str(env_dir), *common,
                           "--upgrade", "pip", "--index-url", sources["pypi_index"]]),
        ("install-torch-cu124", [str(python), "-m", "pip", *common, "torch==2.6.0+cu124",
                                "--no-deps", "--index-url", sources["torch_index"]]),
        ("install-profile", [str(python), "-m", "pip", *common, "-r", "requirements.train.cu124.txt",
                             "--index-url", sources["pypi_index"]]),
    ]


def validate_setup_bootstrap(env_dir):
    if Path(sys.prefix).resolve() == Path(env_dir).resolve():
        raise ValueError("--setup must use the image/system Python, not the destination venv. "
                         "Run deactivate, unset BOOTSTRAP_PYTHON, then run --setup again.")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def workflow_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            if path.stat().st_size == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError("Another cloud pipeline holds the project lock; do not start a second copy") from exc
    try:
        yield
    finally:
        handle.close()


def has_exports(output):
    for name in ("adapter", "merged"):
        folder = output / name
        if not (folder / "tokenizer_config.json").is_file():
            return False
        config = "adapter_config.json" if name == "adapter" else "config.json"
        if not (folder / config).is_file():
            return False
        try:
            read_json(folder / config)
            read_json(folder / "tokenizer_config.json")
            weight_files(folder, safe_only=True)
        except (OSError, ValueError):
            return False
    return True


def inspect_stage(output):
    output = Path(output)
    candidates = [p for p in output.glob("checkpoint-*") if p.is_dir() and re.fullmatch(r"checkpoint-\d+", p.name)]
    if not candidates:
        if any((output / name).exists() for name in ("adapter", "merged", "trainer_state.json")):
            raise ValueError(f"{output}: existing results have no complete checkpoint; preserve them and inspect the logs")
        return {"status": "fresh"}
    checkpoint = max(candidates, key=lambda p: int(p.name.split("-")[-1]))
    # Completeness first; the production --validate_only call then checks the ACTIVE data/config/model.
    manifest = read_json(checkpoint / "run_manifest.json")
    checkpoint = Path(resolve_resume(str(checkpoint), output, manifest))
    state = read_json(checkpoint / "trainer_state.json")
    step, total = state["global_step"], state.get("max_steps")
    if type(total) is not int or total <= 0 or not 0 < step <= total:
        raise ValueError(f"{checkpoint}: invalid global_step/max_steps")
    if (output / "trainer_state.json").is_file():
        recorded_step = read_json(output / "trainer_state.json").get("global_step")
        if type(recorded_step) is not int or recorded_step > step:
            # A run that ends on a step which is not a save_steps multiple leaves the
            # root state ahead of the newest checkpoint. Both exports already exist in
            # that case, because merge happens only after training returns. Treat it as
            # complete; anything else is genuine damage and must be inspected.
            if (type(recorded_step) is int and type(total) is int
                    and 0 < recorded_step <= total and has_exports(output)):
                return {"status": "complete", "checkpoint": str(checkpoint),
                        "global_step": recorded_step, "max_steps": total,
                        "checkpoint_is_behind_final_step": True}
            raise ValueError(f"{output}: root trainer state is invalid or ahead of the latest checkpoint; "
                             "preserve the exports and inspect missing checkpoints before resuming")
    status = "paused" if step < total else "complete" if has_exports(output) else "trained_without_exports"
    return {"status": status, "checkpoint": str(checkpoint), "global_step": step, "max_steps": total}


def run_stage(root, python, stage, invoke, minimum_free=0, check_only=False):
    entry, config, directory = STAGES[stage]
    output = root / directory
    command = [str(python), "-u", entry, "--config", config, "--out_dir", directory]
    state = inspect_stage(output)
    started_fresh = state["status"] == "fresh"
    if started_fresh and check_only:
        invoke(stage + "-validate-inputs", command + ["--validate_only"])
        return {**state, "inputs_verified": True, "output": directory}
    if started_fresh:
        disk_check(root, minimum_free)
        invoke(stage + "-stop-at-2", command + ["--stop_after_steps", "2", "--merge"])
        state = inspect_stage(output)
        if not ((state["status"] == "paused" and state["global_step"] == 2)
                or (state["status"] == "complete" and state["global_step"] <= 2)):
            raise ValueError(f"{stage}: expected a complete step-2 checkpoint, or a finished run of at most 2 steps")
    checkpoint = state["checkpoint"]
    invoke(stage + "-validate-checkpoint", command + ["--resume_from_checkpoint", checkpoint, "--validate_only"])
    resumed_from = None
    if state["status"] == "trained_without_exports":
        raise ValueError(f"{stage}: training already reached its last step, but exports are incomplete. "
                         "Preserve the checkpoint and repair the export; do not repeat optimizer steps.")
    if state["status"] == "paused" and check_only:
        return {**state, "inputs_verified": True, "output": directory}
    if state["status"] == "paused":
        disk_check(root, minimum_free)
        resumed_from = state["global_step"]
        invoke(stage + "-resume-and-merge", command + ["--resume_from_checkpoint", checkpoint, "--merge"])
        state = inspect_stage(output)
    if state["status"] != "complete":
        raise ValueError(f"{stage}: training did not produce complete adapter/merged exports")
    invoke(stage + "-verify-export", [str(python), "scripts/cloud_checks.py", "export", str(output), state["checkpoint"]])
    return {**state, "started_fresh": started_fresh, "resumed_from_step": resumed_from,
            "exports_verified": True, "output": directory}


class LoggedRunner:
    def __init__(self, root, log_dir, environment, timeout_seconds=1800):
        self.root, self.log_dir, self.environment = Path(root), Path(log_dir), environment
        self.timeout_seconds = timeout_seconds
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.summary = {"status": "running", "started_utc": utc_now(), "steps": [], "stages": {}}
        self.save()

    def save(self):
        write_json(self.log_dir / "summary.json", self.summary)

    def save_best_effort(self):
        try:
            self.save()
        except OSError as exc:
            print(f"[log-error] Cannot write summary: {exc}", file=sys.stderr, flush=True)

    @staticmethod
    def stop_child(process):
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            elif process.poll() is None:
                process.terminate()
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
        # The group leader may exit before a descendant that still owns the GPU.
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def step(self, name, command, capture=False):
        log = self.log_dir / f"{len(self.summary['steps']) + 1:02d}-{name}.log"
        item = {"name": name, "command": list(map(str, command)), "log": str(log),
                "status": "running", "started_utc": utc_now()}
        self.summary["steps"].append(item)
        self.save()
        print(f"\n[step] {name}\n[log] {log}", flush=True)
        process, captured, reader = None, [], None
        stopped, messages = threading.Event(), queue.Queue(maxsize=128)
        def deliver(message):
            while not stopped.is_set():
                try:
                    messages.put(message, timeout=0.2)
                    return
                except queue.Full:
                    pass
        def read_output():
            try:
                for line in process.stdout:
                    deliver(("line", line))
                    if stopped.is_set():
                        break
            except Exception as exc:
                deliver(("error", exc))
            finally:
                deliver(("end", None))
                process.stdout.close()
        try:
            with log.open("w", encoding="utf-8", newline="\n") as handle:
                process = subprocess.Popen(item["command"], cwd=self.root, env=self.environment,
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                    start_new_session=os.name == "posix")
                reader = threading.Thread(target=read_output, daemon=True)
                reader.start()
                deadline = time.monotonic() + self.timeout_seconds if self.timeout_seconds else None
                while True:
                    if deadline is not None and time.monotonic() >= deadline:
                        item["timed_out"] = True
                        raise TimeoutError(f"{name} exceeded {self.timeout_seconds:g} seconds; see {log}")
                    try:
                        kind, line = messages.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if kind == "end":
                        break
                    if kind == "error":
                        raise line
                    print(line, end="", flush=True)
                    handle.write(line)
                    handle.flush()
                    if capture:
                        captured.append(line)
                try:
                    remaining = max(0.001, deadline - time.monotonic()) if deadline is not None else None
                    code = process.wait(timeout=remaining)
                except subprocess.TimeoutExpired as exc:
                    item["timed_out"] = True
                    raise TimeoutError(f"{name} exceeded {self.timeout_seconds:g} seconds; see {log}") from exc
                item["exit_code"] = code
                if code:
                    raise RuntimeError(f"{name} failed (exit {code}); see {log}")
        except BaseException as exc:
            if process is not None:
                try:
                    self.stop_child(process)
                except (OSError, subprocess.TimeoutExpired) as cleanup_error:
                    item["cleanup_error"] = str(cleanup_error)
                item["exit_code"] = process.poll()
            item.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=str(exc), finished_utc=utc_now())
            self.save_best_effort()
            raise
        finally:
            stopped.set()
            if reader is not None:
                reader.join(timeout=1)
        item.update(status="passed", finished_utc=utc_now())
        self.save()
        return "".join(captured)


def disk_check(root, minimum):
    free = shutil.disk_usage(root).free / 2**30
    print(f"[disk] {root}: {free:.2f} GiB free (required {minimum:.2f})", flush=True)
    if free < minimum:
        raise ValueError("Insufficient disk space. Back up and inspect existing files; no files were automatically removed.")
    if hasattr(os, "statvfs"):
        usage = os.statvfs(root)
        if usage.f_files > 0 and usage.f_favail == 0:
            raise ValueError(f"No free filesystem inodes: {root}")


def project_training_command(tokens, cwd, root):
    names = {"01_sft.py", "05_dpo.py"}
    for token in tokens:
        if Path(token).name in names:
            entry = Path(token) if Path(token).is_absolute() else Path(cwd) / token
            if entry.parent.resolve() == (Path(root) / "scripts").resolve():
                return True
    return False


def ensure_no_manual_training(root):
    if os.name != "posix" or not Path("/proc").is_dir():
        return
    for process in Path("/proc").iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        try:
            tokens = (process / "cmdline").read_bytes().decode("utf-8", errors="replace").strip("\0").split("\0")
            cwd = (process / "cwd").resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if project_training_command(tokens, cwd, root):
            raise RuntimeError(f"Existing project training process PID {process.name}; wait for it to finish before running this pipeline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Run checks without training or model-weight download")
    parser.add_argument("--with-dpo", action="store_true", help="Continue from SFT to the 64-pair DPO pilot")
    parser.add_argument("--setup", action="store_true", help="Install the cu124 profile in the project venv first")
    parser.add_argument("--python", help="Existing training interpreter; default is .venv-cu124/bin/python")
    parser.add_argument("--pypi-index", type=https_source,
                        default=os.environ.get("CLOUD_PYPI_INDEX_URL", DEFAULT_PYPI_INDEX),
                        help="pip mirror (default: Tsinghua); or set CLOUD_PYPI_INDEX_URL")
    parser.add_argument("--torch-index", type=https_source,
                        default=os.environ.get("CLOUD_TORCH_INDEX_URL", DEFAULT_TORCH_INDEX),
                        help="cu124 wheel mirror (default: SJTU); or set CLOUD_TORCH_INDEX_URL")
    parser.add_argument("--hf-endpoint", type=https_source,
                        default=os.environ.get("HF_ENDPOINT", DEFAULT_HF_ENDPOINT),
                        help="model/tokenizer endpoint (default: HF-Mirror); or set HF_ENDPOINT")
    parser.add_argument("--min-free-gb", type=nonnegative_finite, default=10.0,
                        help="Required free GiB before checks/setup/training (default: 10)")
    parser.add_argument("--step-timeout-minutes", type=nonnegative_finite, default=30.0,
                        help="Maximum minutes per subprocess, including silent downloads; 0 disables (default: 30)")
    args = parser.parse_args()
    if args.setup and args.python:
        parser.error("--setup uses the project venv; omit --python")
    environment = dict(os.environ)
    sources = configure_sources(environment, args.pypi_index, args.torch_index, args.hf_endpoint)
    for name, path in (("HF_HOME", ROOT / ".cache" / "huggingface"),
                       ("HF_HUB_CACHE", ROOT / ".cache" / "huggingface" / "hub"),
                       ("HF_DATASETS_CACHE", ROOT / ".cache" / "huggingface" / "datasets"),
                       ("XDG_CACHE_HOME", ROOT / ".cache"), ("TMPDIR", ROOT / ".cache" / "tmp")):
        environment[name] = str(path)
    # Legacy variables otherwise override HF_HOME and may fill the small system disk.
    environment.pop("TRANSFORMERS_CACHE", None)
    environment.pop("HUGGINGFACE_HUB_CACHE", None)
    environment.update(TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1", PYTHONUTF8="1", PIP_NO_INPUT="1")
    env_dir = ROOT / ".venv-cu124"
    default_python = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = Path(os.path.abspath(args.python)) if args.python else default_python  # Do not resolve venv symlinks.
    log_dir = ROOT / "outputs" / "cloud-runs" / (datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
    runner = None
    try:
        with termination_signals(), workflow_lock(ROOT / "outputs" / ".cloud-pipeline.lock"):
            runner = LoggedRunner(ROOT, log_dir, environment, args.step_timeout_minutes * 60)
            runner.summary["download_sources"] = sources
            runner.save()
            print("[sources] " + json.dumps(sources, ensure_ascii=False), flush=True)
            for name in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "XDG_CACHE_HOME", "TMPDIR"):
                path = Path(environment[name])
                path.mkdir(parents=True, exist_ok=True)
                disk_check(path, args.min_free_gb)
            disk_check(log_dir, args.min_free_gb)
            ensure_no_manual_training(ROOT)
            if args.setup:
                validate_setup_bootstrap(env_dir)
                disk_check(ROOT, args.min_free_gb)
                for name, command in install_commands(sys.executable, python, env_dir, sources):
                    runner.step(name, command)
            if not python.is_file():
                raise ValueError(f"Training Python not found: {python}. Run with --setup to create the project environment.")
            runner.step("repository", [str(python), "scripts/00_check_repo.py"])
            runner.step("offline-tests", [str(python), "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"])
            runner.step("dependencies", [str(python), "-m", "pip", "check"])
            runner.step("pipeline-layout", [str(python), "scripts/cloud_checks.py", "layout", str(ROOT)])
            runner.step("cuda-and-versions", [str(python), "scripts/00_check_cu124.py", "--require-cuda"])
            runner.step("data", [str(python), "scripts/00_validate_data.py", "--mini_dir", "data/mini_zh"])
            runner.step("config-api", [str(python), "scripts/00_lint_config.py",
                "--config", "configs/mini_zh_sft.yaml", "--config", "configs/mini_zh_dpo.yaml"])
            runner.step("trainer-preparation", [str(python), "tests/check_trainer_preparation.py",
                "--report", str(log_dir / "trainer-preparation.json")])
            freeze = runner.step("environment-lock", [str(python), "-m", "pip", "freeze"], capture=True)
            (log_dir / "environment.lock.txt").write_text(freeze, encoding="utf-8")
            for stage in (("sft", "dpo") if args.with_dpo else ("sft",)):
                if not args.check_only:
                    ensure_no_manual_training(ROOT)
                # A fresh DPO has no local starting model until SFT is exported.
                if (args.check_only and stage == "dpo"
                        and not has_exports(ROOT / STAGES["sft"][2])):
                    state = inspect_stage(ROOT / STAGES["dpo"][2])
                    if state["status"] != "fresh":
                        raise ValueError("Existing DPO cannot be validated: its SFT merged source is missing/incomplete")
                    runner.summary["stages"][stage] = {"status": "pending_sft_export", "inputs_verified": False}
                    print("[deferred] DPO checkpoint/input validation needs a completed SFT export", flush=True)
                else:
                    runner.summary["stages"][stage] = run_stage(
                        ROOT, python, stage, runner.step, args.min_free_gb, check_only=args.check_only)
                runner.save()
            runner.summary.update(status="passed", check_only=args.check_only, finished_utc=utc_now())
            runner.save()
    except KeyboardInterrupt as exc:
        if runner is not None:
            runner.summary.update(status="interrupted", error=str(exc), finished_utc=utc_now())
            runner.save_best_effort()
        print(f"\n[interrupted] Rerun the same command to validate and resume. Logs: {log_dir}", flush=True)
        return 128 + getattr(exc, "signum", signal.SIGINT)
    except Exception as exc:
        if runner is not None:
            runner.summary.update(status="failed", error=str(exc), finished_utc=utc_now())
            runner.save_best_effort()
        print(f"\n[failed] {exc}\n[summary] {log_dir / 'summary.json'}", file=sys.stderr, flush=True)
        return 1
    print(f"\n[passed] {'checks only' if args.check_only else 'requested training stages'}\n[summary] {log_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
