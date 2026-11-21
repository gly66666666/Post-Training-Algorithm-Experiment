"""SFT, immediate model preservation, and resumable LoRA analysis on Hengyuan Linux."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
import uuid
import zipfile

from backup_run import pack
from data_contracts import ROOT, digest, file_sha256, require
from memory_runtime import OFFLOAD_ENV
from model_download import REPO, REVISION
from reviewed_cloud import audit
from run_cloud_pipeline import (DEFAULT_HF_ENDPOINT, DEFAULT_PYPI_INDEX, DEFAULT_TORCH_INDEX, configure_sources,
                                ensure_no_manual_training, https_source, termination_signals, workflow_lock)
from run_next_session import BudgetRunner, gpu_samples, setup_python, verify_source_bundle
from sft_study_delivery import DEFAULT_PREFIX, authenticate, namespace, oss_tool, receipt_for, verify_archive
from training_runtime import resolve_resume, weight_files, write_json

STEPS = 384
PLAN = ROOT / "configs/reviewed_session.json"
HISTORY = ROOT / "configs/sft_study_history.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def require_source():
    verify_source_bundle(ROOT)
    history = read(HISTORY)
    plan = read(PLAN)
    require(history["validation_sha256"] == file_sha256(ROOT / plan["data_dir"] / "eval_validation.jsonl"),
            "Historical regression IDs refer to a different validation snapshot")
    from data_contracts import read_jsonl
    validation = {row["id"]: row["prompt_hash"]
                  for row in read_jsonl(ROOT / plan["data_dir"] / "eval_validation.jsonl", "eval")}
    require(len(history["cases"]) == 5 and all(validation.get(row["id"]) == row["prompt_hash"] for row in history["cases"]),
            "Historical IDs or prompt hashes differ")
    return plan


def update(output, **fields):
    path = output / "status.json"
    state = read(path) if path.is_file() else {}
    state.update(**fields, updated_utc=now())
    write_json(path, state)


class Delivery:
    def __init__(self, output, run_id, remote, executable):
        self.output = output
        self.run_id = run_id
        self.remote = remote
        self.executable = executable
        self.spool = output / "delivery"
        self.spool.mkdir(exist_ok=True)
        self.jobs_path = self.spool / "jobs.json"
        self.state_path = self.spool / "status.json"
        self.jobs = read(self.jobs_path) if self.jobs_path.exists() else {}
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.futures = {}

    def command(self, *args):
        result = subprocess.run([self.executable, *map(str, args)], cwd=self.spool, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=2400)
        if result.returncode:
            raise RuntimeError(f"OSS cp failed (exit {result.returncode}); check quota, network and login")

    def upload_verify(self, path, name, item):
        state = read(self.state_path) if self.state_path.exists() else {}
        previous = state.get(name, {})
        if previous.get("verified") and previous.get("sha256") == item["sha256"]:
            return
        remote = self.remote + name
        readback = self.spool / ("recheck-" + name)
        if previous.get("uploaded") != item["sha256"]:
            print(f"[OSS 上传] {remote} ({item['bytes'] / 2**20:.1f} MiB)", flush=True)
            self.command("cp", path, remote, "-f", "-p=4")
            state[name] = {"uploaded": item["sha256"]}
            write_json(self.state_path, state)
        print(f"[OSS 回读] {remote}", flush=True)
        self.command("cp", remote, readback, "-f", "-p=4", "-tempFileDir=" + str(self.spool))
        try:
            verify_archive(readback, item)
        except (ValueError, zipfile.BadZipFile):
            state[name] = {"uploaded": None}
            write_json(self.state_path, state)
            readback.unlink(missing_ok=True)
            raise
        readback.unlink()
        state[name] = {"uploaded": item["sha256"], "sha256": item["sha256"], "verified": True}
        write_json(self.state_path, state)
        print(f"[OSS 已校验] {remote}", flush=True)

    def preflight(self):
        path = self.spool / "healthcheck.zip"
        if not path.exists():
            with zipfile.ZipFile(path, "x") as archive:
                archive.writestr("healthcheck.json", json.dumps({"session": self.run_id}))
        self.upload_verify(path, path.name, receipt_for(path, self.run_id, "healthcheck"))

    def deliver(self, tag, job):
        source = Path(job["source"])
        archive = self.spool / (tag + ".artifact.zip")
        checksum_file = archive.with_suffix(".zip.sha256")
        # pack renames the ZIP before it writes the sidecar. Restore that tiny transaction if interrupted.
        if archive.exists() and not checksum_file.exists():
            with zipfile.ZipFile(archive) as zipped:
                require(zipped.testzip() is None and "BACKUP_MANIFEST.json" in zipped.namelist(),
                        f"Interruption left a damaged archive: {archive}")
            checksum_file.write_text(file_sha256(archive) + "  " + archive.name + "\n", encoding="ascii")
        if not archive.exists():
            pack(source, archive, includes=None if job["compact"] else ["."], result_root=source,
                 compact=job["compact"], restart_partial=True)
        item = receipt_for(archive, self.run_id, tag)
        require(checksum_file.read_text(encoding="ascii").split()[0] == item["sha256"], f"Archive changed: {tag}")
        self.upload_verify(archive, item["name"], item)
        path = self.spool / (tag + ".receipt.zip")
        if not path.exists():
            temporary = path.with_suffix(".partial")
            with zipfile.ZipFile(temporary, "w") as receipt_zip:
                receipt_zip.writestr("receipt.json", json.dumps(item, ensure_ascii=False))
            temporary.replace(path)
        from sft_study_delivery import read_receipt
        require(read_receipt(path, self.run_id, tag) == item, f"Receipt content differs: {tag}")
        self.upload_verify(path, path.name, receipt_for(path, self.run_id, tag + "-receipt"))
        return item

    def submit(self, tag, source, compact=False):
        entry = {"source": str(source), "compact": compact}
        require(tag not in self.jobs or self.jobs[tag] == entry, f"Artifact job changed: {tag}")
        self.jobs[tag] = entry
        write_json(self.jobs_path, self.jobs)
        if tag not in self.futures:
            self.futures[tag] = self.executor.submit(self.deliver, tag, entry)

    def resume(self):
        for tag, job in list(self.jobs.items()):
            self.submit(tag, Path(job["source"]), job["compact"])

    def finish(self):
        errors = {}
        for attempt in range(6):
            errors = {}
            for tag, future in self.futures.items():
                try:
                    future.result()
                except Exception as exc:
                    errors[tag] = str(exc)
                    print(f"[OSS 待重试] {tag}: {exc}", flush=True)
            if not errors:
                break
            if attempt < 5:
                time.sleep(min(30, 5 * (attempt + 1)))
                for tag in errors:
                    self.futures[tag] = self.executor.submit(self.deliver, tag, self.jobs[tag])
        return errors


def latest_checkpoint(training, steps=STEPS):
    manifest_path = training / "run_manifest.json"
    if not manifest_path.is_file():
        return None, 0
    manifest = read(manifest_path)
    candidates = sorted((path for path in training.glob("checkpoint-*")
                         if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()),
                        key=lambda p: int(p.name.rsplit("-", 1)[1]), reverse=True)
    for candidate in candidates:
        try:
            resolve_resume(str(candidate), training, manifest)
            state = read(candidate / "trainer_state.json")
            require(state.get("max_steps") == steps and 0 < state.get("global_step", 0) <= steps,
                    "Checkpoint optimizer-step plan differs")
            return candidate, state["global_step"]
        except (OSError, ValueError, KeyError) as exc:
            print(f"[checkpoint 跳过] {candidate.name}: {exc}", flush=True)
    return None, 0


def oom(runner):
    last = runner.summary["steps"][-1]
    with Path(last["log"]).open("rb") as stream:
        stream.seek(max(stream.seek(0, os.SEEK_END) - 65536, 0))
        tail = stream.read().lower()
    return b"cuda out of memory" in tail or b"torch.outofmemoryerror" in tail or b"cuda error: out of memory" in tail


def batch_candidates(free_bytes):
    gib = free_bytes / 2**30
    return [size for size, floor in ((8, 36), (4, 23), (2, 15), (1, 0)) if gib >= floor]


def configuration(runner, python, plan, base, output, active):
    result = runner.step("gpu-memory", [str(python), "-c",
        "import json, torch; assert torch.cuda.device_count()==1; "
        "f,t=torch.cuda.mem_get_info(); print(json.dumps({'free':f,'total':t,'name':torch.cuda.get_device_name(0)}))"],
        capture=True)
    # LoggedRunner returns captured stdout as text, preserving probe warnings above it.
    gpu = json.loads(result.strip().splitlines()[-1])
    write_json(output / "gpu.json", gpu)
    train = {"bf16": True, "num_train_epochs": 1, "learning_rate": 5e-5, "lr_scheduler_type": "cosine",
             "warmup_ratio": 0.03, "gradient_checkpointing": True, "logging_steps": 8,
             "eval_strategy": "steps", "eval_steps": 96, "per_device_eval_batch_size": 1,
             "save_strategy": "steps", "save_steps": 32, "save_total_limit": 3, "report_to": []}
    config = {"seed": 42, "model": str(base), "model_revision": REVISION, "dtype": "bfloat16",
              "attn_implementation": "sdpa", "data": str(ROOT / plan["data_dir"] / "sft_train.jsonl"),
              "eval_data": str(ROOT / plan["data_dir"] / "sft_validation.jsonl"),
              "peft": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "bias": "none",
                       "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                       "trainable_token_indices": [151645]},
              "sft": {"max_length": 1536, "packing": False, "assistant_only_loss": True}, "train": train}
    attempts = [(active["batch"], active.get("offload", False))] if active else []
    ceiling = active["batch"] if active else 8
    attempts += [(size, False) for size in batch_candidates(gpu["free"]) if size <= ceiling]
    attempts.append((1, True))
    return config, list(dict.fromkeys(attempts))


def train_sft(runner, python, plan, base, output):
    job_path = output / "training-choice.json"
    active = read(job_path) if job_path.exists() else None
    config, attempts = configuration(runner, python, plan, base, output, active)
    for batch, offload in attempts:
        # Changing batch is allowed only when no completed step-2 checkpoint exists.
        directory = output / "training" / f"batch-{batch}"
        checkpoint, step = latest_checkpoint(directory)
        if active:
            chosen = output / "training" / f"batch-{active['batch']}"
            if latest_checkpoint(chosen)[1] > 0 and batch != active["batch"]:
                raise RuntimeError("Existing checkpoint pins the batch size; rerun with the same GPU capacity")
        config["train"].update(per_device_train_batch_size=batch, gradient_accumulation_steps=8 // batch)
        config_path = output / "configs" / f"sft-batch-{batch}.json"
        if config_path.exists():
            require(digest(read(config_path)) == digest(config), "Existing training config differs")
        else:
            write_json(config_path, config)
        write_json(job_path, {"batch": batch, "effective_batch": 8, "offload": offload})
        cmd = [str(python), "-u", "scripts/01_sft.py", "--config", str(config_path), "--out_dir", str(directory),
               "--max_steps", str(STEPS)]
        if step == STEPS:
            return checkpoint, directory
        if offload:
            runner.environment[OFFLOAD_ENV] = "1"
        else:
            runner.environment.pop(OFFLOAD_ENV, None)
        opt = ["--resume_from_checkpoint", str(checkpoint)] if checkpoint else []
        try:
            if step == 0:
                # A successful production step-2 checkpoint is the batch probe and starting checkpoint.
                directory.mkdir(parents=True, exist_ok=True)
                for incomplete in directory.glob("checkpoint-*"):
                    if incomplete.is_dir() and incomplete.name.removeprefix("checkpoint-").isdigit():
                        incomplete.rename(incomplete.with_name("incomplete-" + incomplete.name + "-" + uuid.uuid4().hex[:6]))
                runner.step(f"sft-batch-{batch}-probe", cmd + opt + ["--stop_after_steps", "2"])
                checkpoint, step = latest_checkpoint(directory)
                require(step == 2, "Batch probe did not produce a complete step-2 checkpoint")
                opt = ["--resume_from_checkpoint", str(checkpoint)]
            for retry in range(2):
                try:
                    runner.step("sft-resume", cmd + opt)
                    break
                except RuntimeError:
                    checkpoint, saved_step = latest_checkpoint(directory)
                    if saved_step == STEPS:
                        break
                    if not (checkpoint and oom(runner) and not offload and retry == 0):
                        raise
                    runner.environment[OFFLOAD_ENV] = "1"
                    offload = True
                    write_json(job_path, {"batch": batch, "effective_batch": 8, "offload": True})
                    opt = ["--resume_from_checkpoint", str(checkpoint)]
                    print("[显存恢复] 启用 CPU 激活卸载，从同批次 checkpoint 续跑", flush=True)
            final, step = latest_checkpoint(directory)
            require(step == STEPS, f"SFT planned {STEPS} steps, verified final checkpoint step {step}")
            return final, directory
        except RuntimeError:
            _, step = latest_checkpoint(directory)
            if step or not oom(runner):
                raise
            print(f"[显存恢复] batch={batch} 在步数 2 前显存不足，尝试更低批次或 CPU 卸载", flush=True)
    raise RuntimeError("No batch passed the real GPU training probe")


def install_adapter(checkpoint, training, destination, base):
    source = checkpoint
    if not destination.exists():
        staging = destination.with_name("adapter-staging-" + uuid.uuid4().hex[:6])
        staging.mkdir(parents=True)
        for file in source.iterdir():
            if file.is_file() and file.suffix in {".json", ".safetensors", ".txt", ".jinja", ".md", ".model"}:
                shutil.copyfile(file, staging / file.name)
        # Publish precisely the checkpoint adapter and provenance, without optimizer or RNG state.
        for name in ("mask_report.json", "actual_batch_report.json", "train_metrics.json", "trainer_log_history.json", "run_config.json", "env.json"):
            if (training / name).is_file():
                shutil.copyfile(training / name, staging / name)
        config = read(staging / "adapter_config.json")
        require(config.get("trainable_token_indices") == [151645], "Final adapter lacks EOS row contract")
        # No dependency on the cloud cache path after delivery.
        config.update(base_model_name_or_path="Qwen/Qwen2.5-1.5B", revision=REVISION)
        write_json(staging / "adapter_config.json", config)
        write_json(staging / "export.json", {"global_step": STEPS, "max_steps": STEPS, "base_revision": REVISION,
                   "base_weights_sha256": file_sha256(base / "model.safetensors"),
                   "checkpoint_adapter_sha256": file_sha256(checkpoint / "adapter_model.safetensors")})
        staging.rename(destination)
    require(file_sha256(destination / "adapter_model.safetensors") == file_sha256(checkpoint / "adapter_model.safetensors"),
            "Saved adapter differs from final checkpoint")
    weight_files(destination, safe_only=True)


def seal(output, tag, sources):
    snapshots = output / "snapshots"
    snapshots.mkdir(exist_ok=True)
    path = snapshots / tag
    if path.is_dir():
        return path
    temporary = snapshots / (tag + "-staging-" + uuid.uuid4().hex[:6])
    temporary.mkdir()
    for label, source in sources.items():
        destination = temporary / label
        if source.is_dir():
            shutil.copytree(source, destination)
        elif source.is_file():
            shutil.copyfile(source, destination)
    temporary.rename(path)
    return path


def run_worker(args, output):
    remote = namespace(args.oss_prefix, args.run_id)
    plan = require_source()
    executable = oss_tool(ROOT / ".tools", args.oss)
    with workflow_lock(ROOT / "outputs/.cloud-pipeline.lock"), termination_signals():
        ensure_no_manual_training(ROOT)
        delivery = Delivery(output, args.run_id, remote, executable)
        attempt = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:5]
        logs = output / "logs" / attempt
        environment = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                           TOKENIZERS_PARALLELISM="false", PIP_NO_INPUT="1", PIP_CACHE_DIR=str(ROOT / ".cache/pip"),
                           PIP_RESUME_RETRIES="20", POSTTRAIN_ENV_SFT_ONLY="1")
        environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        environment["CUDA_VISIBLE_DEVICES"] = environment.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        sources = configure_sources(environment, args.pypi_index, args.torch_index, args.hf_endpoint)
        hub = ROOT / ".cache/huggingface/hub"
        for key, folder in {"HF_HUB_CACHE": hub, "HF_HOME": hub.parent, "TMPDIR": ROOT / ".cache/tmp",
                            "XDG_CACHE_HOME": ROOT / ".cache", "HF_DATASETS_CACHE": ROOT / ".cache/datasets"}.items():
            folder.mkdir(parents=True, exist_ok=True)
            environment[key] = str(folder)
        environment.pop("TRANSFORMERS_CACHE", None)
        environment.pop("HUGGINGFACE_HUB_CACHE", None)
        runner = BudgetRunner(ROOT, logs, environment, 10800, session_minutes=0)
        base = hub / REPO / "snapshots" / REVISION
        exports, analysis = output / "exports", output / "analysis"
        adapter, merged = exports / "adapter", exports / "merged"
        exports.mkdir(exist_ok=True)
        analysis.mkdir(exist_ok=True)
        stage, error = "oss-preflight", None
        try:
            update(output, phase=stage, error=None, attempt=attempt)
            for retry in range(3):
                try:
                    delivery.preflight()
                    break
                except (RuntimeError, OSError, ValueError, subprocess.SubprocessError):
                    if retry == 2:
                        raise
                    time.sleep((retry + 1) * 5)
            delivery.resume()
            if "results" not in delivery.jobs:
                stage = "preflight"
                update(output, phase=stage)
                write_json(output / "data-audit.json", audit(plan))
                free = shutil.disk_usage(output).free
                needed = 25 if not adapter.exists() else 14 if not merged.exists() else 8
                require(free >= needed * 2**30, f"Need {needed} GiB free for model, checkpoints and OSS readback; free {free / 2**30:.1f} GiB")
                stage = "environment"
                update(output, phase=stage)
                python = setup_python(SimpleNamespace(env_dir=".venv-sft-study", python=args.python, setup="auto",
                                      adaptive_packages=True, pin_small_training_stack=True),
                                      runner, environment, sources)
                stage = "base-download"
                update(output, phase=stage)
                for retry in range(3):
                    try:
                        runner.step("verified-base", [sys.executable, "scripts/model_download.py", "--cache", str(hub),
                                    "--workers", "4", "--max-minutes", "45", "--endpoint", args.hf_endpoint])
                        break
                    except (RuntimeError, TimeoutError):
                        if retry == 2:
                            raise
                        print("[基座下载续传] 保留已校验分块，重新探测可用镜像", flush=True)
                        time.sleep(5 * (retry + 1))
                environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
                if "adapter" not in delivery.jobs:
                    stage = "training"
                    update(output, phase=stage)
                    with gpu_samples(logs / "gpu-samples.csv"):
                        checkpoint, training = train_sft(runner, python, plan, base, output)
                    install_adapter(checkpoint, training, adapter, base)
                    runner.step("verify-adapter", [str(python), "scripts/sft_export.py", "adapter", str(base), str(adapter), str(merged)])
                    delivery.submit("adapter", adapter)
                if "merged" not in delivery.jobs:
                    stage = "merge"
                    update(output, phase=stage)
                    runner.step("merge-and-verify", [str(python), "scripts/sft_export.py", "merged", str(base), str(adapter), str(merged)])
                    delivery.submit("merged", merged)
                study = [str(python), "-u", "scripts/sft_lora_study.py"]
                study_args = ["--base", str(base), "--adapter", str(adapter), "--merged", str(merged),
                              "--data", str(ROOT / plan["data_dir"] / "eval_validation.jsonl"), "--output", str(analysis),
                              "--history", str(HISTORY)]
                stages = [
                    ("inventory", "inventory", ["lora-inventory.json", "layer-energy.json", "projection-energy.json"]),
                    ("evaluate", "evaluation", ["evaluation.json", "example-errors.json", "merged-cases",
                                                 "dialogue-summary.json", "dialogue"]),
                    ("intervene", None, []),
                ]
                failures = []
                for action, tag, files in stages:
                    stage = action
                    update(output, phase=stage)
                    if tag and tag in delivery.jobs:
                        continue
                    try:
                        runner.step(action, study + [action] + study_args)
                        if tag:
                            snapshot = seal(output, tag, {name: analysis / name for name in files})
                            delivery.submit(tag, snapshot, compact=True)
                    except Exception as exc:
                        failures.append(f"{action}: {exc}")
                        print(f"[研究阶段待恢复] {failures[-1]}", flush=True)
                require(not failures and (analysis / "study-complete.json").is_file(), "\n".join(failures) or "Missing study completion")
                runner.summary["status"] = "completed"
                runner.save()
                final = seal(output, "results", {"analysis": analysis, "logs": output / "logs",
                    "data-audit.json": output / "data-audit.json", "training-choice.json": output / "training-choice.json",
                    "gpu.json": output / "gpu.json", "configs": output / "configs",
                    "source-manifest.json": ROOT / "SOURCE_BUNDLE_MANIFEST.json", "historical-cases.json": HISTORY})
                delivery.submit("results", final, compact=True)
        except (Exception, KeyboardInterrupt) as exc:
            error = str(exc) or type(exc).__name__
            runner.summary.update(status="paused_or_failed", failed_stage=stage, error=error)
            runner.save_best_effort()
            traceback.print_exc()
            try:
                active = output / "training-choice.json"
                if "adapter" not in delivery.jobs and active.is_file():
                    training = output / "training" / f"batch-{read(active)['batch']}"
                    checkpoint, step = latest_checkpoint(training)
                    if checkpoint:
                        tag = f"checkpoint-{step}-{attempt}"
                        snapshot = seal(output, tag, {checkpoint.name: checkpoint,
                            "training-choice.json": active,
                            "training-config.json": output / "configs" / f"sft-batch-{read(active)['batch']}.json"})
                        delivery.submit(tag, snapshot)
                partial = seal(output, "partial-" + attempt, {"analysis": analysis, "logs": logs})
                delivery.submit("partial-" + attempt, partial, compact=True)
            except Exception:
                traceback.print_exc()
        try:
            update(output, phase="oss-delivery", computational_error=error)
            pending = delivery.finish()
        finally:
            delivery.executor.shutdown(wait=True)
        complete = not pending and not error and "results" in delivery.jobs
        update(output, phase="complete" if complete else "resume_needed", error=error,
               pending_uploads=pending, remote=remote, weights_oss_verified=not ({"adapter", "merged"} & pending.keys())
               and {"adapter", "merged"} <= delivery.jobs.keys())
        print(f"[{'全部完成' if complete else '可重新启动继续'}] {output / 'status.json'} {remote}", flush=True)
        return 0 if complete else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="sft-20261120-01")
    parser.add_argument("--oss-prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--oss")
    parser.add_argument("--python")
    parser.add_argument("--pypi-index", type=https_source, default=os.environ.get("CLOUD_PYPI_INDEX_URL", DEFAULT_PYPI_INDEX))
    parser.add_argument("--torch-index", type=https_source, default=os.environ.get("CLOUD_TORCH_INDEX_URL", DEFAULT_TORCH_INDEX))
    parser.add_argument("--hf-endpoint", type=https_source, default=os.environ.get("HF_ENDPOINT", DEFAULT_HF_ENDPOINT))
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    remote = namespace(args.oss_prefix, args.run_id)
    output = ROOT / "outputs/sft-study" / args.run_id
    if args.check_only:
        print(json.dumps(audit(require_source()), ensure_ascii=False, indent=2))
        return 0
    if args.status:
        print((output / "status.json").read_text(encoding="utf-8"))
        return 0
    require(os.name == "posix" and shutil.which("curl"), "Run the GPU workflow on Hengyuan Linux with curl")
    output.mkdir(parents=True, exist_ok=True)
    identity = output / "run.json"
    executable = args.oss
    if args.worker:
        for _ in range(200):
            status_path = output / "status.json"
            if status_path.is_file() and read(status_path).get("worker_pid") == os.getpid():
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("Launcher handshake failed before training started")
        try:
            return run_worker(args, output)
        except (Exception, KeyboardInterrupt) as exc:
            update(output, phase="resume_needed", error=str(exc) or type(exc).__name__)
            traceback.print_exc()
            return 3
    with workflow_lock(output / ".launcher.lock"):
        if identity.exists():
            require(read(identity)["remote"] == remote, "Run already uses a different OSS destination")
        else:
            write_json(identity, {"run_id": args.run_id, "remote": remote, "created_utc": now()})
        with workflow_lock(output / ".startup.lock"):
            status_path = output / "status.json"
            status = read(status_path) if status_path.exists() else {}
            pid = status.get("worker_pid")
            cmdline = Path(f"/proc/{pid}/cmdline") if isinstance(pid, int) else None
            if cmdline and cmdline.exists():
                try:
                    alive = b"run_sft_study.py" in cmdline.read_bytes() and b"--worker" in cmdline.read_bytes()
                except OSError:
                    alive = False
            else:
                alive = False
            if alive:
                print(f"[正在运行] tail -F {output / 'console.log'}")
                return 0
            if status.get("phase") == "complete":
                print(f"[已完成] {remote}")
                return 0
            executable = oss_tool(ROOT / ".tools", executable)
            authenticate(executable)
            # Parent records the PID before the child enters the worker - see startup lock below.
            log = output / "console.log"
            offset = log.stat().st_size if log.exists() else 0
            with log.open("ab") as handle:
                process = subprocess.Popen([sys.executable, "-u", str(Path(__file__)), *sys.argv[1:], "--worker",
                    "--oss", executable], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                    start_new_session=True)
            update(output, phase="starting", worker_pid=process.pid, remote=remote)
    print(f"[实时日志] {log}\n[OSS] {remote}", flush=True)
    if args.detach:
        return 0
    try:
        with log.open("r", encoding="utf-8", errors="replace") as handle:
            handle.seek(offset)
            while process.poll() is None:
                print(handle.read(), end="", flush=True)
                time.sleep(1.5)
            print(handle.read(), end="", flush=True)
        return process.returncode
    except KeyboardInterrupt:
        print(f"已离开日志。后台继续运行，查看命令 tail -F {log}", flush=True)
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"[启动失败] {exc}", flush=True)
        raise SystemExit(2)
