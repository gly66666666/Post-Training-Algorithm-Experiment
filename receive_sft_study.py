#!/usr/bin/env python3
"""Receive verified SFT artifacts from Hengyuan personal data, directly on this computer."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from sft_study_delivery import (DEFAULT_PREFIX, PRIMARY, authenticate, extract_verified, namespace, oss_tool,
                                read_receipt, require, sha256, verify_archive)


def copy(executable, remote, path, cache, *, probe=False):
    timeout = 45 if probe else 2400
    try:
        result = subprocess.run([executable, "cp", remote, str(path), "-f", "-p=4", "-tempFileDir=" + str(cache)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL if probe else None,
            stderr=subprocess.DEVNULL if probe else None, timeout=timeout)
    except subprocess.TimeoutExpired:
        if probe:
            return False
        raise
    return result.returncode == 0


def get_one(executable, remote, destination, cache, run_id, tag, extract):
    descriptor = destination / "receipts" / (tag + ".json")
    if descriptor.is_file():
        saved = json.loads(descriptor.read_text(encoding="utf-8"))
        if extract and saved.get("local_files"):
            folder = destination / tag
            valid = True
            for row in saved["local_files"]:
                target = folder / row["path"]
                require(target.resolve().is_relative_to(folder.resolve()), "Unexpected local receipt path")
                if not target.is_file() or target.stat().st_size != row["bytes"] or sha256(target) != row["sha256"]:
                    valid = False
                    break
            if valid:
                return True
        elif not extract:
            archive = destination / saved["name"]
            if archive.is_file() and sha256(archive) == saved["sha256"]:
                return True
    candidate = cache / (tag + ".receipt.zip")
    if not copy(executable, remote + candidate.name, candidate, cache, probe=True):
        return False
    item = read_receipt(candidate, run_id, tag)
    archive = (cache if extract else destination) / item["name"]
    download = cache / (item["name"] + ".partial.zip")
    if not archive.exists():
        remaining = max(0, item["bytes"] - (download.stat().st_size if download.exists() else 0))
        require(shutil.disk_usage(cache).free >= remaining + 256 * 2**20, "Insufficient disk for archive download")
        print(f"[下载] {tag} · {item['bytes'] / 2**20:.1f} MiB", flush=True)
        require(copy(executable, remote + item["name"], download, cache), "OSS download failed; partial files retained")
        try:
            verify_archive(download, item)
        except (ValueError, zipfile.BadZipFile):
            download.rename(download.with_name(download.name + f".invalid-{time.time_ns()}"))
            raise
        download.replace(archive)
    else:
        verify_archive(archive, item)
    if extract:
        item["local_files"] = extract_verified(archive, destination / tag)
    descriptor.parent.mkdir(exist_ok=True)
    temporary = descriptor.with_suffix(".tmp")
    temporary.write_text(json.dumps(item, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(descriptor)
    if extract:
        archive.unlink()
    print(f"[本机校验通过] {tag} · {destination}", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="sft-20261120-01")
    parser.add_argument("--oss-prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--destination", type=Path, default=Path("D:/download/sft-study") if os.name == "nt" else Path.cwd() / "sft-downloads")
    parser.add_argument("--oss", help="Existing Hengyuan OSS executable")
    parser.add_argument("--once", action="store_true", help="Download currently published files and return")
    parser.add_argument("--keep-zips", action="store_true", help="Keep verified packages in ZIP format")
    args = parser.parse_args()
    remote = namespace(args.oss_prefix, args.run_id)
    destination = args.destination.resolve() / args.run_id
    cache = destination / ".download-cache"
    cache.mkdir(parents=True, exist_ok=True)
    executable = oss_tool(Path(__file__).resolve().parent / ".tools", args.oss)
    authenticate(executable)
    print(f"[等待云端产物] {remote}\n[本机目录] {destination}", flush=True)
    tags = set(PRIMARY)
    # The same cache and receipt directory cannot be written concurrently.
    from run_cloud_pipeline import workflow_lock
    with workflow_lock(destination / ".download.lock"):
        while tags:
            for tag in PRIMARY:
                if tag not in tags:
                    continue
                try:
                    if get_one(executable, remote, destination, cache, args.run_id, tag, not args.keep_zips):
                        tags.remove(tag)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
                    print(f"[待重试] {tag}: {exc}", flush=True)
            if not tags:
                print(f"[已全部下载并校验] {destination}", flush=True)
                return 0
            print("[尚待接收] " + ", ".join(tag for tag in PRIMARY if tag in tags), flush=True)
            if args.once:
                return 3
            time.sleep(25)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n本机接收已暂停。再次启动即可接续。", flush=True)
        raise SystemExit(130)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"[下载入口失败] {exc}", flush=True)
        raise SystemExit(2)
