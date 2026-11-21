"""Shared verified transport for the Hengyuan SFT workflow."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREFIX = "oss://posttrain/sft-study/"
RUN_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{5,63}")
PRIMARY = ("adapter", "merged", "evaluation", "inventory", "results")
CLI = {
    "nt": ("oss_windows_x86_64.exe", "495ad05a6b54982ea65981c1da01f1c84081c8c41b6b4f0b9e1c7ac3260e4ed0"),
    "posix": ("oss_linux_x86_64", "da9ecf96f706892c3583be5168fd9eadb67308500e26401ede4b171fe429434b"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def namespace(prefix, run_id):
    require(RUN_ID.fullmatch(run_id), "Run ID must be 6–64 letters, numbers, hyphens or underscores")
    require(re.fullmatch(r"oss://(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+/?", prefix), "Invalid personal OSS prefix")
    return f"{prefix.rstrip('/')}/{run_id}/"


def oss_tool(cache, supplied=None):
    name, expected = CLI[os.name]
    if supplied:
        path = Path(supplied).absolute()
        require(path.is_file(), f"OSS executable missing: {path}")
        return str(path)
    if os.name == "posix" and shutil.which("oss"):
        return shutil.which("oss")
    if os.name == "nt":
        existing = Path("D:/download") / name
        if existing.is_file() and sha256(existing) == expected:
            return str(existing)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    if not path.exists():
        part = path.with_suffix(".download")
        url = "https://gpucloud-static-public-prod.gpushare.com/installation/oss/" + name
        for attempt in range(1, 4):
            try:
                print(f"[OSS] Downloading official tool ({attempt}/3)", flush=True)
                with urllib.request.urlopen(url, timeout=25) as source, part.open("wb") as target:
                    shutil.copyfileobj(source, target)
                require(sha256(part) == expected, "Official OSS executable digest changed")
                part.replace(path)
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(attempt * 3)
    require(sha256(path) == expected, "OSS executable digest differs")
    if os.name == "posix":
        path.chmod(0o755)
    return str(path)


def authenticate(executable):
    print("[OSS] Checking existing login", flush=True)
    for attempt in range(3):
        try:
            result = subprocess.run([executable, "ls", "-s", "oss://"], stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        except subprocess.TimeoutExpired:
            if attempt == 2:
                raise RuntimeError("OSS login check timed out; retry when connectivity returns") from None
            time.sleep(3)
            continue
        if result.returncode == 0:
            return
        break
    print("[OSS] Enter your Hengyuan account in the native login program.", flush=True)
    subprocess.run([executable, "login"], check=True)


def receipt_for(path, run_id, tag):
    digest = sha256(path)
    return {"schema_version": 1, "run_id": run_id, "tag": tag,
            "name": f"{tag}-{digest[:16]}.zip", "bytes": path.stat().st_size,
            "sha256": digest, "oss_readback_sha256_verified": True}


def read_receipt(path, run_id, tag):
    with zipfile.ZipFile(path) as archive:
        require(archive.namelist() == ["receipt.json"]
                and archive.getinfo("receipt.json").file_size < 16384, "Unexpected OSS receipt ZIP")
        item = json.loads(archive.read("receipt.json"))
    require(item.get("schema_version") == 1 and item.get("run_id") == run_id and item.get("tag") == tag
            and item.get("oss_readback_sha256_verified") is True, "Wrong OSS receipt")
    digest = item.get("sha256", "")
    require(re.fullmatch(r"[0-9a-f]{64}", digest) and item.get("name") == f"{tag}-{digest[:16]}.zip"
            and type(item.get("bytes")) is int and item["bytes"] > 0, "Malformed receipt")
    return item


def verify_archive(path, receipt):
    require(path.is_file() and path.stat().st_size == receipt["bytes"] and sha256(path) == receipt["sha256"],
            f"SHA256 or byte count differs: {path.name}")
    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None, f"ZIP CRC differs: {path.name}")


def extract_verified(path, destination):
    from pathlib import PurePosixPath, PureWindowsPath

    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("BACKUP_MANIFEST.json"))
        rows = {row["path"]: row for row in manifest["files"]}
        require(len(rows) == len(manifest["files"]) and len(set(name.casefold() for name in rows)) == len(rows)
                and len(archive.namelist()) == len(rows) + 1
                and set(archive.namelist()) == set(rows) | {"BACKUP_MANIFEST.json"}, "ZIP manifest coverage differs")
        remaining = 0
        for name, row in rows.items():
            relative = PurePosixPath(name)
            info = archive.getinfo(name)
            require(relative.parts and not relative.is_absolute() and str(relative) == name and ".." not in relative.parts
                    and "\\" not in name and ":" not in name and not any(PureWindowsPath(part).is_reserved()
                    or part.endswith((".", " ")) for part in relative.parts)
                    and not stat.S_ISLNK(info.external_attr >> 16) and not info.is_dir()
                    and info.file_size == row["bytes"], f"Unsafe ZIP member: {name}")
            target = destination / relative
            require(target.resolve().is_relative_to(destination.resolve()) and not target.is_symlink(), "Unsafe output path")
            if target.exists():
                require(target.is_file() and sha256(target) == row["sha256"], f"Existing file differs: {target}")
            else:
                remaining += row["bytes"]
        require(shutil.disk_usage(destination.parent).free >= remaining, "Insufficient space for extraction")
        for name, row in rows.items():
            target = destination / PurePosixPath(name)
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".sft-download-part")
            require(not temporary.is_symlink(), "Unsafe partial extraction path")
            with archive.open(name) as source, temporary.open("wb") as out:
                digest = hashlib.sha256()
                while block := source.read(8 * 2**20):
                    out.write(block)
                    digest.update(block)
            require(digest.hexdigest() == row["sha256"], f"Member SHA256 differs: {name}")
            temporary.replace(target)
        return list(rows.values())
