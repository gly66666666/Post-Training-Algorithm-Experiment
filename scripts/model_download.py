#!/usr/bin/env python3
"""Download the pinned Qwen Base with checked HTTP ranges and publish its HF cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager, ExitStack
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

REVISION = '8faed761d45a263340a0528343f099c05c9a4323'
SHA256 = 'a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796'
REPO = 'models--Qwen--Qwen2.5-1.5B'
URL = 'https://hf-mirror.com/Qwen/Qwen2.5-1.5B/resolve/' + REVISION + '/model.safetensors'
VERSION = '3.0-resumable-ranges'


def atomic_json(path, value):
    temporary=path.with_name(path.name+'.writing')
    with temporary.open('w',encoding='utf-8') as handle:
        json.dump(value,handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


class RequestPacer:
    """Space requests and share the server's cooldown across download workers."""
    def __init__(self, gap=2., deadline=None):
        self.gap, self.deadline, self.guard = gap, 0., threading.Lock()
        self.limit = deadline

    def defer(self, seconds):
        with self.guard:
            self.deadline = max(self.deadline, time.monotonic() + seconds)
            self.gap = max(self.gap, 10.)

    def before(self, stop=None):
        while True:
            if self.limit and time.monotonic() >= self.limit:
                raise TimeoutError('Model download time budget reached; run again to resume saved bytes.')
            if stop and stop.is_set():
                raise RuntimeError('Download interrupted; completed chunks are preserved.')
            with self.guard:
                delay = self.deadline - time.monotonic()
                if delay <= 0:
                    self.deadline = time.monotonic() + self.gap
                    return
            if stop:
                stop.wait(min(delay, 5))
            else:
                time.sleep(min(delay, 5))


def retry_delay(headers, attempt):
    values = re.findall(r'^retry-after:\s*([^\r\n]+)', headers, re.I | re.M)
    delay = min(60 * 2**attempt, 300)
    if values:
        value = values[-1].strip()
        try:
            requested = float(value) if re.fullmatch(r'\d+(?:\.\d+)?', value) else parsedate_to_datetime(value).timestamp() - time.time()
            delay = max(delay, requested)
        except (TypeError, ValueError, OverflowError):
            pass
    return delay


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 2**20), b''):
            h.update(block)
    return h.hexdigest()


class RateLimited(RuntimeError):
    def __init__(self, seconds):
        self.seconds = seconds
        super().__init__('HTTP 429; source cooldown required')


def checked_range(url, start, end, path, total=None, stop=None, pacer=None, *,
                  attempts=12, max_time=90, low_speed=16384, low_seconds=30,
                  yield_partial=False, allowed_urls=None):
    """Reject ignored/wrong ranges, short reads and HTTP error documents."""
    path = Path(path)
    headers = path.with_name(path.name + '.headers')
    received = path.with_name(path.name + '.recv')
    metadata = path.with_name(path.name + '.recv.json')
    count = end - start + 1
    last_error = ''
    pacer = pacer or RequestPacer()
    discovered = total

    def salvage():
        nonlocal discovered
        offset = path.stat().st_size if path.exists() else 0
        expected_start = start + offset
        if not (metadata.exists() and received.exists() and headers.exists()):
            return 0
        try:identity = json.loads(metadata.read_text(encoding='utf-8'))
        except (ValueError,OSError):return 0
        if (identity.get('url') not in (allowed_urls or [url]) or
                {k:v for k,v in identity.items() if k!='url'} !=
                {'start': expected_start, 'end': end, 'total': total}):
            return 0
        text = headers.read_text(encoding='latin-1')
        ranges = re.findall(r'^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$', text, re.I | re.M)
        codes = re.findall(r'^HTTP/\S+\s+(\d+)', text, re.M)
        actual = tuple(map(int, ranges[-1])) if ranges else None
        size = received.stat().st_size
        if (not codes or codes[-1] != '206' or not actual or actual[:2] != (expected_start, end)
                or (total is not None and actual[2] != total) or size > count - offset or not size):
            return 0
        with received.open('rb') as source, path.open('ab') as target:
            shutil.copyfileobj(source, target, 2**20)
            target.flush()
            os.fsync(target.fileno())
        discovered = actual[2]
        received.write_bytes(b'')
        return size

    salvage()  # Recover an interrupted curl's valid HTTP prefix before issuing a request.
    failures = 0
    while failures < attempts:
        if stop and stop.is_set():
            raise RuntimeError('Download interrupted; completed chunks are preserved.')
        pacer.before(stop)
        offset = path.stat().st_size if path.exists() else 0
        if offset == count:
            return discovered
        if offset > count:
            raise RuntimeError('Partial range exceeds expected size; it was preserved.')
        received.write_bytes(b'')
        headers.write_bytes(b'')
        atomic_json(metadata,{'url': url, 'start': start + offset, 'end': end, 'total': total})
        try:
            result = subprocess.run([
            'curl', '-L', '-f', '-sS', '--connect-timeout', '5', '--max-time', str(max_time),
            '--speed-time', str(low_seconds), '--speed-limit', str(low_speed),
            '--max-filesize', str(count - offset), '--header', 'Accept-Encoding: identity',
            '--range', f'{start + offset}-{end}', '--dump-header', str(headers), '--output', str(received), url,
            ], capture_output=True, text=True, errors='replace', timeout=max_time+15)
        except subprocess.TimeoutExpired:
            result = subprocess.CompletedProcess([], 28, '', 'curl process timed out; retrying saved bytes')
        text = headers.read_text(encoding='latin-1') if headers.exists() else ''
        codes = re.findall(r'^HTTP/\S+\s+(\d+)', text, re.M)
        status = codes[-1] if codes else ''
        if status == '429' or (result.returncode and re.search(r'\b429\b', result.stderr)):
            if attempts == 1:
                raise RateLimited(retry_delay(text, 0))
            last_error = 'HTTP 429: download source is rate-limiting; completed chunks are preserved.'
            if failures < 11:
                delay = retry_delay(text, failures)
                print(f'[rate-limit] HTTP 429; waiting at least {delay:.0f}s before retry {failures + 2}/12. '
                      'Completed chunks are preserved.', flush=True)
                pacer.defer(delay)
                failures += 1
                continue
            break
        progress = salvage()
        if progress:
            failures = 0
            if path.stat().st_size == count:
                return discovered
            if yield_partial:
                raise RuntimeError('Partial progress saved; select the fastest available source again')
            print(f'[resume] Saved {path.stat().st_size}/{count} bytes of this range; reconnecting.', flush=True)
            continue
        last_error = result.stderr.strip()[-500:] if result.returncode else 'Unexpected HTTP range; response was not accepted.'
        failures += 1
        if failures < attempts:
            if stop:
                stop.wait(min(2 ** failures, 15))
            else:
                time.sleep(min(2 ** failures, 15))
    raise RuntimeError(last_error)


def download(url, total, expected_sha, folder, building, workers=2, chunk_size=32 * 2**20, pacer=None):
    folder, building = Path(folder), Path(building)
    folder.mkdir(parents=True, exist_ok=True)
    identity = {'url': url, 'total_bytes': total, 'sha256': expected_sha, 'chunk_bytes': chunk_size}
    contract = folder / 'download.json'
    if contract.exists():
        if json.loads(contract.read_text(encoding='utf-8')) != identity:
            raise RuntimeError('Existing chunk identity differs; preserve this directory and inspect it.')
    else:
        atomic_json(contract,identity)
    count = (total + chunk_size - 1) // chunk_size
    stop = threading.Event()
    pacer = pacer or RequestPacer()

    def part(index):
        start, end = index * chunk_size, min(total, (index + 1) * chunk_size) - 1
        path = folder / f'{index:06d}.part'
        checksum = path.with_suffix('.sha256')
        if path.exists() and checksum.exists() and path.stat().st_size == end - start + 1:
            if sha256(path) == checksum.read_text(encoding='ascii').strip():
                return end - start + 1, 0
        temporary = path.with_suffix('.tmp')
        checked_range(url, start, end, temporary, total, stop, pacer)
        checksum.write_text(sha256(temporary) + '\n', encoding='ascii')
        temporary.replace(path)
        return end - start + 1, end - start + 1

    started, done, transferred = time.monotonic(), 0, 0
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = {pool.submit(part, i) for i in range(count)}
    try:
        while pending:
            finished, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            for future in finished:
                completed, received = future.result()
                done += completed
                transferred += received
            elapsed = max(.01, time.monotonic() - started)
            print(f'[download] {done / 2**20:.1f}/{total / 2**20:.1f} MiB '
                  f'({100 * done / total:.1f}%), new-download average {transferred / elapsed / 2**20:.2f} MiB/s', flush=True)
    finally:
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
    print('[verify] Combining chunks and checking the official SHA256...', flush=True)
    h = hashlib.sha256()
    with building.open('wb') as output:
        for index in range(count):
            with (folder / f'{index:06d}.part').open('rb') as source:
                for block in iter(lambda: source.read(2**20), b''):
                    output.write(block)
                    h.update(block)
        output.flush()
        os.fsync(output.fileno())
    if building.stat().st_size != total or h.hexdigest() != expected_sha:
        raise RuntimeError('Full SHA256 mismatch; no completed model was published. Preserve chunks for inspection.')
    return count


@contextmanager
def lock(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('The training/download process is still running. Stop it with Ctrl+C and wait for the shell prompt.') from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def ensure_model(cache, *, workers=2, max_minutes=90., endpoint='https://hf-mirror.com'):
    cache = Path(cache).resolve()
    url = endpoint.rstrip('/') + '/Qwen/Qwen2.5-1.5B/resolve/' + REVISION + '/model.safetensors'
    repo = cache / REPO
    blobs = repo / 'blobs'
    blobs.mkdir(parents=True, exist_ok=True)
    blob = blobs / SHA256
    pointer = repo / 'snapshots' / REVISION / 'model.safetensors'
    folder = cache / 'range-downloads-v3' / SHA256
    with lock(cache / '.locks' / REPO / (SHA256 + '.lock')):
        if blob.exists():
            if sha256(blob) != SHA256:
                raise RuntimeError('Existing completed blob has a different SHA256; it was preserved.')
            print('[reuse] Existing complete model passed SHA256.', flush=True)
        else:
            folder.mkdir(parents=True, exist_ok=True)
            pacer = RequestPacer(deadline=time.monotonic() + max_minutes * 60 if max_minutes else None)
            identity_file = folder / 'download.json'
            if identity_file.exists():
                identity = json.loads(identity_file.read_text(encoding='utf-8'))
                if identity['url'] != url or identity['sha256'] != SHA256:
                    raise RuntimeError('Saved range contract differs; preserve it and inspect the endpoint.')
                total = identity['total_bytes']
            else:
                import uuid
                probe = folder / ('probe-' + uuid.uuid4().hex + '.part')
                print('[probe] Checking mirror range support...', flush=True)
                total = checked_range(url, 0, 2**20 - 1, probe, pacer=pacer)
            if not 2 * 2**30 < total < 4 * 2**30:
                raise RuntimeError('Unexpected model weight size.')
            if shutil.disk_usage(cache).free < total * 2 + 2 * 2**30:
                raise RuntimeError('Allow two temporary model copies plus 2 GiB reserve.')
            building = blobs / (SHA256 + '.range-building')
            count = download(url, total, SHA256, folder, building, workers, pacer=pacer)
            building.replace(blob)
            for index in range(count):
                for suffix in ('.part', '.sha256', '.tmp', '.tmp.headers', '.tmp.recv', '.tmp.recv.json'):
                    own_file = folder / (f'{index:06d}' + suffix)
                    if own_file.is_file():
                        own_file.unlink()
        pointer.parent.mkdir(parents=True, exist_ok=True)
        if pointer.is_symlink():
            if pointer.resolve() != blob.resolve():
                raise RuntimeError('Existing snapshot pointer differs and was preserved.')
        elif pointer.exists():
            if sha256(pointer) != SHA256:
                raise RuntimeError('Existing snapshot file differs and was preserved.')
        else:
            pointer.symlink_to(os.path.relpath(blob, pointer.parent))
    print('[ready] Fixed Base model verified and cached.', flush=True)
    return blob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2, choices=range(1, 5))
    parser.add_argument('--max-minutes', type=float, default=90.)
    parser.add_argument('--endpoint', default='https://hf-mirror.com')
    args = parser.parse_args()
    if os.name != 'posix' or not shutil.which('curl'):
        parser.error('Run on the Linux cloud server with curl installed.')
    if args.max_minutes < 0 or not args.endpoint.startswith('https://'):
        parser.error('Use a nonnegative time budget and an HTTPS endpoint.')
    from model_sources import ensure_snapshot
    ensure_snapshot(args.cache, workers=args.workers, max_minutes=args.max_minutes, endpoint=args.endpoint)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('\n[paused] Saved chunks and partial HTTP bytes are preserved.', flush=True)
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print('[failed] ' + str(exc), flush=True)
        raise SystemExit(2)
