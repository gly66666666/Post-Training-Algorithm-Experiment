"""Adaptive verified mirror downloads; every route resolves to one frozen HF snapshot."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from urllib.parse import urlsplit

from model_download import REVISION, SHA256, REPO, RateLimited, atomic_json, checked_range, lock, sha256

MANIFEST = Path(__file__).resolve().parents[1] / 'configs/qwen_base_files.json'


def sources_for(name, endpoint='https://hf-mirror.com'):
    hosts = list(dict.fromkeys([endpoint.rstrip('/'), 'https://hf-mirror.com', 'https://huggingface.co']))
    for host in hosts:
        parts = urlsplit(host)
        if parts.scheme != 'https' or not parts.hostname or parts.username or parts.query or parts.fragment:
            raise ValueError('Download endpoint must be HTTPS without credentials or query')
    return [host + '/Qwen/Qwen2.5-1.5B/resolve/' + REVISION + '/' + name for host in hosts] + [
        'https://modelscope.cn/models/Qwen/Qwen2.5-1.5B/resolve/master/' + name]


class NoPacer:
    def before(self, stop=None):
        if stop and stop.is_set():
            raise RuntimeError('Download stopped; saved bytes preserved')


class SourcePool:
    """Measure per-source rates, limit concurrency and honor source-specific cooldowns."""
    def __init__(self, urls, deadline, workers=4):
        self.guard = threading.Lock()
        self.deadline, self.workers = deadline, workers
        self.rows = {url: {'speed': 256*1024., 'active': 0, 'cap': 1, 'ready': 0., 'failures': 0}
                     for url in urls}
        self.events = []

    def acquire(self, stop):
        while not stop.is_set():
            now = time.monotonic()
            if self.deadline and now >= self.deadline:
                raise TimeoutError('Download budget reached; restart to resume all checked chunks')
            with self.guard:
                ready = [(url, row) for url,row in self.rows.items()
                         if row['ready'] <= now and row['active'] < row['cap']]
                if ready:
                    url,row = max(ready, key=lambda item:item[1]['speed'] / (1+item[1]['active']))
                    row['active'] += 1
                    return url
            stop.wait(.2)
        raise RuntimeError('Download stopped')

    def release(self, url, received, elapsed, error=None):
        with self.guard:
            row = self.rows[url]
            row['active'] -= 1
            speed = received / max(elapsed, .01)
            if isinstance(error, RateLimited):
                row.update(cap=1, ready=time.monotonic()+error.seconds, speed=max(1,row['speed']/4))
                action = '429_cooldown_reduce_concurrency'
            elif received:
                row.update(speed=max(1,speed), failures=0, ready=time.monotonic()+.25)
                if speed >= 512*1024:
                    row['cap'] = min(self.workers, row['cap']+1)
                elif speed < 256*1024:
                    row.update(cap=1, ready=time.monotonic()+10)
                action = 'progress' if error is None else 'saved_partial_switch_source'
            else:
                row['failures'] += 1
                row.update(cap=1, speed=max(1,row['speed']/4),
                           ready=time.monotonic()+min(60,2**min(row['failures'],6)))
                action = 'failed_switch_source'
            event = {'host':urlsplit(url).hostname,'action':action,'bytes':received,
                     'seconds':round(elapsed,3),'bytes_per_second':round(speed), 'cap':row['cap']}
            self.events.append(event)
            self.events = self.events[-500:]
        print('[source] '+json.dumps(event), flush=True)

    def probe(self, folder, total):
        def one(index, url):
            path = folder / ('source-probe-'+str(index))
            for suffix in ('','.recv','.recv.json','.headers'):
                path.with_name(path.name+suffix).unlink(missing_ok=True)
            started = time.monotonic()
            error = None
            try:
                with self.guard:
                    self.rows[url]['active'] += 1
                checked_range(url,0,min(total,2**20)-1,path,total,pacer=NoPacer(),attempts=1,
                              max_time=12,low_seconds=5,low_speed=65536,yield_partial=True)
            except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
                error = exc
            finally:
                size = path.stat().st_size if path.exists() else 0
                self.release(url,size,time.monotonic()-started,error)
        with ThreadPoolExecutor(max_workers=len(self.rows)) as pool:
            list(pool.map(lambda item:one(*item),enumerate(self.rows)))


def adaptive_download(urls, total, expected_sha, folder, building, *, workers=4,
                      deadline=None, chunk_size=32*2**20, probe=True):
    folder,building = Path(folder),Path(building)
    folder.mkdir(parents=True,exist_ok=True)
    contract = {'schema_version':4,'sha256':expected_sha,'total_bytes':total,'chunk_bytes':chunk_size}
    identity = folder/'download.json'
    if identity.exists() and json.loads(identity.read_text()) != contract:
        raise RuntimeError('Saved download identity differs; preserved for inspection')
    atomic_json(identity,contract)
    stop = threading.Event()
    sources = SourcePool(urls,deadline,workers)
    if probe:
        sources.probe(folder,total)
    count = (total+chunk_size-1)//chunk_size

    def part(index):
        start,end = index*chunk_size,min(total,(index+1)*chunk_size)-1
        path = folder/f'{index:06d}.part'
        checksum = path.with_suffix('.sha256')
        if path.exists() and checksum.exists() and path.stat().st_size==end-start+1:
            if sha256(path)==checksum.read_text().strip():
                return
        partial = path.with_suffix('.tmp')
        failures = 0
        while failures < 18:
            url = sources.acquire(stop)
            before = partial.stat().st_size if partial.exists() else 0
            started,error = time.monotonic(),None
            try:
                checked_range(url,start,end,partial,total,stop,NoPacer(),attempts=1,max_time=25,
                              low_seconds=10,low_speed=262144,yield_partial=True,allowed_urls=urls)
            except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
                error = exc
            finally:
                size = partial.stat().st_size if partial.exists() else 0
                received = max(0,size-before)
                sources.release(url,received,time.monotonic()-started,error)
            if size == end-start+1:
                checksum.write_text(sha256(partial)+'\n',encoding='ascii')
                partial.replace(path)
                return
            failures = 0 if received else failures+1
        raise RuntimeError('All download routes repeatedly failed; restart to resume saved bytes')

    started,done = time.monotonic(),0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(part,i) for i in range(count)]
        try:
            for future in as_completed(futures):
                future.result()
                done += 1
                print(f'[download] {done}/{count} chunks; {time.monotonic()-started:.0f}s',flush=True)
        finally:
            stop.set()
    atomic_json(folder/'source-report.json',{'events':sources.events,'sources':sources.rows})
    h = hashlib.sha256()
    with building.open('wb') as target:
        for index in range(count):
            with (folder/f'{index:06d}.part').open('rb') as source:
                for block in iter(lambda:source.read(2**20),b''):
                    target.write(block)
                    h.update(block)
        target.flush()
        os.fsync(target.fileno())
    if building.stat().st_size!=total or h.hexdigest()!=expected_sha:
        raise ValueError('Full SHA256 mismatch; model remains unpublished')
    return count


def verify_small(path, row):
    if not path.is_file() or path.stat().st_size != row['bytes']:
        return False
    data = path.read_bytes()
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==row['git_blob_sha1']


def ensure_snapshot(cache, *, workers=4, max_minutes=90., endpoint='https://hf-mirror.com'):
    cache = Path(cache).resolve()
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if manifest['revision'] != REVISION:
        raise ValueError('Pinned model manifest revision differs')
    repo = cache/REPO
    blobs,snapshot = repo/'blobs',repo/'snapshots'/REVISION
    blobs.mkdir(parents=True,exist_ok=True)
    snapshot.mkdir(parents=True,exist_ok=True)
    deadline = time.monotonic()+max_minutes*60 if max_minutes else None
    weight = next(r for r in manifest['files'] if r['name']=='model.safetensors')
    if weight['sha256'] != SHA256:
        raise ValueError('Pinned weight checksum differs')
    with lock(cache/'.locks'/REPO/(SHA256+'.lock')):
        blob = blobs/SHA256
        if blob.exists() and sha256(blob)!=SHA256:
            raise ValueError('Existing model blob differs; preserve and inspect it')
        if not blob.exists():
            if shutil.disk_usage(cache).free < weight['bytes']*2+2*2**30:
                raise RuntimeError('Need two temporary model copies plus 2 GiB reserve')
            folder = cache/'range-downloads-v4'/SHA256
            building = blobs/(SHA256+'.range-building')
            urls = sources_for(weight['name'],endpoint)
            try:
                count = adaptive_download(urls,weight['bytes'],SHA256,folder,building,workers=workers,deadline=deadline)
            except ValueError as exc:
                if 'Full SHA256 mismatch' not in str(exc):
                    raise
                # Keep all rejected bytes as evidence and retry using one independently resolved route.
                rejected = folder.with_name(folder.name+'-rejected-'+str(time.time_ns()))
                folder.rename(rejected)
                count = adaptive_download([urls[-1]],weight['bytes'],SHA256,folder,building,
                                          workers=1,deadline=deadline)
            building.replace(blob)
            # Remove only our verified redundant chunk files after the blob is durable.
            for index in range(count):
                for suffix in ('.part','.sha256','.tmp','.tmp.recv','.tmp.recv.json','.tmp.headers'):
                    (folder/(f'{index:06d}'+suffix)).unlink(missing_ok=True)
        for row in manifest['files']:
            name = row['name']
            blob = blobs/(SHA256 if name=='model.safetensors' else row['git_blob_sha1'])
            if name!='model.safetensors' and not verify_small(blob,row):
                temporary = blob.with_suffix('.downloading')
                errors = []
                for url in sources_for(name,endpoint):
                    try:
                        result = subprocess.run(['curl','-fLsS','--connect-timeout','5','--max-time','25',
                            '--speed-time','10','--speed-limit','32768','--max-filesize',str(row['bytes']),
                            '-o',str(temporary),url],capture_output=True,timeout=40)
                        if result.returncode or not verify_small(temporary,row):
                            raise RuntimeError('Small file content/HTTP check failed')
                        temporary.replace(blob)
                        break
                    except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
                        errors.append(type(exc).__name__)
                else:
                    raise RuntimeError('All routes failed for pinned '+name+': '+','.join(errors))
            pointer = snapshot/name
            if pointer.is_symlink():
                if pointer.resolve()!=blob.resolve():
                    raise ValueError('Existing snapshot pointer differs')
            elif pointer.exists():
                valid = sha256(pointer)==SHA256 if name=='model.safetensors' else verify_small(pointer,row)
                if not valid:
                    raise ValueError('Existing snapshot file differs')
            else:
                pointer.symlink_to(os.path.relpath(blob,pointer.parent))
        refs = repo/'refs'
        refs.mkdir(exist_ok=True)
        (refs/'main').write_text(REVISION,encoding='ascii')
    print('[ready] All seven pinned model/tokenizer files verified; training can run offline.',flush=True)
    return snapshot
