#!/usr/bin/env python
"""Restore only the two original merged models into an independent directory."""
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import shutil
import stat
import zipfile
import zlib

from data_contracts import require
from training_runtime import write_json

PREFIXES=('outputs/sft-mini-zh/merged/','outputs/dpo-mini-zh/merged/')


def inventory(archive):
    entries=archive.infolist();names=[p.filename for p in entries]
    require(len(names)==len(set(names)),'Duplicate ZIP names')
    for entry in entries:
        p=PurePosixPath(entry.filename)
        require(not p.is_absolute() and '..' not in p.parts and '\\' not in entry.filename and ':' not in entry.filename
            and not stat.S_ISLNK(entry.external_attr>>16),'Unsafe archive path/type')
    manifest=json.loads(archive.read('BACKUP_MANIFEST.json'))
    require({r['path']:r['bytes'] for r in manifest['files']}=={r.filename:r.file_size for r in entries if r.filename!='BACKUP_MANIFEST.json'},'Backup manifest differs')
    chosen=[e for e in entries if not e.is_dir() and e.filename.startswith(PREFIXES)]
    require(all(any(e.filename==prefix+'config.json' for e in chosen) and any(e.filename.startswith(prefix) and e.filename.endswith('.safetensors') for e in chosen) for prefix in PREFIXES),'Both original merged models are required')
    require(all(Path(e.filename).suffix in ('.json','.txt','.jinja','.safetensors') for e in chosen),'Unexpected file in merged model')
    return chosen


def crc_file(path):
    checksum=0
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*2**20),b''):checksum=zlib.crc32(block,checksum)
    return checksum & 0xffffffff


def restore(source,destination,check_only=False,expected_inventory=None):
    source,destination=Path(source),Path(destination)
    before=source.stat()
    with zipfile.ZipFile(source) as archive:
        entries=inventory(archive);total=sum(e.file_size for e in entries)
        if expected_inventory is not None:
            expected={r['path']:(r['bytes'],r['crc32']) for r in json.loads(Path(expected_inventory).read_text(encoding='utf-8')) if r['path'].startswith(PREFIXES)}
            require(expected=={e.filename:(e.file_size,f'{e.CRC:08x}') for e in entries},'Selected model identities differ from the original published GPU backup')
        if check_only:return {'members':len(entries),'selected_bytes':total,'scope':'Central directory/manifest only; selected-member CRC is checked during restore'}
        destination.mkdir(parents=True,exist_ok=True)
        needed=sum(e.file_size for e in entries if not (destination/e.filename).exists())
        require(shutil.disk_usage(destination).free>needed+2**30,'Not enough disk space for exact merged restoration')
        records=[];done=0
        for entry in entries:
            target=destination/entry.filename
            require(target.resolve().is_relative_to(destination.resolve()),'Restore escapes destination')
            require(not target.is_symlink(),'Refusing a symlink destination')
            if target.exists():
                require(target.is_file() and target.stat().st_size==entry.file_size and crc_file(target)==entry.CRC,f'Existing file differs; preserve and choose another --restore-dir: {target}')
                done+=entry.file_size;continue
            target.parent.mkdir(parents=True,exist_ok=True)
            partial=target.with_name(target.name+'.restore-partial')
            require(not partial.is_symlink(),'Refusing a symlink temporary file')
            prefix_bytes=partial.stat().st_size if partial.exists() else 0
            require(prefix_bytes<=entry.file_size,'Restore temporary file is larger than its archive member')
            sha=hashlib.sha256()
            with archive.open(entry) as incoming,partial.open('r+b' if partial.exists() else 'xb') as outgoing:
                while block:=incoming.read(8*2**20):
                    shared=min(prefix_bytes,len(block))
                    if shared:
                        require(outgoing.read(shared)==block[:shared],'Interrupted restore prefix differs; original file retained')
                        prefix_bytes-=shared
                    outgoing.write(block[shared:]);sha.update(block);done+=len(block)
                    if done//(256*2**20)!=(done-len(block))//(256*2**20):print(f'[restore] {done/2**30:.2f}/{total/2**30:.2f} GiB',flush=True)
            partial.rename(target)
            records.append({'path':entry.filename,'bytes':entry.file_size,'sha256':sha.hexdigest()})
        after=source.stat();require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Archive changed while restoring')
    record={'archive':source.name,'archive_bytes':before.st_size,'archive_mtime_ns':before.st_mtime_ns,
        'restored_or_revalidated_members':len(entries),'bytes':total,'selected_crc_passed':True,
        'scope':'Exact archived merged model files, not adapter re-merges; no pickle deserialization','newly_restored':records}
    write_json(destination/'RESTORE_RECEIPT.json',record);return record


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('archive',type=Path);ap.add_argument('--destination',type=Path,required=True)
    ap.add_argument('--check-only',action='store_true');a=ap.parse_args()
    from data_contracts import ROOT
    expected=ROOT/'experiments/2026-10-16-gpu-pilot/evidence/archive_inventory.json'
    print(json.dumps(restore(a.archive,a.destination,a.check_only,expected),ensure_ascii=False,indent=2))
