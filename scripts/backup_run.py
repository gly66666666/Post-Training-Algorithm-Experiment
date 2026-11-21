#!/usr/bin/env python
"""Progress-reporting ZIP_STORED backup: small results by default, explicit resume folders."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import uuid
import zipfile

from data_contracts import ROOT,file_sha256,require
from run_cloud_pipeline import workflow_lock

TEXT_SUFFIXES={'.json','.jsonl','.csv','.md','.html','.png','.svg','.txt','.yaml','.yml','.log'}


def pack(root,output,includes=None,result_root=None,*,compact=False,restart_partial=False):
    root,output=Path(root).resolve(),Path(output)
    require(not output.exists(),'Backup already exists; choose a new path')
    if includes:
        folders=[(root/p).resolve() for p in includes]
        require(all(p.is_relative_to(root) and p.is_dir() for p in folders),'Explicit resume folder missing or outside repository')
        files={p for folder in folders for p in folder.rglob('*') if p.is_file()}
        scope='Explicit full folders; includes model/optimizer state where selected'
    else:
        folder=Path(result_root).resolve() if result_root else root/'outputs/next-session'
        require(folder.is_relative_to(root),'Results root is outside repository')
        files={p for p in folder.rglob('*') if p.is_file() and (p.suffix.lower() in TEXT_SUFFIXES or '.jsonl.interrupted-' in p.name) and p.stat().st_size<=16*2**20}
        if compact:
            files={p for p in files if p.name not in ('tokenizer.json','tokenizer_config.json','vocab.json','merges.txt',
                'added_tokens.json','special_tokens_map.json','transfer-index.json','local-monitor.json','local-backup-receipt.json')
                and not any(part.startswith('checkpoint-') for part in p.relative_to(folder).parts)}
        scope='Small next-session results only; not sufficient to resume training'
    require(bool(files),'No files selected for backup')
    require(all(not p.is_symlink() and p.resolve().is_relative_to(root) and p.resolve()!=output.resolve() for p in files),'Unsafe backup source')
    output.parent.mkdir(parents=True,exist_ok=True);partial=output.with_name(output.name+'.partial')
    require(not partial.is_symlink(),'Partial archive must be a regular file')
    require(restart_partial or not partial.exists(),'Partial backup already exists; preserve and choose another filename')
    total=sum(p.stat().st_size for p in files);done=0;records=[]
    with zipfile.ZipFile(partial,'w' if restart_partial else 'x',
                         compression=zipfile.ZIP_DEFLATED if compact else zipfile.ZIP_STORED,allowZip64=True) as archive:
        for path in sorted(files):
            before=path.stat();sha=hashlib.sha256();name=path.relative_to(root).as_posix()
            with path.open('rb') as source,archive.open(name,'w',force_zip64=True) as target:
                while block:=source.read(8*2**20):
                    target.write(block);sha.update(block);done+=len(block)
                    if done//(256*2**20)!=(done-len(block))//(256*2**20):print(f'[backup] {done/2**20:.1f}/{total/2**20:.1f} MiB',flush=True)
            after=path.stat();require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),f'File changed during backup: {name}')
            records.append({'path':name,'bytes':before.st_size,'sha256':sha.hexdigest()})
            print(f'[backup] {done/2**20:.1f}/{total/2**20:.1f} MiB {name}',flush=True)
        archive.writestr('BACKUP_MANIFEST.json',json.dumps({'scope':scope,'files':records,'created_utc':datetime.now(timezone.utc).isoformat()},ensure_ascii=False,indent=2))
    with zipfile.ZipFile(partial) as archive:
        require(len(archive.infolist())==len(files)+1,'Backup central directory mismatch')
        if not includes:require(archive.testzip() is None,'Small backup CRC failed')
    partial.rename(output)
    output.with_suffix(output.suffix+'.sha256').write_text(file_sha256(output)+'  '+output.name+'\n',encoding='ascii')
    print('[backup-ready] '+str(output));return output


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path)
    ap.add_argument('--include',action='append',help='Full folder relative to repo; repeat for checkpoint + SFT starting model')
    ap.add_argument('--results-root',type=Path,default=ROOT/'outputs/next-session')
    a=ap.parse_args();output=a.output or ROOT.parent/('next-session-backup-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]+'.zip')
    with workflow_lock(ROOT/'outputs/.cloud-pipeline.lock'):pack(ROOT,output,a.include,a.results_root)
