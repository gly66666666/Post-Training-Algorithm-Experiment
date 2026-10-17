"""Read-only experimental ZIP verification; never execute archived code or pickle."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import zipfile


def require(ok, message):
    if not ok: raise ValueError(message)


def signature(path):
    s=Path(path).stat()
    return {'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'inode':s.st_ino}


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n');temp.replace(path)


@contextmanager
def readonly_without_writer(path):
    """On Windows deny write-sharing, so an active downloader cannot share this file."""
    if os.name!='nt':
        with open(path,'rb') as handle: yield handle
        return
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    create=kernel.CreateFileW
    create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    create.restype=wintypes.HANDLE
    handle=create(str(Path(path).resolve()),0x80000000,1,None,3,0x08000000,None)
    if handle==ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_last_error(),'File unavailable or still open for writing')
    try: fd=msvcrt.open_osfhandle(handle,os.O_RDONLY|os.O_BINARY)
    except BaseException:
        kernel.CloseHandle.argtypes=[wintypes.HANDLE];kernel.CloseHandle(handle);raise
    with os.fdopen(fd,'rb') as stream:yield stream


def inspect_entries(z):
    entries=z.infolist();names=[i.filename for i in entries]
    require(len(names)==len(set(names)), 'Duplicate ZIP names')
    for info in entries:
        p=PurePosixPath(info.filename)
        require(not p.is_absolute() and '..' not in p.parts and '\\' not in info.filename and ':' not in info.filename and
            not info.is_dir() and not stat.S_ISLNK(info.external_attr>>16), 'Unsafe ZIP path/type')
    require('BACKUP_MANIFEST.json' in names,'Backup manifest missing')
    require(z.getinfo('BACKUP_MANIFEST.json').file_size<16*2**20,'Manifest exceeds limit')
    manifest=json.loads(z.read('BACKUP_MANIFEST.json'));records=manifest['files']
    expected={r['path']:r for r in records}
    require(len(expected)==len(records),'Duplicate manifest paths')
    require(set(names)==set(expected)|{'BACKUP_MANIFEST.json'},'Manifest membership differs')
    require(all(z.getinfo(n).file_size==r['bytes'] for n,r in expected.items()),'Manifest sizes differ')
    return entries,expected,manifest


def confirm_kind(names,kind):
    root='outputs/reading-hans-session/'
    require(all(root+'training/'+name+'/trainer_state.json' in names for name in ('sft','dpo','dpo-lr1e5','dpo-steps768')),
        'Archive is not the expected four-stage reading session')
    if kind=='results':
        require(all(root+'validation/'+name+'.jsonl' in names for name in ('base','sft','dpo','dpo-lr1e5','dpo-steps768')),
            'Expected five validation prediction files missing')
    elif kind=='models':
        require('data/reading_zh_hans_v2/manifest.json' in names and
            all(root+'training/'+name+'/merged/model.safetensors' in names for name in ('sft','dpo','dpo-lr1e5','dpo-steps768')),
            'Expected full model backup files missing')


def verify_archive(path,kind,progress=print):
    path=Path(path);before=signature(path);total=0;done=0;next_notice=256*2**20
    with readonly_without_writer(path) as handle:
        with zipfile.ZipFile(handle) as z:
            entries,expected,manifest=inspect_entries(z);confirm_kind(set(expected),kind)
            total=sum(i.file_size for i in entries)
            for info in entries:
                sha=hashlib.sha256()
                with z.open(info) as member:
                    while block:=member.read(8*2**20):
                        sha.update(block);done+=len(block)
                        if done>=next_notice:
                            progress(f'[verify] {done/2**30:.2f}/{total/2**30:.2f} GiB');next_notice=done+256*2**20
                if info.filename!='BACKUP_MANIFEST.json':
                    require(sha.hexdigest()==expected[info.filename]['sha256'],'Manifest SHA differs: '+info.filename)
            inventory=[{'path':i.filename,'bytes':i.file_size,'sha256':expected.get(i.filename,{}).get('sha256')} for i in entries]
        handle.seek(0);sha=hashlib.sha256()
        while block:=handle.read(8*2**20):sha.update(block)
        require(signature(path)==before,'Archive changed during verification')
    return {'status':'verified','kind':kind,'archive_sha256':sha.hexdigest(),'signature':before,'zip_members':len(entries),
        'uncompressed_bytes':total,'full_crc_and_member_sha256':True,'manifest_created_utc':manifest.get('created_utc'),
        'deny_write_share_on_windows':os.name=='nt','verified_utc':datetime.now(timezone.utc).isoformat(),'inventory':inventory}


def import_small(path,destination,receipt):
    path,destination=Path(path),Path(destination)
    require(not destination.exists(),'Import destination already exists')
    skip={'tokenizer.json','vocab.json','merges.txt'};count=0
    with readonly_without_writer(path) as handle,zipfile.ZipFile(handle) as z:
        require(signature(path)==receipt['signature'],'Source differs from verified archive')
        for info in z.infolist():
            p=PurePosixPath(info.filename)
            if p.name in skip or p.suffix not in ('.json','.jsonl','.yaml','.yml','.csv','.log','.txt','.md') or info.file_size>4*2**20:continue
            target=destination.joinpath(*p.parts);target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as out:out.write(z.read(info))
            count+=1
        require(signature(path)==receipt['signature'],'Source changed while importing')
    return count
