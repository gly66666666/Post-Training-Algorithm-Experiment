#!/usr/bin/env python3
"""One scheduled, read-only observation of the current model download; no sleeping loop."""
import argparse
import hashlib
from datetime import datetime,timezone
import json
from pathlib import Path
import zipfile

from archive_evidence import confirm_kind,inspect_entries,signature,verify_archive,write_json

ROOT=Path(__file__).resolve().parents[1]
TEMP=Path('D:/download/d61bba56-35f5-40fd-a36a-304ebff78591.oss.temp')
FINAL=Path('D:/download/reading-models-20261017-102118-cf7c00.zip')
STATE=ROOT/'outputs/reading-hans-model-watch-state.json'
IDENTITY=ROOT/'results/2026-10-17-reading-hans-run/model-identity-contract.json'


def observe(state_path=STATE,candidates=(FINAL,TEMP),minimum_seconds=60,identity_path=IDENTITY):
    state_path=Path(state_path);now=datetime.now(timezone.utc)
    previous=json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {}
    available=[p for p in candidates if p.is_file()]
    if not available:
        result={'status':'missing','observed_utc':now.isoformat(),'previous':previous.get('observed_utc')}
        write_json(state_path,result);return result
    path=available[0];current=signature(path)
    identity_sha=hashlib.sha256(Path(identity_path).read_bytes()).hexdigest() if Path(identity_path).is_file() else None
    if previous.get('status') in ('verified','integrity_failed') and previous.get('path')==str(path) and previous.get('signature')==current and previous.get('identity_sha256')==identity_sha:
        return previous
    result={'status':'waiting','path':str(path),'signature':current,'observed_utc':now.isoformat(),'stable_seconds':0,'identity_sha256':identity_sha}
    same=previous.get('path')==str(path) and previous.get('signature')==current
    since=previous.get('stable_since_utc',previous.get('observed_utc')) if same else now.isoformat()
    result['stable_since_utc']=since
    result['stable_seconds']=(now-datetime.fromisoformat(since)).total_seconds()
    if result['stable_seconds']<minimum_seconds:
        result['reason']='Need two stable observations at least 60 seconds apart';write_json(state_path,result);return result
    if not Path(identity_path).is_file():
        result['reason']='Waiting for verified results identity contract';write_json(state_path,result);return result
    identity=json.loads(Path(identity_path).read_text(encoding='utf8'))
    from inspect_reading_models import bind_identity
    try:
        with zipfile.ZipFile(path) as z:
            entries,records,_=inspect_entries(z);confirm_kind(set(records),'models')
            bind_identity(records,identity)
        result['central_directory_members']=len(entries)
    except (OSError,ValueError,KeyError,zipfile.BadZipFile) as error:
        result['reason']='Central directory/manifest incomplete or wrong identity: '+type(error).__name__
        write_json(state_path,result);return result
    try:
        verified=verify_archive(path,'models',progress=lambda text:print(text,flush=True))
        receipt=ROOT/'outputs/reading-hans-model-verification.json';write_json(receipt,verified)
        result.update(status='verified',verification_receipt=str(receipt),archive_sha256=verified['archive_sha256'],
            full_crc_and_member_sha256=True,reason='Stable, correct identity, no active writer, full CRC and manifest SHA passed')
    except OSError as error:
        result.update(reason='Still being written or unavailable: '+str(error))
    except (ValueError,KeyError,zipfile.BadZipFile) as error:
        result.update(status='integrity_failed',reason=type(error).__name__+': '+str(error))
    write_json(state_path,result);return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--state',type=Path,default=STATE);args=ap.parse_args()
    print(json.dumps(observe(args.state),ensure_ascii=False,indent=2))
