#!/usr/bin/env python3
"""Package committed source only; never include dirty files, checkpoints, caches or credentials."""
import argparse
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import subprocess
import zipfile

from data_contracts import ROOT,file_sha256,require


def build(output):
    output=Path(output).resolve();require(not output.exists(),'Choose a new source ZIP path')
    git='git';commit=subprocess.check_output([git,'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    raw=subprocess.check_output([git,'archive','--format=zip',commit],cwd=ROOT)
    records=[];prefix='Post-Training-Algorithm-Experiment/'
    output.parent.mkdir(parents=True,exist_ok=True);partial=output.with_suffix(output.suffix+'.partial')
    require(not partial.exists(),'Preserve existing partial bundle and choose a different output filename')
    with zipfile.ZipFile(io.BytesIO(raw)) as source,zipfile.ZipFile(partial,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as target:
        require('scripts/run_quality_session.py' in source.namelist(),'Commit diagnostic scripts before packaging; dirty working files are excluded')
        for info in source.infolist():
            if info.is_dir():continue
            name=info.filename;p=PurePosixPath(name)
            require(not p.is_absolute() and '..' not in p.parts and '\\' not in name,'Unsafe committed path')
            require(not name.endswith(('.safetensors','.pt','.bin','.zip','.temp','.exe','.dll')),'Weight/archive/binary found in committed source')
            require(info.file_size<32*2**20,'Large committed source file: '+name)
            data=source.read(name);target.writestr(prefix+name,data)
            records.append({'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
        manifest={'schema_version':1,'source_commit':commit,'scope':'Exact committed Git source; dirty working files excluded; no model weights',
            'files':records,'entry':'start_quality_cloud.sh'}
        target.writestr(prefix+'SOURCE_BUNDLE_MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(partial) as z:
        require(z.testzip() is None,'Source ZIP CRC failed')
        for row in records:require(hashlib.sha256(z.read(prefix+row['path'])).hexdigest()==row['sha256'],'Source ZIP member hash differs')
    partial.replace(output);sha=file_sha256(output)
    output.with_suffix(output.suffix+'.sha256').write_text(sha+'  '+output.name+'\n',encoding='ascii')
    print(json.dumps({'path':str(output),'bytes':output.stat().st_size,'sha256':sha,'source_commit':commit,'members':len(records)+1},indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();build(args.output)
