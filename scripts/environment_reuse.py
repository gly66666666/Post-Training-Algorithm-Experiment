#!/usr/bin/env python3
"""Reuse working interpreters first; repair small dependencies without replacing torch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from data_contracts import ROOT,require
from run_cloud_pipeline import install_commands,validate_setup_bootstrap
from training_runtime import write_json
from package_sources import install_step


def action_for(report):
    if report.get('status')=='compatible':return 'reuse'
    if report.get('core_reusable'):return 'light_repair'
    if not report.get('driver',{}).get('available'):return 'gpu_blocked'
    if not report.get('torch_import') or not report.get('checkpoint_reader_supported') or report.get('cuda_runtime') is None:
        return 'core_install'
    return 'gpu_blocked'  # A real CUDA/BF16 failure is not evidence that reinstalling fixes the driver.


def candidate_pythons(args,root=ROOT):
    root=Path(root);suffix=Path('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    if getattr(args,'python',None):return [Path(args.python).absolute()]
    values=[root/args.env_dir/suffix]
    values += [Path(os.environ[k])/suffix for k in ('VIRTUAL_ENV','CONDA_PREFIX') if os.environ.get(k)]
    values += [Path(sys.executable)]
    values += [p/suffix for p in sorted(root.glob('.venv*')) if p.is_dir()]
    result=[];seen=set()
    for p in values:
        # Do not resolve symlinks: a venv python symlink must keep its pyvenv.cfg context.
        key=os.path.normcase(str(p.absolute()))
        if p.is_file() and key not in seen:result.append(p.absolute());seen.add(key)
    return result


def inspect_python(python,folder,environment,level='inventory',allow_cpu=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);stem=level+'-'+uuid.uuid4().hex[:8];output=folder/(stem+'.json')
    command=[str(python),'scripts/check_training_environment.py','--level',level,'--output',str(output)]
    if allow_cpu:command+=['--allow-cpu']
    try:
        p=subprocess.run(command,cwd=ROOT,env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,encoding='utf8',errors='replace',timeout=180)
        (folder/(stem+'.log')).write_text(p.stdout,encoding='utf8')
        if output.exists():return json.loads(output.read_text(encoding='utf8'))
        return {'status':'needs_attention','errors':[{'category':'probe','message':'Interpreter probe exited without a report; inspect '+str(folder/(stem+'.log'))}]}
    except (OSError,subprocess.TimeoutExpired) as exc:
        return {'status':'needs_attention','errors':[{'category':'probe','message':str(exc)[:1500]}]}


def light_requirements(report,root=ROOT):
    pins={}
    for filename in ('requirements.train.cu124.txt','requirements.analysis.txt','requirements.reading.txt'):
        for raw in (Path(root)/filename).read_text(encoding='utf8').splitlines():
            line=raw.split('#',1)[0].strip()
            if line:
                name,_=line.split('==',1)
                if name!='torch':pins[name]=line
    if report.get('missing'):
        targets=[pins[name] for name in report['missing'] if name!='torch']
        if report.get('versions',{}).get('opencc-python-reimplemented') not in (None,'0.1.7'):
            targets.append(pins['opencc-python-reimplemented'])
        return sorted(set(targets))
    # Missing APIs/ABI instead of absent packages: repair the small tested stack,
    # with torch pinned to its EXISTING wheel so the resolver cannot replace it.
    return sorted(pins.values())


def overlay_commands(parent,folder,report,sources,bootstrap=sys.executable):
    folder=Path(folder);python=folder/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    require(all(Path(p).is_absolute() and '\n' not in p and '\r' not in p for p in report['parent_sites']),'Unsafe inherited package path')
    code=("import pathlib,sysconfig; p=pathlib.Path(sysconfig.get_paths()['purelib'])/'posttrain_parent.pth'; "
        "p.write_text("+repr('\n'.join(report['parent_sites'])+'\n')+",encoding='utf8')")
    return python,[
        ('create-reuse-overlay',[str(parent),'-m','venv','--without-pip','--system-site-packages',str(folder)]),
        ('inherit-working-packages',[str(python),'-c',code]),
        ('bootstrap-overlay-pip',[str(bootstrap),'-m','pip','--python',str(folder),'install','--upgrade','pip',
            '--index-url',sources['pypi_index'],'--timeout','60','--retries','3'])]


def select_environment(args,runner,environment,sources,*,allow_install=True,allow_cpu=False):
    root=ROOT;env_dir=(root/args.env_dir).resolve()
    require(env_dir.is_relative_to(root) and env_dir!=root,'Environment directory must stay inside project')
    probes=runner.log_dir/'environment-probes';observed=[];repairable=[];core=[]
    for index,python in enumerate(candidate_pythons(args)):
        report=inspect_python(python,probes/str(index),environment,allow_cpu=allow_cpu)
        action=action_for(report)
        if action=='reuse':
            report=inspect_python(python,probes/str(index),environment,'runtime',allow_cpu)
            action=action_for(report)
        observed.append({'python':str(python),'action':action,'report':report})
        if action=='reuse':
            selection={'decision':'reuse_without_installation','python':str(python),'versions':report['versions'],
                'cuda_runtime':report.get('cuda_runtime'),'runtime_smoke':report.get('runtime_smoke'),
                'torch_downloaded':False,'observed':observed}
            write_json(runner.log_dir/'environment-selection.json',selection)
            runner.summary['environment']=selection;runner.save()
            print('[environment] Reusing '+str(python)+'; no package downloads',flush=True)
            return python
        if action=='light_repair':repairable.append((len(report.get('missing',[])),python,report))
        if action=='core_install':core.append((python,report))
    write_json(runner.log_dir/'environment-selection.json',{'decision':'no_ready_candidate','observed':observed,'torch_downloaded':False})
    require(allow_install and args.setup!='never','No compatible environment passed actual checks; no installation performed. Inspect environment-probes/*.json/log')
    if repairable:
        _,parent,report=min(repairable,key=lambda r:r[0])
        tag=hashlib.sha256(json.dumps({'parent':str(parent),'torch':report['versions']['torch'],'sites':report['parent_sites']},sort_keys=True).encode()).hexdigest()[:10]
        folder=root/('.venv-reuse-'+tag)
        provenance={'parent':str(parent),'torch':report['versions']['torch'],'sites':report['parent_sites']}
        marker=folder/'.posttrain-parent.json'
        if folder.exists():
            require(marker.is_file() and json.loads(marker.read_text(encoding='utf8'))==provenance,
                'Unrecognized environment preserved; choose a different --env-dir or inspect '+str(folder))
        else:
            folder.mkdir();write_json(marker,provenance)
        python,commands=overlay_commands(parent,folder,report,sources)
        for name,command in commands:
            if name=='create-reuse-overlay' and python.is_file():continue
            install_step(args,runner,name,command,sources)
        # Verify torch is inherited before invoking the dependency resolver.
        check="from importlib.metadata import version; import torch; assert version('torch')=="+repr(report['versions']['torch'])+"; assert str(torch.__version__)=="+repr(report.get('torch_python_version',report['versions']['torch']))
        runner.step('verify-inherited-torch',[str(python),'-c',check])
        protected={**report.get('protected_wheels',{}),'torch':report['versions']['torch']}
        require(all('\n' not in v and '\r' not in v for v in protected.values()),'Invalid package version metadata')
        constraint=runner.log_dir/'keep-existing-torch.txt'
        constraint.write_text(''.join(name+'=='+value+'\n' for name,value in sorted(protected.items())),encoding='utf8')
        targets=light_requirements({}) if getattr(args,'pin_small_training_stack',False) else light_requirements(report)
        install_step(args,runner,'install-missing-small-packages',[str(python),'-m','pip','install','--index-url',sources['pypi_index'],
            '--timeout','60','--retries','3','--constraint',str(constraint),*targets],sources)
        decision='reuse_torch_in_isolated_overlay';downloaded=False
    else:
        require(bool(core),'GPU/driver/BF16 checks failed; installing another environment is not a proven remedy. Inspect probe reports; no downloads started')
        # Actual missing/CPU-only torch or required checkpoint reader failure;
        # this is not an exact-version/CUDA-label mismatch.
        detail={'parent':str(core[0][0]),'errors':core[0][1].get('errors',[])}
        tag=hashlib.sha256(json.dumps(detail,sort_keys=True).encode()).hexdigest()[:10]
        folder=env_dir if not env_dir.exists() else root/('.venv-cu124-repair-'+tag)
        require(not folder.exists(),'Incomplete fallback environment preserved: '+str(folder))
        validate_setup_bootstrap(folder);python=folder/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
        print('[environment] Core installation needed: '+json.dumps(detail,ensure_ascii=False),flush=True)
        for name,command in install_commands(sys.executable,python,folder,sources):install_step(args,runner,name,command,sources)
        install_step(args,runner,'install-report-and-reading',[str(python),'-m','pip','install','--index-url',sources['pypi_index'],
            '--timeout','60','--retries','3','-r','requirements.analysis.txt','-r','requirements.reading.txt'],sources)
        decision='isolated_fallback_for_actual_core_failure';downloaded=True
    final=inspect_python(python,probes/'final',environment,'runtime',allow_cpu)
    selection={'decision':decision,'python':str(python),'torch_downloaded':downloaded,'observed':observed,'final':final}
    write_json(runner.log_dir/'environment-selection.json',selection);runner.summary['environment']=selection;runner.save()
    require(final.get('status')=='compatible','Repaired environment failed actual checks; original environments preserved. Inspect final probe; no further automatic rebuild')
    return python


if __name__=='__main__':
    from run_cloud_pipeline import LoggedRunner,configure_sources,DEFAULT_HF_ENDPOINT,DEFAULT_PYPI_INDEX,DEFAULT_TORCH_INDEX
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--python');ap.add_argument('--env-dir',default='.venv-cu124')
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/environment-check');ap.add_argument('--allow-cpu',action='store_true');args=ap.parse_args();args.setup='never'
    environment=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
    sources=configure_sources(environment,DEFAULT_PYPI_INDEX,DEFAULT_TORCH_INDEX,DEFAULT_HF_ENDPOINT)
    runner=LoggedRunner(ROOT,args.output,environment,180)
    try:select_environment(args,runner,environment,sources,allow_install=False,allow_cpu=args.allow_cpu);runner.summary['status']='checks_passed';code=0
    except ValueError as exc:runner.summary.update(status='checks_failed',error=str(exc));print('[environment-check] '+str(exc));code=2
    runner.save();raise SystemExit(code)
