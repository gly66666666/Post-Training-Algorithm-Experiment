"""No CUDA-label rebuilds; missing small packages must keep the existing torch wheel."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from check_training_environment import checkpoint_floor
from environment_reuse import action_for,light_requirements,overlay_commands,select_environment


class EnvironmentReuseTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.sources={'pypi_index':'https://pypi.example/simple','torch_index':'https://torch.example/cu124'}
        self.ready={'status':'compatible','core_reusable':True,'torch_import':True,'checkpoint_reader_supported':True,
            'driver':{'available':True},'cuda_runtime':'12.6','versions':{'torch':'2.7.1+cu126'},
            'missing':[],'parent_sites':[str(self.root/'site-packages')],'runtime_smoke':{'passed':True}}
        class Runner:
            def __init__(self,root):self.log_dir=root/'logs';self.log_dir.mkdir();self.calls=[];self.summary={}
            def step(self,name,command):self.calls.append((name,command))
            def save(self):pass
        self.runner=Runner(self.root);self.args=SimpleNamespace(env_dir='.venv-cu124',python=None,setup='auto')

    def select(self,reports,**kwargs):
        with patch('environment_reuse.ROOT',self.root),patch('environment_reuse.candidate_pythons',return_value=[self.root/'python']),\
                patch('environment_reuse.inspect_python',side_effect=reports):
            return select_environment(self.args,self.runner,{},self.sources,**kwargs)

    def test_different_torch_and_cuda_versions_reuse_without_download(self):
        python=self.select([self.ready,self.ready])
        self.assertEqual(python,self.root/'python');self.assertEqual(self.runner.calls,[])
        self.assertFalse(self.runner.summary['environment']['torch_downloaded'])

    def test_minor_patch_and_newer_major_are_not_exact_match_gates(self):
        for value in ('2.6.1+cu124','2.8.0+cu128','3.0.0+cu130'):
            report={**self.ready,'versions':{'torch':value}}
            self.assertEqual(action_for(report),'reuse');self.assertTrue(checkpoint_floor(value))

    def test_always_flag_does_not_force_redownload_of_compatible_torch(self):
        self.args.setup='always';self.select([self.ready,self.ready]);self.assertEqual(self.runner.calls,[])

    def test_missing_markdown_repairs_only_small_package_with_torch_constraint(self):
        report={**self.ready,'status':'needs_attention','missing':['Markdown']}
        self.select([report,self.ready])
        install=next(c for n,c in self.runner.calls if n=='install-missing-small-packages')
        self.assertIn('Markdown==3.7',install);self.assertIn('--constraint',install)
        self.assertFalse(any(s.startswith('torch==') for s in install))
        self.assertNotIn('-r',install)
        text=(self.runner.log_dir/'keep-existing-torch.txt').read_text(encoding='utf8')
        self.assertEqual(text,'torch==2.7.1+cu126\n');self.assertFalse(self.runner.summary['environment']['torch_downloaded'])

    def test_setup_never_performs_no_install_when_packages_missing(self):
        self.args.setup='never';report={**self.ready,'status':'needs_attention','missing':['Markdown']}
        with self.assertRaises(ValueError):self.select([report])
        self.assertEqual(self.runner.calls,[])

    def test_existing_cuda_and_triton_packages_are_locked_too(self):
        report={**self.ready,'status':'needs_attention','missing':['Markdown'],
            'protected_wheels':{'torch':'2.7.1+cu126','nvidia-cublas-cu12':'12.6.4.1','triton':'3.3.1'}}
        self.select([report,self.ready])
        text=(self.runner.log_dir/'keep-existing-torch.txt').read_text(encoding='utf8')
        self.assertIn('nvidia-cublas-cu12==12.6.4.1',text);self.assertIn('triton==3.3.1',text)

    def test_check_only_never_downloads(self):
        report={**self.ready,'status':'needs_attention','missing':['Markdown']}
        with self.assertRaises(ValueError):self.select([report],allow_install=False)
        self.assertEqual(self.runner.calls,[])

    def test_cuda_driver_failure_is_not_fixed_by_blind_torch_install(self):
        report={**self.ready,'status':'needs_attention','core_reusable':False,'errors':[{'category':'cuda','message':'driver failed'}]}
        with self.assertRaises(ValueError):self.select([report])
        self.assertEqual(self.runner.calls,[])

    def test_unavailable_gpu_does_not_download_anything(self):
        report={**self.ready,'status':'needs_attention','core_reusable':False,'driver':{'available':False}}
        with self.assertRaises(ValueError):self.select([report])
        self.assertEqual(self.runner.calls,[])

    def test_251_checkpoint_limit_is_distinct_from_version_label_mismatch(self):
        self.assertFalse(checkpoint_floor('2.5.1+cu124'))
        report={**self.ready,'status':'needs_attention','core_reusable':False,'checkpoint_reader_supported':False}
        self.assertEqual(action_for(report),'core_install')

    def test_light_repair_never_targets_torch(self):
        report={**self.ready,'status':'needs_attention','missing':[]}
        self.assertFalse(any(x.startswith('torch') for x in light_requirements(report)))

    def test_runtime_failure_triggers_only_small_stack_repair(self):
        failed={**self.ready,'status':'needs_attention','errors':[{'category':'training_api','message':'missing field'}]}
        self.select([self.ready,failed,self.ready])
        self.assertFalse(any(n=='install-torch-cu124' for n,c in self.runner.calls))
        self.assertFalse(self.runner.summary['environment']['torch_downloaded'])

    def test_environment_parent_escape_rejected_before_probe(self):
        self.args.env_dir='../outside'
        with self.assertRaises(ValueError):self.select([self.ready,self.ready])
        self.assertEqual(self.runner.calls,[])

    def test_overlay_does_not_rewrite_parent_environment(self):
        child,commands=overlay_commands(self.root/'parent/python',self.root/'child',self.ready,self.sources)
        self.assertIn('--system-site-packages',commands[0][1])
        self.assertTrue(all(str(self.root/'parent/python')!=c[0] for n,c in commands[1:]))
        self.assertIn(str(child),commands[1][1])


if __name__=='__main__':unittest.main()
