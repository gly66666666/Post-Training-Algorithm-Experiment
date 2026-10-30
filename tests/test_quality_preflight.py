"""Catch expensive setup failures before installation; budgets stay explicit estimates."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from preflight_quality import capacity_budget,preflight,source_inventory
from run_quality_session import description


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.source={'merged_weight_bytes':3087467144,'adapter_weight_bytes':73911112,'restore_bytes':6296490729}

    def test_fifty_gib_is_not_enough_for_fresh_full_backup_plan(self):
        result=capacity_budget(self.source)
        self.assertGreater(result['required_free_bytes'],50*2**30)
        self.assertEqual(result['training_stages_at_most'],5)

    def test_diagnostic_and_results_only_budgets_are_smaller(self):
        full=capacity_budget(self.source)
        diagnostic=capacity_budget(self.source,task='diagnose',backup_mode='results')
        self.assertEqual(diagnostic['training_stages_at_most'],2)
        self.assertLess(diagnostic['required_free_bytes'],full['required_free_bytes'])
        self.assertEqual(diagnostic['components_bytes']['new_full_model_backup'],0)

    def test_existing_outputs_are_not_double_counted_on_resume(self):
        fresh=capacity_budget(self.source)
        occupied=fresh['components_bytes']['new_training_exports_and_checkpoints']
        resumed=capacity_budget({**self.source,'restore_remaining_bytes':0},existing_training_bytes=occupied,all_training_bytes=occupied)
        self.assertEqual(resumed['components_bytes']['new_training_exports_and_checkpoints'],0)
        self.assertEqual(resumed['components_bytes']['selective_restore'],0)
        self.assertEqual(resumed['components_bytes']['new_full_model_backup'],occupied)

    def test_nonfinite_or_negative_allowances_rejected(self):
        for value in (float('nan'),float('inf'),-1):
            with self.assertRaises(ValueError):capacity_budget(self.source,reserve_gib=value)

    def test_missing_source_fails_without_installation(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):source_inventory(archive=Path(d)/'missing.zip')

    def test_preallocated_or_incomplete_zip_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'download.oss.temp';p.write_bytes(b'PK'+b'\0'*1024)
            with self.assertRaises(zipfile.BadZipFile):source_inventory(archive=p)

    def test_archive_preflight_is_explicitly_not_full_crc_verification(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'models.zip';prefix='outputs/reading-hans-session/';files={}
            for stage in ('sft','dpo'):
                for name in ('model.safetensors','config.json','tokenizer.json','tokenizer_config.json'):
                    files[prefix+'training/'+stage+'/merged/'+name]=name.encode()
            for name in ('adapter_model.safetensors','adapter_config.json','tokenizer.json','tokenizer_config.json'):
                files[prefix+'training/sft/adapter/'+name]=name.encode()
            records=[{'path':n,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()} for n,data in files.items()]
            identity={'merged_weight_sha256':{s:hashlib.sha256(b'model.safetensors').hexdigest() for s in ('sft','dpo')},
                'tokenizer_sha256':hashlib.sha256(b'tokenizer.json').hexdigest()}
            with zipfile.ZipFile(p,'w') as z:
                for n,data in files.items():z.writestr(n,data)
                z.writestr('BACKUP_MANIFEST.json',json.dumps({'files':records}))
            result=source_inventory(archive=p,identity=identity)
            self.assertFalse(result['full_crc_and_weight_sha_verified'])
            identity['merged_weight_sha256']['sft']='wrong'
            with self.assertRaises(ValueError):source_inventory(archive=p,identity=identity)

    def test_low_disk_report_does_not_claim_cuda_or_installation(self):
        plan=json.loads((ROOT/'configs/quality_session.json').read_text(encoding='utf8'))
        with patch('preflight_quality.source_inventory',return_value=self.source),patch('preflight_quality.shutil.disk_usage',return_value=SimpleNamespace(free=1)):
            result=preflight(plan,archive=Path('fixture.zip'))
        self.assertEqual(result['status'],'insufficient_disk');self.assertFalse(result['cuda_checked'])
        self.assertFalse(result['environment_installed']);self.assertFalse(result['final_test_generated_or_scored'])

    def test_diagnose_plan_omits_formal_training_and_dpo(self):
        plan=json.loads((ROOT/'configs/quality_session.json').read_text(encoding='utf8'))
        result=description(plan,'diagnose')
        self.assertIn('micro_quality_gate',result['flow'])
        self.assertNotIn('3072_row_sft_continuation',result['flow'])
        self.assertEqual(result['flow'][-1],'backup')


if __name__=='__main__':unittest.main()
