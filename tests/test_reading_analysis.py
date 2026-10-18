"""Meaningful corruption, download-race, provenance and diagnostic regression tests."""
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from datetime import datetime,timezone,timedelta
from unittest.mock import patch
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from archive_evidence import inspect_entries,verify_archive,import_small,signature,readonly_without_writer
from analyze_reading_run import diagnostics,unique_history,wilson,save_csv
from inspect_reading_models import bind_identity,tensor_header,inspect,STEPS
from watch_reading_model import observe
from audit_reading_answer_tokens import measure
from types import SimpleNamespace

ROOT='outputs/reading-hans-session/'
STAGES=('sft','dpo','dpo-lr1e5','dpo-steps768')


def make_zip(path,kind='results',bad_hash=False):
    files={ROOT+'training/'+n+'/trainer_state.json':b'{"global_step":384}' for n in STAGES}
    if kind=='results':files.update({ROOT+'validation/'+n+'.jsonl':b'{}\n' for n in ('base',)+STAGES})
    else:
        files.update({ROOT+'training/'+n+'/merged/model.safetensors':b'example-tensor' for n in STAGES})
        files['data/reading_zh_hans_v2/manifest.json']=b'{}'
    records=[{'path':k,'bytes':len(v),'sha256':hashlib.sha256(v).hexdigest()} for k,v in files.items()]
    if bad_hash:records[0]['sha256']='0'*64
    manifest={'files':records,'created_utc':'2026-10-17T12:00:00+00:00'}
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_STORED) as z:
        for k,v in files.items():z.writestr(k,v)
        z.writestr('BACKUP_MANIFEST.json',json.dumps(manifest))
    identity={'run_id':'test','data_manifest_sha256':hashlib.sha256(b'{}').hexdigest(),
        'merged_weight_sha256':{n:hashlib.sha256(b'example-tensor').hexdigest() for n in STAGES}}
    return identity


class ReadingEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)

    def test_verified_archive_and_small_import(self):
        path=self.root/'good.zip';make_zip(path);r=verify_archive(path,'results',progress=lambda _:None)
        self.assertTrue(r['full_crc_and_member_sha256']);self.assertEqual(r['zip_members'],10)
        self.assertEqual(r['archive_sha256'],hashlib.sha256(path.read_bytes()).hexdigest())
        target=self.root/'import';self.assertEqual(import_small(path,target,r),10)
        with self.assertRaises(ValueError):import_small(path,target,r)

    def test_member_sha_mismatch_rejected(self):
        path=self.root/'bad.zip';make_zip(path,bad_hash=True)
        with self.assertRaisesRegex(ValueError,'SHA differs'):verify_archive(path,'results',progress=lambda _:None)

    def test_crc_corruption_rejected(self):
        path=self.root/'bad-crc.zip';make_zip(path)
        with zipfile.ZipFile(path) as z:info=z.infolist()[0]
        raw=bytearray(path.read_bytes());offset=info.header_offset+30+len(info.filename.encode())+len(info.extra)
        raw[offset]^=1;path.write_bytes(raw)
        with self.assertRaises(zipfile.BadZipFile):verify_archive(path,'results',progress=lambda _:None)

    def test_unsafe_path_rejected(self):
        path=self.root/'unsafe.zip'
        with zipfile.ZipFile(path,'w') as z:z.writestr('../outside.json','{}')
        with zipfile.ZipFile(path) as z:
            with self.assertRaisesRegex(ValueError,'Unsafe'):inspect_entries(z)

    def test_changed_source_is_not_imported(self):
        path=self.root/'good.zip';make_zip(path);r=verify_archive(path,'results',progress=lambda _:None)
        path.write_bytes(path.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'Source differs'):import_small(path,self.root/'import',r)

    def test_wrong_kind_rejected(self):
        path=self.root/'results.zip';make_zip(path)
        with self.assertRaisesRegex(ValueError,'full model'):verify_archive(path,'models',progress=lambda _:None)

    def test_model_identity_binds_to_evaluated_weights(self):
        path=self.root/'models.zip';identity=make_zip(path,'models')
        with zipfile.ZipFile(path) as z:
            _,records,_=inspect_entries(z);bind_identity(records,identity)
            identity['merged_weight_sha256']['sft']='0'*64
            with self.assertRaisesRegex(ValueError,'another run'):bind_identity(records,identity)

    def test_full_model_header_inspection_and_checkpoint_consistency(self):
        path=self.root/'models.zip'
        header=json.dumps({'weight':{'dtype':'BF16','shape':[2,3],'data_offsets':[0,12]}}).encode()
        tensor=struct.pack('<Q',len(header))+header+bytes(12)
        files={'data/reading_zh_hans_v2/manifest.json':b'{}'}
        for stage,step in STEPS.items():
            root=ROOT+'training/'+stage+'/'
            files[root+'trainer_state.json']=json.dumps({'global_step':step}).encode()
            files[root+'merged/model.safetensors']=tensor
            files[root+'adapter/adapter_model.safetensors']=tensor
            files[root+f'checkpoint-{step}/adapter_model.safetensors']=tensor
            files[root+f'checkpoint-{step}/trainer_state.json']=json.dumps({'global_step':step}).encode()
            files[root+'merged/config.json']=json.dumps({'eos_token_id':151645,'pad_token_id':151643}).encode()
            files[root+'adapter/adapter_config.json']=b'{"r":16}'
            for folder in ['merged/','adapter/',f'checkpoint-{step}/']:files[root+folder+'tokenizer.json']=b'{}'
        def write():
            records=[{'path':k,'bytes':len(v),'sha256':hashlib.sha256(v).hexdigest()} for k,v in files.items()]
            with zipfile.ZipFile(path,'w') as z:
                for k,v in files.items():z.writestr(k,v)
                z.writestr('BACKUP_MANIFEST.json',json.dumps({'files':records}))
        identity={'run_id':'test','data_manifest_sha256':hashlib.sha256(b'{}').hexdigest(),
            'merged_weight_sha256':{n:hashlib.sha256(tensor).hexdigest() for n in STAGES}}
        identity['tokenizer_sha256']=hashlib.sha256(b'{}').hexdigest()
        write();receipt=verify_archive(path,'models',progress=lambda _:None)
        result=inspect(path,receipt,identity)
        self.assertTrue(result['no_pickle_deserialized']);self.assertTrue(result['models']['sft']['final_adapter_equals_checkpoint'])
        self.assertFalse(result['models']['sft']['optimizer_scheduler_rng_files_present'])
        self.assertEqual(len(result['models']['sft']['tokenizer_copies_sha256']),3)
        self.assertEqual(result['models']['sft']['merged_weight_sha256'],identity['merged_weight_sha256']['sft'])
        files[ROOT+'training/sft/adapter/tokenizer.json']=b'wrong-tokenizer'
        write();receipt=verify_archive(path,'models',progress=lambda _:None)
        with self.assertRaisesRegex(ValueError,'Tokenizer copy differs'):inspect(path,receipt,identity)
        files[ROOT+'training/sft/adapter/tokenizer.json']=b'{}'
        files[ROOT+'training/sft/checkpoint-384/adapter_model.safetensors']=tensor+b'wrong-checkpoint'
        write();receipt=verify_archive(path,'models',progress=lambda _:None)
        with self.assertRaisesRegex(ValueError,'checkpoint differ'):inspect(path,receipt,identity)

    def test_two_observations_needed_even_for_complete_zip(self):
        path=self.root/'models.zip';identity=make_zip(path,'models');ip=self.root/'identity.json';ip.write_text(json.dumps(identity))
        sp=self.root/'state.json';r=observe(sp,(path,),identity_path=ip)
        self.assertEqual(r['status'],'waiting');self.assertEqual(r['stable_seconds'],0)
        r['stable_since_utc']=(datetime.now(timezone.utc)-timedelta(seconds=65)).isoformat();sp.write_text(json.dumps(r))
        with patch('watch_reading_model.ROOT',self.root):r=observe(sp,(path,),identity_path=ip)
        self.assertEqual(r['status'],'verified')
        with patch('watch_reading_model.verify_archive',side_effect=AssertionError('Must not rescan')):
            self.assertEqual(observe(sp,(path,),identity_path=ip)['status'],'verified')

    def test_integrity_failure_is_cached_until_source_changes(self):
        path=self.root/'models.zip';identity=make_zip(path,'models',bad_hash=True)
        ip=self.root/'identity.json';ip.write_text(json.dumps(identity));sp=self.root/'state.json'
        with patch('watch_reading_model.ROOT',self.root):
            result=observe(sp,(path,),minimum_seconds=0,identity_path=ip)
            self.assertEqual(result['status'],'integrity_failed')
            with patch('watch_reading_model.verify_archive',side_effect=AssertionError('Must not rescan unchanged failed file')):
                self.assertEqual(observe(sp,(path,),minimum_seconds=0,identity_path=ip)['status'],'integrity_failed')
            previous=signature(path);make_zip(path,'models')
            os.utime(path,ns=(path.stat().st_atime_ns,previous['mtime_ns']+2000000))
            self.assertEqual(observe(sp,(path,),minimum_seconds=0,identity_path=ip)['status'],'verified')

    def test_preallocated_incomplete_file_is_not_complete(self):
        path=self.root/'download.oss.temp';path.write_bytes(b'PK\x03\x04'+bytes(10000))
        ip=self.root/'identity.json';ip.write_text('{}');sp=self.root/'state.json'
        r=observe(sp,(path,),minimum_seconds=0,identity_path=ip);self.assertEqual(r['status'],'waiting')
        self.assertIn('incomplete',r['reason'])

    def test_incomplete_archive_missing(self):
        self.assertEqual(observe(self.root/'state.json',(self.root/'missing.zip',))['status'],'missing')

    @unittest.skipUnless(os.name=='nt','Windows sharing semantics')
    def test_active_writer_blocks_readonly_analysis(self):
        path=self.root/'download.zip';path.write_bytes(b'example')
        with path.open('r+b'):
            with self.assertRaises(OSError):
                with readonly_without_writer(path):pass

    def test_safetensors_extent_and_header_limits(self):
        path=self.root/'headers.zip';header=json.dumps({'weight':{'dtype':'BF16','shape':[2,3],'data_offsets':[0,12]}}).encode()
        with zipfile.ZipFile(path,'w') as z:
            z.writestr('good',struct.pack('<Q',len(header))+header+bytes(12))
            z.writestr('bad',struct.pack('<Q',100*2**20))
        with zipfile.ZipFile(path) as z:
            self.assertEqual(tensor_header(z,'good')['parameter_elements'],6)
            with self.assertRaisesRegex(ValueError,'Unsafe'):tensor_header(z,'bad')


class DiagnosticTests(unittest.TestCase):
    def test_answer_budget_includes_eos_and_keeps_alias_counts(self):
        class TinyTokenizer:
            def encode(self,text,add_special_tokens=False):
                return SimpleNamespace(ids=list(range(len(text.removesuffix('<|im_end|>'))+int(text.endswith('<|im_end|>')))))
        result=measure([['a'*64],['b','c'*63]],TinyTokenizer())
        self.assertEqual(result['rows'],2);self.assertEqual(result['answer_aliases'],3)
        self.assertEqual(result['max_answer_plus_eos_tokens'],65)
        self.assertEqual(result['rows_with_no_reference_fitting_64_including_eos'],1)
        self.assertFalse(result['all_reference_aliases_fit_64_including_eos'])
        with self.assertRaises(ValueError):measure([],TinyTokenizer())

    def test_reference_prefix_does_not_mean_exact_match(self):
        norm=lambda t:''.join(t.split())
        d=diagnostics('150分钟内GuidIdGuidIdGuidId',['150分钟内'],norm)
        self.assertTrue(d['reference_prefix_ge2']);self.assertGreater(d['repeated_trigram_fraction'],0)
        self.assertFalse(diagnostics('一一一',['一'],norm)['reference_ge2_available'])

    def test_zero_hit_wilson_is_not_degenerate_bootstrap(self):
        low,high=wilson(0,256);self.assertAlmostEqual(low,0);self.assertGreater(high,1);self.assertLess(high,1.5)

    def test_resume_history_conflicts_not_silently_overwritten(self):
        rows=[{'step':8,'loss':1.0},{'step':8,'loss':1.0},{'step':8,'eval_loss':2.0}]
        values,duplicates=unique_history(rows);self.assertEqual(len(values),2);self.assertEqual(duplicates,1)
        with self.assertRaisesRegex(ValueError,'Conflicting'):unique_history(rows+[{'step':8,'loss':3.0}])

    def test_csv_union_fields_and_formula_guard(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'report.csv';save_csv(p,[{'model':'one','output':'=1+1'},{'model':'two','extra':3}])
            text=p.read_text(encoding='utf-8-sig');self.assertIn('extra',text);self.assertIn("'=1+1",text)


if __name__=='__main__':unittest.main()
