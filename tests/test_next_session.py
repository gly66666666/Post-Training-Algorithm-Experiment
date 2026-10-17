"""Negative-path tests for tomorrow's workflow. No torch, GPU, network or paid APIs."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
import shutil
from unittest.mock import patch

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts';sys.path.insert(0,str(SCRIPTS))
from data_contracts import digest,file_sha256,write_jsonl
from eval_suite import aggregate,contract,recover_partial_tail,run_suite,validate_plan,seed_cache
from restore_experiment import inventory,restore
from backup_run import pack
from prepare_next_session import prepare_data_controls,bundle
from run_next_session import BudgetRunner
from build_preference_candidates import sample_seed
from report_next_session import build as build_session_report


class NextSessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)

    def plan(self):
        return {'schema_version':1,'split':'validation','data':str(self.root/'data.jsonl'),'seed':42,'max_new_tokens':64,'max_input_tokens':1536,'bootstrap':100,
            'models':[{'label':'base','model':'base','remote':False},{'label':'sft','model':'sft','remote':False}], 'comparisons':[['base','sft']]}

    def data(self):
        rows=[{'id':str(i),'group_id':str(i),'prompt_hash':'p'+str(i),'messages':[{'role':'user','content':'问'+str(i)}],'answers':['甲']} for i in range(2)]
        write_jsonl(rows,self.root/'data.jsonl');return rows

    def fixture(self):
        rows=self.data();plan=self.plan();out=self.root/'eval';out.mkdir()
        current=contract(plan,SCRIPTS.parent,self.root,self.root/'data.jsonl','cpu')
        (out/'suite_contract.json').write_text(json.dumps(current));(out/'plan.json').write_text(json.dumps(plan))
        for model in plan['models']:
            label=model['label'];pred=[]
            for r in rows:pred.append({'id':r['id'],'prompt_hash':r['prompt_hash'],'output':'甲' if label=='sft' else '乙','output_tokens':2,'finish_reason':'stop'})
            write_jsonl(pred,out/f'{label}.jsonl')
            meta={'model':str((self.root/label).resolve()),'revision':None,'seed':42,'data_sha256':file_sha256(self.root/'data.jsonl'),
                'decoding':{'do_sample':False,'max_new_tokens':64,'max_input_tokens':1536},'template':{'template_sha256':current['template_contract_sha256']}}
            (out/f'{label}.meta.json').write_text(json.dumps(meta))
        return out

    def test_real_scorer_aggregation_and_paired_direction(self):
        out=self.fixture();s=aggregate(out)
        self.assertEqual(s['n'],2);self.assertEqual(s['models']['base']['em'],0)
        self.assertEqual(s['models']['sft']['em'],100)
        self.assertEqual(s['comparisons'][0]['em_delta_points'],100)

    def test_aggregation_rejects_mixed_decoding(self):
        out=self.fixture();p=out/'sft.meta.json';m=json.loads(p.read_text());m['decoding']['max_new_tokens']=32;p.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'Decoding'):aggregate(out)

    def test_aggregation_rejects_same_wrong_template(self):
        out=self.fixture()
        for label in ('base','sft'):
            p=out/f'{label}.meta.json';m=json.loads(p.read_text());m['template']['template_sha256']='wrong';p.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'template'):aggregate(out)

    def test_collected_linux_model_paths_can_be_aggregated_on_another_host(self):
        out=self.fixture();p=out/'suite_contract.json';saved=json.loads(p.read_text());saved['model_root']='/hy-tmp/project'
        for label in ('base','sft'):
            saved['resolved_models'][label]='/hy-tmp/project/'+label
            meta=out/f'{label}.meta.json';value=json.loads(meta.read_text());value['model']=saved['resolved_models'][label];meta.write_text(json.dumps(value))
        p.write_text(json.dumps(saved));self.assertEqual(aggregate(out)['n'],2)

    def test_secondary_answer_review_never_overwrites_primary_metrics(self):
        out=self.fixture();folder=self.root/'configs';folder.mkdir()
        policy={'data_sha256':file_sha256(self.root/'data.jsonl'),'scope':'synthetic test only','changes':{'0':{'original':['甲'],'reviewed':['乙']}}}
        p=folder/'eval_answer_review.json';p.write_text(json.dumps(policy))
        saved_path=out/'suite_contract.json';saved=json.loads(saved_path.read_text());saved['answer_review_sha256']=file_sha256(p);saved_path.write_text(json.dumps(saved))
        result=aggregate(out,self.root)
        self.assertEqual(result['models']['sft']['em'],100)
        self.assertEqual(result['answer_review_secondary']['models']['sft']['em'],50)

    def test_missing_or_duplicate_prediction_is_not_zero_score(self):
        out=self.fixture();p=out/'sft.jsonl';lines=p.read_text(encoding='utf-8').splitlines();p.write_text(lines[0]+'\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Missing predictions'):aggregate(out)
        p.write_text(lines[0]+'\n'+lines[0]+'\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'duplicate id'):aggregate(out)

    def test_partial_tail_preserves_original_and_only_repairs_last_record(self):
        p=self.root/'pred.jsonl';raw=b'{"id":"one"}\n{"id":';p.write_bytes(raw)
        recover_partial_tail(p);self.assertEqual(p.read_bytes(),b'{"id":"one"}\n')
        self.assertEqual(next(self.root.glob('*.interrupted-*')).read_bytes(),raw)
        p.write_bytes(b'bad\n{"id":"two"}\n')
        with self.assertRaisesRegex(ValueError,'Corruption inside'):recover_partial_tail(p)

    def test_valid_tail_without_newline_does_not_join_next_prediction(self):
        p=self.root/'pred.jsonl';p.write_bytes(b'{"id":"one"}');recover_partial_tail(p)
        self.assertTrue(p.read_bytes().endswith(b'\n'))

    def test_resume_contract_change_is_rejected_before_generation(self):
        self.data();plan=self.plan();out=self.root/'eval';out.mkdir()
        saved=contract(plan,SCRIPTS.parent,self.root,self.root/'data.jsonl','cpu')
        (out/'suite_contract.json').write_text(json.dumps(saved));changed=copy.deepcopy(plan);changed['seed']=7
        with self.assertRaisesRegex(ValueError,'Suite contract changed'):
            run_suite(changed,out,self.root,device='cpu',invoke=lambda *a:self.fail('Generation must not run'))

    def test_unpinned_remote_and_unsafe_labels_rejected(self):
        plan=self.plan();plan['models'][0].update(remote=True,revision='main')
        with self.assertRaisesRegex(ValueError,'full commit'):validate_plan(plan)
        plan=self.plan();plan['models'][0]['label']='../escape'
        with self.assertRaisesRegex(ValueError,'Unsafe'):validate_plan(plan)

    def test_cache_reuse_checks_identities_and_preserves_prediction_bytes(self):
        source=self.fixture();target=self.root/'reused';target.mkdir()
        saved=json.loads((source/'suite_contract.json').read_text())
        seed_cache(source,target,self.plan(),saved)
        self.assertEqual((source/'sft.jsonl').read_bytes(),(target/'sft.jsonl').read_bytes())
        changed=copy.deepcopy(saved);changed['resolved_models']['sft']='different-model'
        with self.assertRaisesRegex(ValueError,'model identity'):seed_cache(source,target,self.plan(),changed)

    def test_data_controls_are_equal_size_and_frozen_source_unchanged(self):
        path=self.root/'data/mini_zh/pref_train.jsonl';path.parent.mkdir(parents=True)
        shutil.copy2(SCRIPTS.parent/'data/mini_zh/pref_train.jsonl',path);before=file_sha256(path)
        manifest=prepare_data_controls(self.root)
        self.assertEqual([r['rows'] for r in manifest['files'].values()],[60,60])
        self.assertEqual(manifest['shared_pairs'],56);self.assertEqual(file_sha256(path),before)

    def test_session_budget_stops_before_launch_and_candidate_rng_is_stable(self):
        runner=BudgetRunner(self.root,self.root/'logs',{},session_minutes=1)
        with self.assertRaisesRegex(ValueError,'Session time budget'):runner.step('never-run',[sys.executable,'-c','raise RuntimeError()'])
        self.assertEqual(sample_seed(42,'row',1),sample_seed(42,'row',1))
        self.assertNotEqual(sample_seed(42,'row',1),sample_seed(42,'row',0))

    def archive(self,extra=None):
        path=self.root/'backup.zip';files={}
        for stage in ('sft','dpo'):
            files[f'outputs/{stage}-mini-zh/merged/config.json']=b'{}'
            files[f'outputs/{stage}-mini-zh/merged/model.safetensors']=b'fixture-not-a-model'
        if extra:files.update(extra)
        with zipfile.ZipFile(path,'w') as z:
            for name,data in files.items():z.writestr(name,data)
            z.writestr('BACKUP_MANIFEST.json',json.dumps({'files':[{'path':k,'bytes':len(v)} for k,v in files.items()]}))
        return path

    def test_restore_preserves_existing_different_model(self):
        path=self.archive();target=self.root/'restore';restore(path,target)
        model=target/'outputs/sft-mini-zh/merged/model.safetensors';model.write_bytes(b'user-change')
        with self.assertRaisesRegex(ValueError,'Existing file differs'):restore(path,target)
        self.assertEqual(model.read_bytes(),b'user-change')

    def test_unsafe_zip_path_is_rejected_before_writes(self):
        path=self.archive({'../escape':b'x'});target=self.root/'restore'
        with self.assertRaisesRegex(ValueError,'Unsafe archive'):restore(path,target)
        self.assertFalse(target.exists())

    def test_interrupted_restore_revalidates_prefix_before_continuing(self):
        path=self.archive();target=self.root/'restore';p=target/'outputs/sft-mini-zh/merged/model.safetensors.restore-partial'
        p.parent.mkdir(parents=True);p.write_bytes(b'fixture-')
        restore(path,target)
        self.assertEqual(p.with_name('model.safetensors').read_bytes(),b'fixture-not-a-model')

    def test_results_backup_excludes_weights_but_explicit_resume_keeps_them(self):
        folder=self.root/'outputs/next-session/ablations/run/checkpoint-1';folder.mkdir(parents=True)
        (folder/'trainer_state.json').write_text('{}');(folder/'optimizer.pt').write_bytes(b'fixture')
        p=pack(self.root,self.root/'small.zip')
        with zipfile.ZipFile(p) as z:self.assertFalse(any(n.endswith('.pt') for n in z.namelist()));self.assertIsNone(z.testzip())
        p=pack(self.root,self.root/'resume.zip',['outputs/next-session/ablations/run'])
        with zipfile.ZipFile(p) as z:self.assertTrue(any(n.endswith('optimizer.pt') for n in z.namelist()))

    def test_custom_output_root_is_the_one_backed_up(self):
        folder=self.root/'outputs/custom-session';folder.mkdir(parents=True);(folder/'summary.json').write_text('{}')
        p=pack(self.root,self.root/'custom.zip',result_root=folder)
        with zipfile.ZipFile(p) as z:self.assertIn('outputs/custom-session/summary.json',z.namelist())

    def test_source_bundle_contains_all_bootstrap_check_dependencies(self):
        p=self.root/'source.zip';bundle(SCRIPTS.parent,p)
        with zipfile.ZipFile(p) as z:
            names=set(z.namelist())
            for name in ('data/toy_sft.jsonl','data/toy_pref.jsonl','results/ablation.csv','scripts/training_runtime.py','scripts/report_next_session.py','configs/eval_answer_review.json','scripts/run_reading_session.py','scripts/report_reading_session.py','data/reading_zh_hans_v2/sft_train.jsonl','data/reading_zh_hans_v2/pref_train.jsonl','data/reading_zh_hans_v2/preference-review.csv','requirements.reading.txt','configs/reading_session.json'):
                self.assertIn('Post-Training-Algorithm-Experiment/'+name,names)
            self.assertIsNone(z.testzip())

    def test_plan_only_is_offline_and_defaults_to_full_session(self):
        p=subprocess.run([sys.executable,str(SCRIPTS/'run_next_session.py'),'--plan-only'],capture_output=True,text=True,encoding='utf-8',check=True)
        plan=json.loads(p.stdout);self.assertEqual(plan['task'],'full');self.assertFalse(plan['final_test_by_default'])
        self.assertEqual(plan['max_session_minutes'],90)

    def test_final_test_report_uses_explicit_current_evaluation(self):
        for split in ('validation','final-test'):
            folder=self.root/split;folder.mkdir()
            (folder/'summary.json').write_text(json.dumps({'split':split,'n':2,'models':{'base':{'em':0,'char_f1':0}}}))
        result=build_session_report(self.root,False,self.root/'final-test')
        self.assertEqual(result['generation']['split'],'final-test')


if __name__=='__main__':unittest.main()
