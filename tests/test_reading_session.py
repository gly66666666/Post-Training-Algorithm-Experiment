"""Meaningful guards for source isolation, preference review and new cloud commands."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from data_contracts import audit_splits,digest
from prepare_reading_zh import POLICY,PLAN,audit,review_pair,source_groups,remap_span,make_converter,visible_texts,simplified_fixed_point
from run_reading_session import backups,evaluation_plan,train_job,validate_reading_plan
from report_reading_session import source_scores,script_compliance


class ReadingTests(unittest.TestCase):
    def test_frozen_expanded_dataset_and_sources(self):
        result=audit(ROOT/'data/reading_zh_hans_v2')
        self.assertEqual(result['counts']['records'],5632)
        self.assertEqual(result['files']['sft_train.jsonl']['by_source'],{'cmrc2018':1024,'drcd':2048})
        self.assertEqual(result['files']['pref_train.jsonl']['rows'],1536)
        self.assertFalse(result['human_preference_approval'])

    def test_t2s_multi_pass_and_nonconvergence_guard(self):
        convert=lambda s:s.replace('甲乙','丙').replace('丁','甲')
        self.assertEqual(simplified_fixed_point('丁乙',convert),'丙')
        with self.assertRaisesRegex(ValueError,'did not converge'):
            simplified_fixed_point('甲',lambda s:'甲' if s=='乙' else '乙')

    def test_span_remapping_handles_length_change_and_repeated_answers(self):
        convert=lambda t:t.replace('甲乙','甲').replace('灣','湾')
        self.assertEqual(remap_span('甲乙灣灣','灣',3,convert),('湾',2))
        with self.assertRaisesRegex(ValueError,'Original answer span'):
            remap_span('甲乙灣灣','灣',0,convert)

    def test_conversion_across_answer_boundary_is_rejected(self):
        convert=lambda t:t.replace('甲乙','丙')
        with self.assertRaisesRegex(ValueError,'crosses answer boundary'):
            remap_span('甲乙丁','乙',1,convert)

    def test_every_active_field_and_review_csv_is_simplified(self):
        try:make_converter()
        except ImportError:self.skipTest('Optional pinned OpenCC; CI and preparation install it')
        result=audit(ROOT/'data/reading_zh_hans_v2',verify_script=True)
        self.assertTrue(result['full_simplified_script_verification'])
        self.assertEqual(result['counts']['simplified_review_fields_verified'],1664*5)

    def test_source_conversion_updates_context_question_all_answers_and_provenance(self):
        from collections import Counter
        convert=lambda s:s.replace('甲乙','甲').replace('臺灣','台湾').replace('哪裡','哪里')
        context='甲乙臺灣台湾'+'中文材料'*30
        value={'data':[{'title':'source','paragraphs':[{'context':context,'qas':[
            {'id':'converted','question':'臺灣在哪裡？','answers':[{'text':'臺灣','answer_start':2},{'text':'台湾','answer_start':4}]}]}]}]}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'source.json';path.write_text(json.dumps(value),encoding='utf-8')
            group=next(iter(source_groups(path,'drcd','train',lambda s:convert(s),Counter(),convert).values()))
            qa=group['qas'][0]
            self.assertEqual(qa['question'],'台湾在哪里？');self.assertEqual(qa['answers'],['台湾'])
            self.assertEqual(qa['starts'],[1]);self.assertEqual(qa['source_starts'],[2])
            self.assertEqual(group['context'][1:3],'台湾');self.assertEqual(group['source_context_sha256'],digest(context))

    def test_legacy_data_plan_is_rejected(self):
        plan=json.loads((ROOT/'configs/reading_session.json').read_text(encoding='utf-8'));plan['data_dir']='data/reading_zh_v1'
        with self.assertRaisesRegex(ValueError,'version'):validate_reading_plan(plan)

    def test_tw2s_converts_taiwan_word_forms_and_preserves_proper_words(self):
        try:convert=make_converter()
        except ImportError:self.skipTest('Optional pinned OpenCC; CI installs it')
        self.assertEqual(convert('有著關係，沿著河流，隨著發展，看著他。'), '有着关系，沿着河流，随着发展，看着他。')
        self.assertEqual(convert('著名作家、著作、名著、乾隆、乾坤、乾燥。'), '著名作家、著作、名著、乾隆、乾坤、干燥。')
        self.assertEqual(convert('臺灣的計程車、軟體和滑鼠。'), '台湾的计程车、软体和滑鼠。')

    def test_output_script_check_does_not_rewrite_predictions(self):
        data=[{'id':'a','source_name':'drcd'},{'id':'b','source_name':'drcd'}]
        predictions=[{'id':'a','output':'臺灣'},{'id':'b','output':'台湾'}]
        convert=lambda x:x.replace('臺灣','台湾')
        result=script_compliance(data,predictions,convert)['drcd']
        self.assertEqual(result['non_simplified_outputs'],1)
        self.assertEqual(result['simplified_output_rate_percent'],50)
        self.assertEqual(predictions[0]['output'],'臺灣')

    def test_alias_plural_length_and_type_negatives_rejected(self):
        self.assertIn('gold_alias_overlap',review_pair('何处建造？','何处维修？',['北京','北京市'],'北京市'))
        self.assertIn('ambiguous_plural_question',review_pair('包括哪些城市？','首都是哪里？',['北京'],'上海'))
        self.assertIn('length_imbalance',review_pair('首都位于何处？','城市原名为何？',['北京'],'中华人民共和国'))
        self.assertIn('answer_type_shortcut',review_pair('成立时间为何？','总部在哪里？',['1992年'],'上海'))
        self.assertIn('similar_questions',review_pair('最早在哪座城市建造？','最早在哪座城市建造？',['北京'],'上海'))

    def test_expanded_split_leakage_rejected_across_sources(self):
        a={'id':'cmrc-1','group_id':'folded-paragraph','prompt_hash':'a'}
        b={'id':'drcd-2','group_id':'folded-paragraph','prompt_hash':'b'}
        with self.assertRaisesRegex(ValueError,'Split leakage'):audit_splits({'train':[a],'test':[b]})

    def test_source_parser_requires_exact_answer_start(self):
        context='中文材料'*30
        value={'data':[{'title':'x','paragraphs':[{'context':context,'qas':[
            {'id':'good','question':'这是什么材料？','answers':[{'text':'中文','answer_start':0}]},
            {'id':'bad','question':'这是什么材料？','answers':[{'text':'中文','answer_start':1}]}]}]}]}
        from collections import Counter
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'source.json';path.write_text(json.dumps(value),encoding='utf-8')
            groups=source_groups(path,'drcd','train',lambda x:x,Counter())
            self.assertEqual([q['qid'] for g in groups.values() for q in g['qas']],['good'])

    def test_final_test_requires_explicit_selection_and_uses_512_set(self):
        plan=json.loads((ROOT/'configs/reading_session.json').read_text(encoding='utf-8'));validate_reading_plan(plan)
        normal=evaluation_plan(plan,ROOT/'outputs/example')
        final=evaluation_plan(plan,ROOT/'outputs/example',True)
        self.assertEqual(normal['split'],'validation');self.assertEqual(final['split'],'test')
        self.assertTrue(normal['data'].endswith('/eval_validation.jsonl'))
        self.assertTrue(final['data'].endswith('/eval_test.jsonl'))
        self.assertEqual(len(normal['models']),5)
        for row in normal['models'][1:]:self.assertIn('/training/',row['model'].replace('\\','/'))

    def test_wrong_manifest_rejected_before_setup(self):
        plan=json.loads((ROOT/'configs/reading_session.json').read_text(encoding='utf-8'));plan['data_manifest_sha256']='wrong'
        with self.assertRaisesRegex(ValueError,'manifest changed'):validate_reading_plan(plan)

    def test_observed_train_arguments_and_resume_checkpoint(self):
        class Runner:
            def __init__(self):self.calls=[];self.summary={'stages':{}}
            def step(self,name,command):self.calls.append((name,command))
            def save(self):pass
        runner=Runner();out=ROOT/'outputs/fixture';checkpoint=str(out/'training/sft/checkpoint-2')
        states=[{'status':'fresh'},{'status':'paused','global_step':2,'checkpoint':checkpoint},
            {'status':'complete','checkpoint':str(out/'training/sft/checkpoint-384')}]
        with patch('run_reading_session.inspect_stage',side_effect=states),patch('run_reading_session.disk_check'):
            train_job({'name':'sft','stage':'sft','steps':384,'resume_smoke':True},out,'python',runner,0)
        observed=[cmd for name,cmd in runner.calls if name in ('sft-stop-at-2','sft-train')]
        self.assertEqual(len(observed),2)
        self.assertEqual(observed[0][observed[0].index('--')+1],'--config')
        self.assertNotIn('scripts/01_sft.py',observed[0])
        self.assertIn('--resume_from_checkpoint',observed[1]);self.assertIn(checkpoint,observed[1])

    def test_separate_source_metrics_do_not_hide_traditional_error(self):
        data=[{'id':'a','group_id':'a','prompt_hash':'pa','source_name':'cmrc2018','answers':['北京']},
              {'id':'b','group_id':'b','prompt_hash':'pb','source_name':'drcd','answers':['台湾']}]
        predictions=[{'id':'a','prompt_hash':'pa','output':'北京','finish_reason':'stop'},
                     {'id':'b','prompt_hash':'pb','output':'臺灣','finish_reason':'stop'}]
        native=source_scores(data,predictions,bootstrap=20)
        folded=source_scores(data,predictions,bootstrap=20,convert=lambda x:x.replace('臺','台').replace('灣','湾'))
        self.assertEqual(native['cmrc2018']['em'],100);self.assertEqual(native['drcd']['em'],0)
        self.assertEqual(folded['drcd']['em'],100)
        self.assertEqual(data[1]['answers'],['台湾']);self.assertEqual(predictions[1]['output'],'臺灣')

    def test_full_backup_keeps_dpo_state_and_necessary_sft_reference(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'project';out=root/'outputs/reading-session'
            for name,value in [('training/sft/merged/model.safetensors',b'sft'),
                ('training/dpo/checkpoint-4/optimizer.pt',b'optimizer'),('configs/plan.json',b'{}')]:
                path=out/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(value)
            (out/'summary.json').write_text('{}')
            data=root/'data/reading_zh_hans_v2';data.mkdir(parents=True);(data/'manifest.json').write_text('{}')
            with patch('run_reading_session.ROOT',root):receipt=backups(out,'full','test')
            with zipfile.ZipFile(receipt['models']) as archive:
                self.assertIn('outputs/reading-session/training/sft/merged/model.safetensors',archive.namelist())
                self.assertIn('outputs/reading-session/training/dpo/checkpoint-4/optimizer.pt',archive.namelist())
                self.assertIn('data/reading_zh_hans_v2/manifest.json',archive.namelist())
                self.assertIsNone(archive.testzip())
            with zipfile.ZipFile(receipt['results']) as archive:
                self.assertFalse(any(n.endswith(('.safetensors','.pt')) for n in archive.namelist()))


if __name__=='__main__':unittest.main()
