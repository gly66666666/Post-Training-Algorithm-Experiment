"""Failure gates must prevent expensive actions; raw EOS and gold equality are independent."""
import copy
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from diagnose_reading import collision_report
from quality_contracts import balanced,parity_report,prepare_samples,quality_gate
from run_quality_session import branch_flow,description,validate_plan
from report_reading_session import training_context_note


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.data=[{'id':'a','group_id':'g','prompt_hash':'p','answers':['abc']}]
        self.pred=[{'id':'a','prompt_hash':'p','output':'abc','generated_token_ids':[5,151645],
            'output_tokens':2,'token_limit':64,'finish_reason':'stop','eos_probabilities':[.2,.9]}]
        self.policy={'min_nonempty_rate':1.,'min_natural_stop_rate':.95,'min_em_percent':90.,'max_mean_repetition':.2}

    def test_correct_natural_stop_passes(self):
        self.assertTrue(quality_gate(self.data,self.pred,self.policy)['passed'])

    def test_repeated_gold_prefix_is_not_accuracy(self):
        self.pred[0]['output']='abc'*20
        gate=quality_gate(self.data,self.pred,self.policy)
        self.assertFalse(gate['passed']);self.assertEqual(gate['metrics']['em_percent'],0.)

    def test_correct_but_length_limited_fails_stop(self):
        self.pred[0].update(generated_token_ids=[5,6],finish_reason='length')
        self.assertFalse(quality_gate(self.data,self.pred,self.policy)['passed'])

    def test_forged_stop_reason_rejected(self):
        self.pred[0]['generated_token_ids']=[5,6]
        with self.assertRaises(ValueError):quality_gate(self.data,self.pred,self.policy)

    def test_empty_answer_cannot_pass_on_eos_alone(self):
        self.pred[0]['output']=''
        self.assertFalse(quality_gate(self.data,self.pred,self.policy)['passed'])

    def test_hidden_reserved_token_cannot_pass_decoded_gold(self):
        self.pred[0].update(generated_token_ids=[5,151663,151645],output_tokens=3)
        self.assertFalse(quality_gate(self.data,self.pred,self.policy)['passed'])

    def test_missing_duplicate_wrong_prompt_rejected(self):
        for predictions in ([],self.pred*2,[{**self.pred[0],'prompt_hash':'wrong'}]):
            with self.assertRaises(ValueError):quality_gate(self.data,predictions,self.policy)

    def test_micro_failure_never_calls_full_training(self):
        calls=[]
        def action(name,passed=True):
            def run():calls.append(name);return {'passed':passed}
            return run
        self.assertEqual(branch_flow(action('micro',False),action('sft'),action('dpo'),action('eval')),'micro_quality_failed')
        self.assertEqual(calls,['micro'])

    def test_sft_failure_skips_dpo_and_eval(self):
        calls=[]
        def action(name,passed=True):
            def run():calls.append(name);return {'passed':passed}
            return run
        self.assertEqual(branch_flow(action('micro'),action('sft',False),action('dpo'),action('eval')),'sft_quality_failed')
        self.assertEqual(calls,['micro','sft'])

    def test_all_pass_runs_controls_and_evaluation(self):
        calls=[]
        def action(name):
            def run():calls.append(name);return {'passed':True}
            return run
        self.assertEqual(branch_flow(*(action(n) for n in ['micro','sft','dpo','eval'])),'completed')
        self.assertEqual(calls,['micro','sft','dpo','eval'])

    def test_exact_tie_bound_not_near_tie_bound(self):
        row=struct.pack('<HH',0x3f80,0x4000);near=struct.pack('<HH',0x3f81,0x4000)
        result=collision_report({2:row,3:row,4:near},2)
        self.assertEqual(result['exact_equal_rows'],2);self.assertEqual(result['max_softmax_probability_from_exact_ties'],.5)

    def test_parity_detects_wrong_model(self):
        self.assertTrue(parity_report(self.pred,self.pred)['passed'])
        other=copy.deepcopy(self.pred);other[0]['generated_token_ids']=[0,151645]
        self.assertFalse(parity_report(self.pred,other)['passed'])

    def test_samples_balanced_disjoint_frozen_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=prepare_samples(tmp);b=prepare_samples(tmp);self.assertEqual(a,b)
            self.assertEqual(a['by_source'],{'cmrc2018':16,'drcd':16});self.assertFalse(a['final_test_read'])
            self.assertEqual(len(list(Path(tmp).glob('*.jsonl'))),3)

    def test_plan_is_bounded_and_contains_failure_branches(self):
        p=validate_plan(json.loads((ROOT/'configs/quality_session.json').read_text(encoding='utf8')))
        self.assertFalse(description(p)['final_512_questions_used'])
        p['sample_count']=256
        with self.assertRaises(ValueError):validate_plan(p)

    def test_repair_report_distinguishes_historical_dpo_start(self):
        note=training_context_note({'experiment_context':'eos_repair'})
        self.assertIn('old-dpo',note);self.assertIn('并非',note);self.assertIn('原模型 ZIP',note)


if __name__=='__main__':unittest.main()
