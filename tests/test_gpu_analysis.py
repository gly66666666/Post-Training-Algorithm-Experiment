"""Check report accounting without importing plotting or training dependencies."""
import importlib.util
import math
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location("gpu_analysis",Path(__file__).resolve().parents[1]/"scripts/analyze_gpu_pilot.py")
analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)


class GpuAnalysisTests(unittest.TestCase):
    def test_same_step_train_and_eval_remain_separate(self):
        train,evaluation=analysis.split_history([{"step":8,"loss":1.2},{"step":8,"eval_loss":2.8},{"step":8,"loss":1.2}])
        self.assertEqual(len(train),1);self.assertEqual(len(evaluation),1)

    def test_conflicting_or_nonfinite_steps_are_rejected(self):
        with self.assertRaises(ValueError):analysis.split_history([{"step":1,"loss":1.},{"step":1,"loss":2.}])
        with self.assertRaises(ValueError):analysis.split_history([{"step":1,"loss":math.nan}])

    def test_resume_scalar_reconstructs_full_step_mean(self):
        result=analysis.resume_accounting({"train_loss":2.,"train_runtime":3.},{"train_loss":14./16,"train_runtime":10.},16,2)
        self.assertAlmostEqual(result["resumed_segment_step_mean"],1.)
        self.assertAlmostEqual(result["reconstructed_full_step_mean"],18./16)
        self.assertEqual(result["trainer_runtime_seconds"],13.)

    def test_small_preference_sample_has_wide_interval(self):
        lo,hi=analysis.wilson_interval(9,16)
        self.assertLess(lo,.5);self.assertGreater(hi,.5)
        self.assertGreater(hi-lo,.4)

    def test_invalid_binomial_and_resume_ranges_are_rejected(self):
        with self.assertRaises(ValueError):analysis.wilson_interval(17,16)
        with self.assertRaises(ValueError):analysis.resume_accounting({}, {},16,16)


if __name__=="__main__":unittest.main()
