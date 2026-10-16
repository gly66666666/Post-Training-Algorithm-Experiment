"""Fast negative-path tests. No model download, torch, or network required."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from data_contracts import audit_splits, as_preference, digest, read_jsonl, validate_row, write_jsonl
from training_runtime import resolve_resume, write_json


def load_script(name):
    spec = importlib.util.spec_from_file_location("test_" + name, SCRIPTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluation = load_script("06_eval_mini")
preparation = load_script("00_prepare_mini_zh")


class DataContractsTest(unittest.TestCase):
    def test_all_rows_validated(self):
        good = {"id": "one", "messages": [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "答案"}]}
        bad = {"id": "two", "messages": [{"role": "assistant", "content": "错误顺序"}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            write_jsonl([good, bad], path)
            with self.assertRaisesRegex(ValueError, ":2"):
                read_jsonl(path, "sft")

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            write_jsonl([{"id": "x"}, {"id": "x"}], path)
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                read_jsonl(path)

    def test_preference_legacy_and_conversational(self):
        pair = {"prompt": "问题", "chosen": "答案甲", "rejected": "答案乙"}
        validate_row(pair, "preference")
        validate_row(as_preference(pair), "preference")

    def test_bad_preference_and_control_tokens(self):
        with self.assertRaisesRegex(ValueError, "identical"):
            validate_row({"prompt": "问题", "chosen": "Ａ", "rejected": "A"}, "preference")
        with self.assertRaisesRegex(ValueError, "control token"):
            validate_row({"prompt": "<|im_end|>", "chosen": "甲", "rejected": "乙"}, "preference")

    def test_same_context_across_splits_rejected(self):
        one = {"id": "q1", "group_id": "same-context", "prompt_hash": "p1"}
        two = {"id": "q2", "group_id": "same-context", "prompt_hash": "p2"}
        with self.assertRaisesRegex(ValueError, "Split leakage"):
            audit_splits({"train": [one], "test": [two]})

    def test_answer_swap_rejects_gold_alias(self):
        group = {"qas": [{"qid": "1", "answers": ["北京", "北京市"]}, {"qid": "2", "answers": ["北京市"]}]}
        self.assertIsNone(preparation.preference(group))

    def test_answer_swap_preserves_real_answers(self):
        qa = {"qid": "1", "answers": ["北京"]}
        other = {"qid": "2", "answers": ["上海"]}
        self.assertEqual(preparation.preference({"qas": [qa, other]}), (qa, other))


class ResumeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.manifest = {"stage": "sft", "data_sha256": "original", "template": "v1"}

    def checkpoint(self, step, complete=True):
        path = self.output / f"checkpoint-{step}"
        path.mkdir()
        for name in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
            (path / name).write_bytes(b"fixture-only")
        write_json(path / "trainer_state.json", {"global_step": step})
        write_json(path / "run_manifest.json", self.manifest)
        if not complete:
            (path / "optimizer.pt").unlink()
        return path

    def test_new_run(self):
        self.assertIsNone(resolve_resume(None, self.output, self.manifest))

    def test_same_contract_without_checkpoint_can_restart(self):
        write_json(self.output / "run_manifest.json", self.manifest)
        self.assertIsNone(resolve_resume(None, self.output, self.manifest))
        with self.assertRaisesRegex(ValueError, "different unfinished"):
            resolve_resume(None, self.output, {**self.manifest, "stage": "dpo"})

    def test_numeric_latest_and_explicit(self):
        self.checkpoint(2)
        latest = self.checkpoint(10)
        self.assertEqual(resolve_resume("latest", self.output, self.manifest), str(latest.resolve()))
        self.assertEqual(resolve_resume(str(latest), self.output, self.manifest), str(latest.resolve()))

    def test_incomplete_latest_not_silently_skipped(self):
        self.checkpoint(2)
        self.checkpoint(10, complete=False)
        with self.assertRaisesRegex(ValueError, "Incomplete checkpoint"):
            resolve_resume("latest", self.output, self.manifest)

    def test_manifest_changes_rejected(self):
        self.checkpoint(1)
        changed = {**self.manifest, "data_sha256": "changed"}
        with self.assertRaisesRegex(ValueError, "Resume contract changed"):
            resolve_resume("latest", self.output, changed)

    def test_fresh_run_cannot_clobber_checkpoint(self):
        self.checkpoint(1)
        with self.assertRaisesRegex(ValueError, "already contains"):
            resolve_resume(None, self.output, self.manifest)

    def test_interrupted_save_marker_rejected(self):
        path = self.checkpoint(1)
        (path / "checkpoint-is-incomplete.txt").touch()
        with self.assertRaisesRegex(ValueError, "Interrupted save"):
            resolve_resume("latest", self.output, self.manifest)

    def test_empty_optimizer_and_weight_files_rejected(self):
        folder = self.checkpoint(1)
        for name in ("optimizer.pt", "adapter_model.safetensors"):
            with self.subTest(name=name):
                original = (folder / name).read_bytes()
                (folder / name).write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "empty"):
                    resolve_resume("latest", self.output, self.manifest)
                (folder / name).write_bytes(original)

    def test_missing_or_unsafe_shards_rejected(self):
        folder = self.checkpoint(1)
        (folder / "adapter_model.safetensors").unlink()
        index = folder / "model.safetensors.index.json"
        for reference in ("missing.safetensors", "../elsewhere.safetensors", "..\\elsewhere.safetensors", "C:escape"):
            with self.subTest(reference=reference):
                write_json(index, {"weight_map": {"layer.weight": reference}})
                with self.assertRaises(ValueError):
                    resolve_resume("latest", self.output, self.manifest)
        (folder / "shard.safetensors").write_bytes(b"fixture")
        write_json(index, {"weight_map": {"layer.weight": "shard.safetensors"}})
        self.assertEqual(resolve_resume("latest", self.output, self.manifest), str(folder.resolve()))

    def test_empty_shard_index_and_boolean_step_rejected(self):
        folder = self.checkpoint(1)
        write_json(folder / "model.safetensors.index.json", {"weight_map": {}})
        with self.assertRaisesRegex(ValueError, "Invalid weight index"):
            resolve_resume("latest", self.output, self.manifest)
        (folder / "model.safetensors.index.json").unlink()
        write_json(folder / "trainer_state.json", {"global_step": True})
        with self.assertRaisesRegex(ValueError, "Invalid trainer global_step"):
            resolve_resume("latest", self.output, self.manifest)


class EvaluationTest(unittest.TestCase):
    def test_unicode_normalization(self):
        self.assertEqual(evaluation.answer_scores(" Ａ，Ｂ。 ", ["ab"]), {"em": 1.0, "char_f1": 1.0})

    def test_f1_counts_repeated_characters(self):
        self.assertAlmostEqual(evaluation.answer_scores("哈哈哈", ["哈哈"]) ["char_f1"], 0.8)

    def test_empty_generation_is_wrong(self):
        self.assertEqual(evaluation.answer_scores("", ["北京"]), {"em": 0.0, "char_f1": 0.0})

    def test_missing_duplicate_and_unknown_predictions(self):
        data = [{"id": "one", "group_id": "g1", "prompt_hash": "p1", "answers": ["北京"]}]
        pred = {"id": "one", "prompt_hash": "p1", "output": "北京"}
        for predictions in ([], [pred, pred], [{**pred, "id": "unknown"}], [{**pred, "prompt_hash": "wrong"}]):
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                evaluation.scored_rows(data, predictions)

    def test_oracle_and_wrong_predictions(self):
        data = [{"id": "one", "group_id": "g1", "prompt_hash": "p1", "answers": ["北京"]}]
        oracle = [{"id": "one", "prompt_hash": "p1", "output": "北京"}]
        report = evaluation.score_report(data, oracle, repetitions=100)
        self.assertEqual(report["em"], 100.0)
        self.assertEqual(report["em_ci95"], [100.0, 100.0])
        self.assertEqual(evaluation.scored_rows(data, [{**oracle[0], "output": "上海"}])[0]["em"], 0.0)


if __name__ == "__main__":
    unittest.main()
