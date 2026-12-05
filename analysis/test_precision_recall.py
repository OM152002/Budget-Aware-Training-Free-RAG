"""Standard-library tests for the post-hoc precision/recall analysis."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from precision_recall import ROOT, calculate, counts, display, f1, jsonl, ratio, report, verify


class PrecisionRecallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.has_raw = calculate(ROOT)

    def test_counts_deduplicate_gold_not_slots(self):
        self.assertEqual(counts(['a', 'a', 'b'], ['a', 'a', 'c']), (1, 2, 2, 3))
        self.assertEqual(counts(['a'], []), (0, 1, 0, 0))
        self.assertEqual(f1(0, 0), 0)
        self.assertAlmostEqual(f1(0.5, 1), 2/3)
        with self.assertRaises(ValueError):
            counts([], ['a'])

    def test_all_six_main_conditions(self):
        for pop in ('TEST-1704', 'NEW-1654', 'SUB-300'):
            for comparison in ('max_budget', 'matched_M5_B4'):
                rs = display(self.rows, pop, 4, comparison)
                self.assertEqual([r['method'] for r in rs], [f'M{i}' for i in range(6)])
        for b in (1, 2, 4, 8):
            self.assertEqual(len(display(self.rows, 'SUB-300', b, 'max_budget')), 6)

    def test_metrics_and_random_seed_mean(self):
        for row in self.rows:
            for metric in ('micro_slot_precision', 'micro_recall', 'micro_slot_f1', 'macro_recall'):
                self.assertTrue(0 <= row[metric] <= 1)
            if row['random_seed'] != 'mean':
                self.assertAlmostEqual(row['micro_slot_precision'], ratio(row['true_positives'], row['retrieved_slots']))
                self.assertAlmostEqual(row['micro_recall'], ratio(row['true_positives'], row['gold_ids']))
            else:
                seeds = [r for r in self.rows if r['method'] == 'M3' and r['random_seed'] in (0, 1, 2)
                         and all(r[k] == row[k] for k in ('population', 'B', 'comparison'))]
                self.assertEqual(len(seeds), 3)
                for metric in ('micro_slot_precision', 'micro_recall', 'micro_slot_f1', 'macro_recall'):
                    self.assertAlmostEqual(row[metric], sum(r[metric] for r in seeds)/3)

    def test_seed_only_exact_from_public_ids(self):
        for r in self.rows:
            if r['method'] == 'M0':
                self.assertEqual(r['retrieved_slots'], 3*r['n'])
                self.assertAlmostEqual(r['micro_slot_precision'], r['macro_set_precision'])
                self.assertEqual(r['duplicate_slots'], 0)

    def test_heldout_independent_recall_check(self):
        info = {r['query_id']: r for r in jsonl(ROOT/'analysis/scores/question_info.jsonl')}
        base = ROOT/'baselines/runs/heldout50_baselines'
        summary = json.loads((base/'summary.json').read_text(encoding="utf-8"))
        groups = {}
        for r in jsonl(base/'runs.jsonl'):
            groups.setdefault((r['comparison'], r['policy']), []).append(r)
        slm = list(jsonl(ROOT/'adaptive_traversal/runs/heldout50_k3_m20_B4_v2/results.jsonl'))
        for comparison in ('max_budget', 'matched_expansion'):
            groups[(comparison, 'slm')] = slm
            groups[(comparison, 'seeds_only')] = [dict(r, retrieved_nodes=r['seed_nodes']) for r in slm]
        for (comparison, method), rs in groups.items():
            self.assertEqual(len({r['query_id'] for r in rs}), 50)
            cs = [counts(info[r['query_id']]['gold'], r['retrieved_nodes']) for r in rs]
            self.assertAlmostEqual(sum(ratio(c[0], c[1]) for c in cs)/50,
                                   summary[comparison][method]['id_recall'], places=4)
            self.assertTrue(all(c[2] == c[3] for c in cs))

    def test_optional_raw_mode_with_duplicate_retrieval(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            scores = root/'analysis/scores'
            scores.mkdir(parents=True)
            flags = {f'in_{p}': True for p in ('TEST-1704', 'NEW-1654', 'SUB-300')}
            info = dict(query_id='q', gold=['a','g'], n_gold=2, seeds=['a','b','c'], **flags)
            row = dict(query_id='q', method='M1', variant=None, B=2, comparison='max_budget', random_seed=None,
                       retrieved_nodes=['a','b','c','a','g'], expansions=2, id_recall=1.0)
            aggregate = dict(method='M1', variant=None, B=2, comparison='max_budget', random_seed=None,
                             population='TEST-1704', n=1, id_recall=1.0, id_seed_recall=0.5,
                             new_gold_total=1, expansions_mean=2)
            payloads = {'question_info.jsonl': json.dumps(info)+'\n', 'aggregates.json': json.dumps([aggregate]),
                        'per_question.jsonl': json.dumps(row)+'\n'}
            for name, payload in payloads.items():
                (scores/name).write_text(payload)
            manifest = {'populations': {p: 1 for p in ('TEST-1704', 'NEW-1654', 'SUB-300')},
                        'outputs_sha256': {name: hashlib.sha256((scores/name).read_bytes()).hexdigest() for name in payloads}}
            (scores/'scoring_manifest.json').write_text(json.dumps(manifest))
            rs, raw = calculate(root)
            self.assertTrue(raw)
            self.assertEqual(rs[0]['duplicate_slots'], 1)
            self.assertAlmostEqual(rs[0]['micro_slot_precision'], 0.4)
            self.assertAlmostEqual(rs[0]['micro_set_precision'], 0.5)
            self.assertAlmostEqual(rs[0]['macro_set_precision'], 0.5)
            (scores/'per_question.jsonl').unlink()
            rs, raw = calculate(root)
            self.assertFalse(raw)
            self.assertIsNone(rs[0]['macro_set_precision'])
            self.assertAlmostEqual(rs[0]['micro_slot_precision'], 0.4)
            (scores/'aggregates.json').write_text('[]')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                calculate(root)

    def test_manifest_verification_accepts_windows_line_endings(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "scores.jsonl"
            original = b'{"a": 1}\n{"a": 2}\n'
            manifest = {"outputs_sha256": {path.name: hashlib.sha256(original).hexdigest()}}
            path.write_bytes(original)
            verify(path, manifest)
            path.write_bytes(original.replace(b"\n", b"\r\n"))
            verify(path, manifest)
            path.write_bytes(b'{"a": 3}\r\n')
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify(path, manifest)

    def test_report_is_reproducible(self):
        self.assertEqual(report(self.rows, self.has_raw), (ROOT/'PRECISION_RECALL.md').read_text(encoding="utf-8"))
        with (ROOT/'analysis/precision_recall/results.csv').open(newline='') as f:
            self.assertEqual(len(list(csv.DictReader(f))), len(self.rows))


if __name__ == '__main__':
    unittest.main()
