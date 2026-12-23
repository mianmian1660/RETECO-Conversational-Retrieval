"""合成测试：百篇候选重排十组实验编排层的预算、锁、守卫与选择规则。

只使用临时目录与合成数组，不加载模型/不访问服务器。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import pipeline.top100_ranking as P
from common.joint import atomic_json, read_json


class TestTop100Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'run'
        self.root.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_busy_allocated_gpu_never_borrows_another_card(self):
        cards = [dict(index=i, uuid=str(i), memory_used_mib=0, utilization_gpu='0')
                 for i in range(4)]
        with patch.object(P, 'gpu_snapshot', return_value={'gpus': cards}):
            self.assertEqual(P._select_gpus({'gpus': [2, 3]})[0], [2, 3])
            cards[3]['memory_used_mib'] = 22000
            with self.assertRaises(RuntimeError):
                P._select_gpus({'gpus': [2, 3]})

    def test_dev_access_audit_distinguishes_shared_paths_and_missing_logs(self):
        audit = self.root / 'audit/input_access'
        audit.mkdir(parents=True)
        def verify():
            return P._whitelist_audit_input(self.root, {'domains': ['x', 'y']}, 'query_only')
        for domain in ('x', 'y'):
            prefix = P.task_key('dev-view', 'query_only', domain)
            atomic_json(audit / (prefix + '.summary.json'),
                        {'returncode': 0, 'opened_unique': 1, 'forbidden_count': 0})
            log = audit / (prefix + '.jsonl')
            log.write_text(json.dumps({'path': '/shared/model'}))
            if domain == 'x':
                self.assertEqual(verify()['status'], 'unverified')
        self.assertEqual(verify()['opened_unique_total'], 1)
        self.assertEqual(verify()['opened_per_task_sum'], 2)
        log.write_text('invalid')
        self.assertEqual(verify()['status'], 'unverified')
        log.unlink()
        self.assertEqual(verify()['status'], 'unverified')

    def test_deadline_not_reset_and_reserve(self):
        P._ensure_dirs(self.root)
        started = '2026-01-01T00:00:00+00:00'
        deadline = '2026-01-02T00:00:00+00:00'
        atomic_json(P._preflight_path(self.root), {
            'schema': 'top100-preflight-v1', 'started_utc': started,
            'deadline_utc': deadline, 'budget_hours': 24, 'reserve_hours': 2,
        })
        info = P.deadline_info(self.root)
        self.assertEqual(info['started_utc'], started)
        self.assertEqual(info['deadline_utc'], deadline)
        # 伪造已过期 preflight 检查拒绝
        expired = Path(self.tmp.name) / 'expired'
        P._ensure_dirs(expired)
        atomic_json(P._preflight_path(expired), {
            'schema': 'top100-preflight-v1',
            'started_utc': '2020-01-01T00:00:00+00:00',
            'deadline_utc': '2020-01-02T00:00:00+00:00',
            'budget_hours': 24, 'reserve_hours': 2,
        })
        with self.assertRaises(P.BudgetExceeded):
            P.check_deadline(expired, 'oof')

    def test_task_resume_checks_artifact_hash_and_signature(self):
        calls = {'n': 0}
        art = self.root / 'artifact.json'

        def func():
            calls['n'] += 1
            atomic_json(art, {'value': calls['n']})
            return {'artifact_paths': [art], 'method_id': 'm'}

        sig = P.fingerprint({'x': 1})
        s1 = P.run_task(self.root, 'k1', sig, func, resume=True)
        self.assertEqual(s1['status'], 'ok')
        self.assertEqual(calls['n'], 1)
        s2 = P.run_task(self.root, 'k1', sig, func, resume=True)
        self.assertEqual(s2['status'], 'skipped')
        self.assertEqual(calls['n'], 1)
        # 篡改产物必须重跑
        art.write_text('{"value": 999}', encoding='utf-8')
        s3 = P.run_task(self.root, 'k1', sig, func, resume=True)
        self.assertEqual(s3['status'], 'ok')
        self.assertEqual(calls['n'], 2)
        # 签名变化必须重跑
        s4 = P.run_task(self.root, 'k1', P.fingerprint({'x': 2}), func, resume=True)
        self.assertEqual(s4['status'], 'ok')
        self.assertEqual(calls['n'], 3)

    def test_guarded_exec_logs_and_rejects_forbidden(self):
        allowed = Path(self.tmp.name) / 'ok.txt'
        allowed.write_text('ok', encoding='utf-8')
        secret = self.root / 'secret' / 'labels_dev.txt'
        secret.parent.mkdir(parents=True)
        secret.write_text('secret', encoding='utf-8')
        good_script = Path(self.tmp.name) / 'good.py'
        good_script.write_text(
            f"open({str(allowed)!r}).read()\nprint('ok')\n", encoding='utf-8')
        bad_script = Path(self.tmp.name) / 'bad.py'
        bad_script.write_text(
            f"print(open({str(secret)!r}).read())\n", encoding='utf-8')
        config = P.DEFAULT_CONFIG
        base = [sys.executable, str(Path(__file__).resolve().parents[1] /
                                    'src/pipeline/top100_ranking.py'),
                '--config', str(config), '--root', str(self.root),
                '--stage', 'guarded-exec']
        log1 = self.root / 'audit/input_access/good.jsonl'
        r1 = subprocess.run(base + ['--target', str(good_script),
                                    '--access-log', str(log1), '--forbid',
                                    'secret', '--target-args'],
                            cwd=str(Path(__file__).resolve().parents[1]),
                            capture_output=True, text=True)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertTrue(log1.is_file())
        log2 = self.root / 'audit/input_access/bad.jsonl'
        r2 = subprocess.run(base + ['--target', str(bad_script),
                                    '--access-log', str(log2), '--forbid',
                                    'secret', '--target-args'],
                            cwd=str(Path(__file__).resolve().parents[1]),
                            capture_output=True, text=True)
        self.assertEqual(r2.returncode, 2)
        self.assertNotIn("secret", r2.stdout)
        self.assertTrue(log2.with_suffix('.summary.json').is_file())
        self.assertGreater(
            read_json(log2.with_suffix('.summary.json'))['forbidden_count'], 0)

    def test_select_rule_gate_and_tie_break(self):
        cfg = P.load_cfg()
        control = {'metrics': {'ndcg10': 0.500000, 'mrr100': 0.4, 'top1_hit': 0.3,
                               'recall100': 0.9, 'turns': 100}}
        names = [m['id'] for m in cfg['methods']]
        per_method = {P.CONTROL_ID: control}
        per_fold = {P.CONTROL_ID: {'fold_delta': {'0': 0.0}, 'positive_folds': 0}}
        complete = {P.CONTROL_ID: {}}
        cost = {}
        # 两个合格方法都接近最高 OOF（差 <= 0.001）：取前向更少者
        for i, m in enumerate(names):
            if m in ('first_hit', 'discount_pair', 'query_only', 'hard_negative'):
                complete[m] = {}
                ndcg = 0.5100 if m == 'first_hit' else (0.5095 if m == 'discount_pair'
                                                        else 0.45)
                per_method[m] = {'metrics': {'ndcg10': ndcg, 'mrr100': 0.4,
                                             'top1_hit': 0.3, 'recall100': 0.9,
                                             'turns': 100}}
                per_fold[m] = {'fold_delta': {'0': 0.01, '1': 0.01, '2': 0.01,
                                              '3': -0.001, '4': 0.0},
                               'positive_folds': 3}
                cost[m] = {
                    'new_forward_pairs_actual': 211300 if m == 'hard_negative'
                    else 0,
                    'inference_seconds': 100.0 if m == 'hard_negative' else 50.0,
                }
        out = P._select_method_fallback(cfg, complete,
                                        {m: 'missing' for m in names if m not in complete},
                                        per_method, per_fold, cost, {}, {})
        self.assertIn('first_hit', out['qualifying'])
        self.assertIn('discount_pair', out['qualifying'])
        self.assertEqual(out['selected_method'], 'discount_pair')
        # 无一过门槛 => None
        per_fold['discount_pair'] = {'fold_delta': {}, 'positive_folds': 2}
        per_fold['first_hit'] = {'fold_delta': {}, 'positive_folds': 2}
        out2 = P._select_method_fallback(cfg, complete, {}, per_method, per_fold,
                                         cost, {}, {})
        self.assertIsNone(out2['selected_method'])

    def test_dev_prediction_writer_fields_and_trec(self):
        cfg = P.load_cfg()
        n = 2
        base = {
            'topics': ['d_t1', 'd_t2'],
            'conversation': ['d', 'd'],
            'turn': [1, 2],
            'base_index': np.tile(np.arange(100, dtype=np.int64), (n, 1)),
            'doc_ids': np.asarray([[f'doc_{i}' for i in range(100)]] * n),
            'docs150': np.asarray([[f'doc_{i}' for i in range(150)]] * n),
            'base_score': np.random.default_rng(0).normal(size=(n, 100)).astype(np.float32),
            'baseline_hash': 'bh',
        }
        order = np.tile(np.arange(100, dtype=np.int64), (n, 1))
        order[:, :2] = order[:, :2][:, ::-1]
        composed = {
            'order_local': order,
            'order_pool': np.take_along_axis(base['base_index'], order, axis=1),
            'final_score': np.zeros((n, 100), dtype=np.float32),
            'movable_depth': np.full(n, 100, dtype=np.int32),
            'counts': {},
        }
        rec = P._write_dev_domain_predictions(self.root, cfg, 'm', 'dom',
                                              base, composed)
        d = np.load(rec['npz'], allow_pickle=False)
        for key in ('topics', 'conversation', 'turn', 'fold', 'base_index',
                    'doc_ids', 'base_score', 'final_score', 'order_local',
                    'order_pool', 'movable_depth'):
            self.assertIn(key, d.files)
        self.assertTrue((d['fold'] == -1).all())
        self.assertTrue(np.array_equal(d['order_pool'],
                                       np.take_along_axis(base['base_index'],
                                                          d['order_local'], axis=1)))
        lines = rec['trec'].read_text(encoding='utf-8').strip().splitlines()
        self.assertEqual(len(lines), 200)
        first = lines[0].split()
        self.assertEqual(first[0], 'd_t1')
        self.assertEqual(int(first[3]), 1)
        self.assertEqual(float(first[4]), 100.0)


if __name__ == '__main__':
    unittest.main()
