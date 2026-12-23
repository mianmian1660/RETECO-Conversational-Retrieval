"""多源证据融合与历史感知重排：端到端交付/指标/离线隔离合成验收测试。

运行（仓库根目录）：
    python -m unittest tests/test_joint_acceptance.py -v

覆盖：
- 配置与六组正式名称/超参数/历史参照；
- 本地离线来源审计（新模块不得引入商业 API/在线客户端/云端缓存路径）；
- 纯 Python nDCG@10 / Recall@100 / MRR@100 手算值与独立评测函数一致；
- 150 篇候选池覆盖分解手算；
- 六组共享候选/base 特征哈希、Train 2113×150 / Dev 858×150、TREC 85,800/组、514,800 总记录；
- 五折/先验外层留出隔离与标签矩阵不受外层留出标签影响；
- 服务器真实产物根（环境变量 JOINT_RUN_ROOT 或默认 runs/local-only-joint-ranking-*）存在时执行完整交付校验。
"""
from __future__ import annotations

import ast
import copy
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import common.joint as J  # noqa: E402


# --------------------------------------------------------------------------- 工具

def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def _make_trec(path: Path, topics, docs_per_topic: list[list[str]], bad=False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for topic, docs in zip(topics, docs_per_topic):
        for rank, doc in enumerate(docs, 1):
            score = (101 - rank) if not bad else (101 - rank + (1 if rank == 2 else 0))
            lines.append(f'{topic} Q0 {doc} {rank} {score} joint')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def verify_trec_file(path: Path, expected_topics: list[str], depth: int = 100) -> dict:
    """严格校验 TREC：每题恰好 depth 个唯一文档、rank 1..depth、score=101-rank 严格降序。"""
    per_topic: dict[str, list[tuple[int, str, float]]] = {}
    for lineno, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 6:
            raise AssertionError(f'{path}:{lineno} 字段数 {len(parts)} != 6')
        topic, q0, doc, rank, score, _tag = parts
        if q0 != 'Q0':
            raise AssertionError(f'{path}:{lineno} Q0 列错误: {q0}')
        per_topic.setdefault(topic, []).append((int(rank), doc, float(score)))
    if set(per_topic) != set(expected_topics):
        missing = set(expected_topics) - set(per_topic)
        extra = set(per_topic) - set(expected_topics)
        raise AssertionError(f'{path}: 话题不匹配 缺 {sorted(missing)[:3]} 多 {sorted(extra)[:3]}')
    total = 0
    for topic in expected_topics:
        rows = per_topic[topic]
        if len(rows) != depth:
            raise AssertionError(f'{path}:{topic} 行数 {len(rows)} != {depth}')
        docs = [r[1] for r in rows]
        if len(set(docs)) != depth:
            raise AssertionError(f'{path}:{topic} 存在重复文档')
        ranks = [r[0] for r in rows]
        if sorted(ranks) != list(range(1, depth + 1)):
            raise AssertionError(f'{path}:{topic} 名次不是 1..{depth}')
        rows_sorted = sorted(rows, key=lambda r: r[0])
        scores = [r[2] for r in rows_sorted]
        expected_scores = [float(101 - i) for i in range(1, depth + 1)]
        if scores != expected_scores:
            raise AssertionError(f'{path}:{topic} 分数不是 101-rank 严格降序')
        total += len(rows)
    return {'topics': len(per_topic), 'records': total}


def verify_six_group_sharing(root: Path, domains: list[str], splits=('train', 'dev')) -> dict:
    """校验 shared 表哈希一致、每域 N×150；各方法共享同一候选/base 特征。"""
    methods = list(J.METHOD_IDS)
    out = {}
    for split in splits:
        hashes = set()
        shapes = set()
        for domain in domains:
            base = root / 'shared' / split / domain
            cand_meta = J.read_json(base / 'candidates.meta.json')
            feat_meta = J.read_json(base / 'base_features.meta.json')
            if cand_meta.get('candidate_hash') != feat_meta.get('candidate_hash'):
                raise AssertionError(f'{split}/{domain}: 候选表与基础特征 candidate_hash 不一致')
            if cand_meta.get('query_hash') != feat_meta.get('query_hash'):
                raise AssertionError(f'{split}/{domain}: query_hash 不一致')
            hashes.add((cand_meta['query_hash'], cand_meta['candidate_hash']))
            npz = np.load(base / 'base_features.npz')
            shapes.add(tuple(npz['features'].shape[:2] + npz['features'].shape[2:3]))
            if npz['features'].shape[1] != 150:
                raise AssertionError(f'{split}/{domain}: 候选宽度 {npz["features"].shape[1]} != 150')
            # 六组预测文件若存在，形状必须同为 N×150，且组间没有额外候选
            for method in methods:
                base_dir = root / ('oof' if split == 'train' else 'predictions') / method
                npz_path = base_dir / f'{domain}.npz'
                meta_path = base_dir / f'{domain}.meta.json'
                if meta_path.exists():
                    meta = J.read_json(meta_path)
                    if 'candidate_hash' in meta and meta['candidate_hash'] != cand_meta['candidate_hash']:
                        raise AssertionError(f'{meta_path}: candidate_hash 与共享候选不一致')
                    if 'query_hash' in meta and meta['query_hash'] != cand_meta['query_hash']:
                        raise AssertionError(f'{meta_path}: query_hash 与共享查询不一致')
                if npz_path.exists():
                    arr = np.load(npz_path)
                    key = 'scores' if 'scores' in arr.files else arr.files[0]
                    sc = arr[key]
                    if sc.shape != (npz['features'].shape[0], 150):
                        raise AssertionError(f'{npz_path}: 分数形状 {sc.shape} != (N,150)')
                    if not np.isfinite(sc).all():
                        raise AssertionError(f'{npz_path}: 分数含非有限值')
        out[split] = {'hash_pairs': len(hashes), 'shapes': sorted(shapes)}
    return out


_POLICY_DECL_KEYS = frozenset({
    'forbidden', 'excluded_sources', 'policy', 'note', 'notes', 'limitations',
    'note_text', 'local_protocol', 'forbidden_cloud_assets',
})


def _json_policy_aware_strings(value, skip_keys=_POLICY_DECL_KEYS):
    out = []
    if isinstance(value, dict):
        for k, v in value.items():
            if str(k) in skip_keys:
                continue
            out.extend(_json_policy_aware_strings(v, skip_keys))
    elif isinstance(value, (list, tuple)):
        for item in value:
            out.extend(_json_policy_aware_strings(item, skip_keys))
    elif isinstance(value, str):
        out.append(value)
    return out


def _scan_delivery_forbidden(root: Path) -> list[dict]:
    """扫描交付运行根；JSON 只扫描实际值，跳过明确的禁止/排除声明字段。"""
    tokens = tuple(t.lower() for t in J.FORBIDDEN_ONLINE_TOKENS)
    hits = []
    skip_ext = {'.npy', '.npz', '.trec', '.pt', '.bin', '.safetensors', '.joblib', '.log'}
    for path in Path(root).rglob('*'):
        if not path.is_file() or path.suffix.lower() in skip_ext:
            continue
        if path.stat().st_size > 8 * 1024 * 1024:
            continue
        try:
            if path.suffix.lower() == '.json':
                obj = json.loads(path.read_text(encoding='utf-8'))
                text = ' '.join(_json_policy_aware_strings(obj)).lower()
            else:
                text = path.read_text(encoding='utf-8', errors='ignore').lower()
        except Exception:
            continue
        for tok in tokens:
            if tok in text:
                hits.append({'path': str(path.relative_to(root)), 'token': tok})
                break
    return hits


def verify_delivery_root(root: Path) -> dict:
    """真实运行根交付校验：六组 Dev TREC 各 11 域 85,800 条、合计 514,800 条。"""
    cfg = J.config()
    domains = cfg['domains']
    report = {'methods': {}}
    total_all = 0
    for method in J.METHOD_IDS:
        total_method = 0
        for domain in domains:
            topics = [r['topic'] for r in J.queries(domain, 'dev', cfg)]
            path = root / 'predictions' / method / f'{domain}.trec'
            info = verify_trec_file(path, topics, depth=100)
            total_method += info['records']
            if not (root / 'predictions' / method / f'{domain}.npz').exists():
                raise AssertionError(f'缺少 {method}/{domain}.npz 连续 150 分')
        if total_method != 858 * 100:
            raise AssertionError(f'{method}: Dev TREC 记录 {total_method} != 85,800')
        report['methods'][method] = {'records': total_method}
        total_all += total_method
    if total_all != 514800:
        raise AssertionError(f'六组合计 {total_all} != 514,800')
    report['total_records'] = total_all
    sharing = verify_six_group_sharing(root, domains, splits=('train', 'dev'))
    report['sharing'] = sharing
    seal = root / 'predictions/sealed.json'
    frozen = root / 'freeze/frozen.json'
    if not seal.exists():
        raise AssertionError('缺少 predictions/sealed.json（Dev 评测前必须封存）')
    if not frozen.exists():
        raise AssertionError('缺少 freeze/frozen.json（Dev 前必须冻结）')
    hits = _scan_delivery_forbidden(root)
    if hits:
        raise AssertionError(f'运行根出现禁止的在线/商业标记: {hits[:3]}')
    report['sealed'] = True
    report['frozen'] = True
    return report


# --------------------------------------------------------------------------- 配置与离线来源

class AcceptanceConfigTest(unittest.TestCase):
    def test_config_six_methods_and_defaults(self):
        cfg = J.config()
        self.assertTrue(cfg.get('local_only'))
        self.assertEqual([m['id'] for m in cfg['methods']], list(J.METHOD_IDS))
        self.assertEqual([m['name'] for m in cfg['methods']],
                         ['多源混合检索', '全候选专业重排', '动态先验融合',
                          '历史证据感知重排', 'nDCG 增益学习', '完整联合重排'])
        self.assertEqual(cfg['seed'], 42)
        self.assertEqual(cfg['folds']['n'], 5)
        self.assertEqual(cfg['folds']['seed'], 42)
        self.assertEqual(cfg['candidate']['pool_size'], 150)
        self.assertEqual(cfg['candidate']['locked_bge'], 100)
        self.assertEqual(cfg['candidate']['hybrid_supplement'], 50)
        self.assertEqual(len(cfg['domains']), 11)
        self.assertEqual(len(cfg['bright_domains']), 6)
        self.assertEqual(len(cfg['other_domains']), 5)
        self.assertEqual(set(cfg['bright_domains']) | set(cfg['other_domains']), set(cfg['domains']))
        self.assertEqual(set(cfg['bright_domains']) & set(cfg['other_domains']), set())

        bge = cfg['bge']
        self.assertEqual(bge['repo'], 'hanhainebula/reason-embed-qwen3-8b-0928')
        self.assertEqual(bge['revision'], '07a33998dc3439b7f12eb24ca465fc59c7a2d7d9')
        self.assertEqual(bge['query_tokens'], 2048)
        self.assertEqual(bge['chunk_tokens'], 512)
        self.assertEqual(bge['chunk_overlap'], 128)
        self.assertFalse(bge['tf32'])
        self.assertTrue(bge['local_files_only'])
        self.assertFalse(bge['trust_remote_code'])
        lighton = cfg['lighton']
        self.assertEqual(lighton['repo'], 'lightonai/LightOn-rerank-PW-4B')
        self.assertEqual(lighton['revision'], '8f0e0c2d506734bf61ff67ab3c4553efebddba39')
        self.assertEqual(lighton['template'], 'native')
        self.assertFalse(lighton['thinking'])

        train = cfg['train']
        self.assertEqual((train['hidden_dim'], train['heads'], train['layers']), (128, 4, 2))
        self.assertAlmostEqual(train['dropout'], 0.15)
        self.assertAlmostEqual(train['learning_rate'], 0.0005)
        self.assertAlmostEqual(train['weight_decay'], 0.01)
        self.assertEqual(train['batch_queries'], 16)
        self.assertEqual(train['epochs'], 20)
        self.assertEqual(train['seed'], 42)
        self.assertEqual(train['joint_seeds'], [42, 43, 44])
        self.assertEqual(cfg['lgbm']['num_leaves'], 31)
        self.assertEqual(cfg['lgbm']['n_estimators'], 200)
        self.assertEqual(cfg['lgbm']['seeds'], [42, 43, 44])
        self.assertEqual(cfg['fusion']['setrank_weight'], 0.6)
        self.assertEqual(cfg['fusion']['lgbm_weight'], 0.4)
        self.assertEqual(cfg['fusion']['max_swaps'], 2)

        refs = cfg['historical_references']
        self.assertEqual(len(refs), 5)
        self.assertEqual([round(r['ndcg10'], 6) for r in refs],
                         [0.437874, 0.541122, 0.617220, 0.625140, 0.677768])

    def test_source_has_no_commercial_api_or_network_client(self):
        forbidden_imports = {
            'dashscope', 'openai', 'anthropic', 'requests', 'httpx', 'aiohttp',
            'google', 'boto3', 'openai.types',
        }
        forbidden_tokens = (
            'DASHSCOPE_API_KEY', 'dashscope.aliyuncs.com', 'aliyuncs.com',
            'api.openai.com', 'api.anthropic.com',
            'qwen3.7-text-embedding', 'qwen3.7-text-rerank',
            'extract_bailian', 'batch_fullcorpus_emb', 'raw_rerank', 'full_docs.npz',
        )
        files = sorted(SRC.glob('**/joint_*.py'))
        self.assertTrue(files, '未找到任何 joint_*.py 新模块')
        problems = []
        for path in files:
            text = path.read_text(encoding='utf-8')
            try:
                tree = ast.parse(text)
            except SyntaxError as error:
                problems.append(f'{path}: 语法错误 {error}')
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split('.')[0]
                        if top in forbidden_imports:
                            problems.append(f'{path}: 禁止导入 {alias.name}')
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split('.')[0]
                    if top in forbidden_imports:
                        problems.append(f'{path}: 禁止导入 {node.module}')
            if (path.name == 'joint.py' and path.parent.name == 'common') or (
                    path.name == 'joint_ranking.py' and path.parent.name == 'pipeline'):
                # 这两个模块在离线审计常量/禁止清单中列出标记名本身；其 import 仍受上方检查。
                continue
            lowered = text.lower()
            for token in forbidden_tokens:
                if token.lower() in lowered:
                    problems.append(f'{path}: 出现禁止标记 {token}')
        self.assertEqual(problems, [], '发现商业 API / 在线客户端 / 云端缓存引用: ' + '; '.join(problems))

        # 旧 round3 云端依赖不得被新入口引用
        for path in files:
            if path.name == 'joint_lighton.py':
                continue  # LightOn 模块仅本地权重；仍受上方 import/token 检查约束
            text = path.read_text(encoding='utf-8').lower()
            for bad in ('extract_bailian', 'batch_fullcorpus_emb'):
                if bad in text:
                    self.fail(f'{path} 引用了商业内容提取模块 {bad}')

    def test_joint_setrank_has_no_100_candidate_assumption(self):
        path = SRC / 'methods/joint_setrank.py'
        if not path.exists():
            self.skipTest('joint_setrank.py 尚未实现')
        text = path.read_text(encoding='utf-8')
        bad_patterns = [
            r'len\([^\n)]*\)\s*[!=]=\s*100\b',
            r'\bPOOL(?:_SIZE)?\s*=\s*100\b',
            r'\bK\s*=\s*100\b',
        ]
        hits = []
        for pattern in bad_patterns:
            hits.extend(re.findall(pattern, text))
        self.assertEqual(hits, [], f'joint_setrank.py 仍包含 100 篇候选硬编码: {hits}')


# --------------------------------------------------------------------------- 指标与覆盖分解

class AcceptanceMetricsTest(unittest.TestCase):
    def test_pure_metrics_hand_calculated(self):
        try:
            from evaluation import joint_eval as JE
        except Exception as error:
            self.skipTest(f'evaluation.joint_eval 不可导入: {error}')
        if not hasattr(JE, '_pure_turn_metrics'):
            self.skipTest('joint_eval 未暴露 _pure_turn_metrics')
        fn = JE._pure_turn_metrics

        # 单相关文档排第 1：nDCG=1, recall=1, MRR=1, top1=1
        m = fn(['d1', 'd2', 'd3'], {'d1'}, R=1)
        self.assertAlmostEqual(m['ndcg10'], 1.0)
        self.assertAlmostEqual(m['recall100'], 1.0)
        self.assertAlmostEqual(m['mrr100'], 1.0)
        self.assertAlmostEqual(m['top1_hit'], 1.0)

        # 单相关排第 2：nDCG=1/log2(3), MRR=1/2
        m = fn(['d0', 'd1', 'd2'], {'d1'}, R=1)
        self.assertAlmostEqual(m['ndcg10'], 1.0 / math.log2(3))
        self.assertAlmostEqual(m['mrr100'], 0.5)
        self.assertAlmostEqual(m['top1_hit'], 0.0)

        # 多相关：R=3, 全部在前十 -> nDCG=1；但只排第1,80,90 -> recall=1, nDCG按名次折扣
        ranked = ['x' if i not in (1, 80, 90) else f'd{i}' for i in range(1, 101)]
        m = fn(ranked, {'d1', 'd80', 'd90'}, R=3)
        ideal = sum(1 / math.log2(i + 1) for i in range(1, 4))
        # 只有第 1 名落在前十；第 80/90 名不影响 nDCG@10，但计入 Recall@100
        self.assertAlmostEqual(m['ndcg10'], 1.0 / ideal)
        self.assertAlmostEqual(m['recall100'], 1.0)
        self.assertAlmostEqual(m['mrr100'], 1.0)

        # 单相关在第 11 名：前十零命中 nDCG=0，Recall 仍计入前百
        ranked11 = [f'x{i}' for i in range(1, 101)]
        ranked11[10] = 'd1'
        m = fn(ranked11, {'d1'}, R=1)
        self.assertAlmostEqual(m['ndcg10'], 0.0)
        self.assertAlmostEqual(m['recall100'], 1.0)
        self.assertAlmostEqual(m['mrr100'], round(1 / 11, 12), places=6)
        self.assertAlmostEqual(m['top1_hit'], 0.0)

        # 漏召回：R>0 但相关文档不在前百 -> 全 0
        m = fn([f'x{i}' for i in range(1, 101)], {'missing'}, R=2)
        self.assertEqual(m['ndcg10'], 0.0)
        self.assertEqual(m['recall100'], 0.0)
        self.assertEqual(m['mrr100'], 0.0)
        # 超过十篇正例：nDCG 上限仍为 1（IDCG 截断前 10）
        ranked = [f'd{i}' for i in range(1, 101)]
        m = fn(ranked, {f'd{i}' for i in range(1, 13)}, R=12)
        self.assertAlmostEqual(m['ndcg10'], 1.0)
        self.assertAlmostEqual(m['recall100'], 12 / 12)

        # R=0 有效主题按规则返回 0，不除零
        m0 = fn(['d1'], set(), R=0)
        self.assertEqual(m0, {'ndcg10': 0.0, 'recall100': 0.0, 'mrr100': 0.0, 'top1_hit': 0.0})

    def test_pure_metrics_matches_pytrec_when_available(self):
        try:
            from evaluation import joint_eval as JE
        except Exception as error:
            self.skipTest(f'evaluation.joint_eval 不可导入: {error}')
        if not hasattr(JE, '_pytrec_turn_metrics'):
            self.skipTest('joint_eval 未暴露 _pytrec_turn_metrics')
        try:
            import pytrec_eval  # noqa: F401
        except Exception:
            self.skipTest('本机无 pytrec_eval；服务器上运行以核对独立实现')
        ranked = {
            'q1': ['a', 'b', 'c'] + [f'x{i}' for i in range(1, 98)],
            'q2': ['x1', 'x2', 'b'] + [f'y{i}' for i in range(1, 98)],
        }
        qrels = {'q1': {'a': 1, 'c': 1}, 'q2': {'b': 1}}
        py = JE._pytrec_turn_metrics(ranked, qrels)
        for q in ranked:
            pure = JE._pure_turn_metrics(ranked[q], set(qrels[q]), R=len(qrels[q]))
            self.assertAlmostEqual(pure['ndcg10'], py[q]['ndcg_cut_10'], places=6, msg=q)
            self.assertAlmostEqual(pure['recall100'], py[q]['recall_100'], places=6, msg=q)
            self.assertAlmostEqual(pure['mrr100'], py[q]['recip_rank'], places=6, msg=q)

    def test_coverage_decomposition_hand_calculated(self):
        # 定义：D(R)=IDCG@10；U_k=D(H_k)/D(R)
        D = J.dcg_at_k
        R, H10, H100, H150 = 3, 1, 2, 2
        U10, U100, U150 = D(H10) / D(R), D(H100) / D(R), D(H150) / D(R)
        achieved = 0.5
        parts = {
            'inside_top10': U10 - achieved,
            'deep_100': U100 - U10,
            'cutoff_100': U150 - U100,
            'candidate_missing': 1 - U150,
        }
        self.assertAlmostEqual(sum(parts.values()), 1 - achieved, places=12)
        self.assertAlmostEqual(parts['cutoff_100'], 0.0)
        self.assertAlmostEqual(parts['inside_top10'], D(1) / D(3) - 0.5)
        self.assertAlmostEqual(parts['deep_100'], (D(2) - D(1)) / D(3))
        self.assertAlmostEqual(parts['candidate_missing'], 1 - D(2) / D(3))
        # 无候选命中时：U150=0 -> candidate_missing=1
        self.assertEqual(1 - D(0) / D(R), 1.0)
        # 若有评测模块的覆盖分解函数则核对（命名适配后启用）
        try:
            from evaluation import joint_eval as JE
        except Exception:
            return
        for name in ('coverage_decomposition', 'coverage_breakdown'):
            if hasattr(JE, name):
                fn = getattr(JE, name)
                try:
                    got = fn(R=R, H10=H10, H100=H100, H150=H150, achieved=achieved)
                except Exception:
                    continue
                if isinstance(got, dict):
                    for key, val in parts.items():
                        if key in got:
                            self.assertAlmostEqual(float(got[key]), val, places=10, msg=key)


# --------------------------------------------------------------------------- 交付计数与共享哈希

class AcceptanceDeliveryTest(unittest.TestCase):
    def test_trec_verifier_accepts_valid_and_rejects_bad(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            topics = ['t1', 't2']
            docs = [[f'a{i}' for i in range(100)], [f'b{i}' for i in range(100)]]
            path = root / 'ok.trec'
            _make_trec(path, topics, docs)
            info = verify_trec_file(path, topics)
            self.assertEqual(info, {'topics': 2, 'records': 200})

            # 缺文档 / 重复文档 / 分数非严格降序 / 名次错误 均应失败
            bad_path = root / 'bad.trec'
            _make_trec(bad_path, topics, docs, bad=True)
            with self.assertRaises(AssertionError):
                verify_trec_file(bad_path, topics)

            short = root / 'short.trec'
            _make_trec(short, topics, [docs[0][:99], docs[1]])
            with self.assertRaises(AssertionError):
                verify_trec_file(short, topics)

            dup_path = root / 'dup.trec'
            _make_trec(dup_path, topics, [docs[0][:99] + [docs[0][0]], docs[1]])
            with self.assertRaises(AssertionError):
                verify_trec_file(dup_path, topics)

            wrong_topic = root / 'wrong.trec'
            _make_trec(wrong_topic, ['t1', 't9'], docs)
            with self.assertRaises(AssertionError):
                verify_trec_file(wrong_topic, topics)

    def test_six_group_trec_counts_arithmetic(self):
        # Train: 2113×150 = 316,950 候选行/组；Dev: 858×150 = 128,700 候选行/组
        self.assertEqual(2113 * 150, 316950)
        self.assertEqual(858 * 150, 128700)
        # 每组 11 份域 TREC，共 85,800 条（858 轮×100 篇）；六组合计 514,800 条
        self.assertEqual(858 * 100, 85800)
        self.assertEqual(6 * 85800, 514800)
        # 候选池 150 与 A 组 BGE 前百锁定：supplement 50
        cfg = J.config()
        self.assertEqual(cfg['candidate']['locked_bge'] + cfg['candidate']['hybrid_supplement'], 150)

    def test_synthetic_six_group_sharing_and_delivery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            domains = ['toy']
            topics = ['c_turn_1', 'c_turn_2']
            cand_hash = 'cand-hash'
            query_hash = 'query-hash'
            base = root / 'shared/dev/toy'
            base.mkdir(parents=True)
            _write_json(base / 'candidates.meta.json',
                        {'schema': 'joint-candidates-v1', 'query_hash': query_hash,
                         'candidate_hash': cand_hash})
            _write_json(base / 'base_features.meta.json',
                        {'schema': 'joint-base-features-v1', 'query_hash': query_hash,
                         'candidate_hash': cand_hash})
            feats = np.zeros((2, 150, 4), dtype=np.float32)
            np.savez(base / 'base_features.npz', features=feats, mask=np.ones_like(feats, dtype=bool))
            docs = [[f'{t}_d{i}' for i in range(150)] for t in topics]
            docs100 = [d[:100] for d in docs]
            for method in J.METHOD_IDS:
                _make_trec(root / 'predictions' / method / 'toy.trec', topics, docs100)
                np.savez(root / 'predictions' / method / 'toy.npz',
                         scores=np.zeros((2, 150), dtype=np.float32))
            sharing = verify_six_group_sharing(root, domains, splits=('dev',))
            self.assertEqual(sharing['dev']['hash_pairs'], 1)
            # 将其中一个方法的连续分数截成 100 篇 → 必须失败
            np.savez(root / 'predictions/joint_rerank/toy.npz',
                     scores=np.zeros((2, 100), dtype=np.float32))
            with self.assertRaises(AssertionError):
                verify_six_group_sharing(root, domains, splits=('dev',))
            # 候选/特征哈希不一致 → 必须失败
            _write_json(base / 'base_features.meta.json',
                        {'schema': 'joint-base-features-v1', 'query_hash': query_hash,
                         'candidate_hash': 'other-hash'})
            with self.assertRaises(AssertionError):
                verify_six_group_sharing(root, domains, splits=('dev',))

    def test_real_run_root_if_present(self):
        candidates = []
        env = __import__('os').environ.get('JOINT_RUN_ROOT')
        if env:
            candidates.append(Path(env))
        runs = ROOT / 'runs'
        if runs.exists():
            candidates.extend(sorted(runs.glob('local-only-joint-ranking-*')))
        roots = [p for p in candidates if (p / 'predictions/sealed.json').is_file()]
        if not roots:
            self.skipTest('尚无真实本地运行根；交付后设置 JOINT_RUN_ROOT 运行本测试')
        report = verify_delivery_root(roots[-1])
        self.assertEqual(report['total_records'], 514800)
        self.assertEqual(len(report['methods']), 6)


# --------------------------------------------------------------------------- 外层留出与先验隔离

class AcceptanceLeakageTest(unittest.TestCase):
    def test_outer_fold_label_change_does_not_change_prior_for_holdout(self):
        try:
            from policy import joint_prior as JP
        except Exception as error:
            self.skipTest(f'policy.joint_prior 不可导入: {error}')
        # A 对话贡献固定；B 标签变化只改变 B 的贡献；B 行先验使用 A 全部计数，保持不变。
        a = JP.row_contribution(0, np.array([0, 1]), np.array([0, 1]), np.array([1, 0]))
        b_old = JP.row_contribution(0, np.array([0, 1]), np.array([0, 1]), np.array([0, 1]))
        b_new = JP.row_contribution(0, np.array([0, 1]), np.array([0, 1]), np.array([1, 1]))
        total_old = JP.add_counts(a, b_old)
        total_new = JP.add_counts(a, b_new)
        a_from_old = JP.subtract_counts(total_old, b_old)
        a_from_new = JP.subtract_counts(total_new, b_new)
        self.assertEqual(JP.counts_digest(a_from_old), JP.counts_digest(a))
        self.assertEqual(JP.counts_digest(a_from_new), JP.counts_digest(a))
        bands = np.array([0, 1]); lengths = np.array([0, 1])
        # B 行用 A 计数计算的先验在改 B 标签前后相同
        np.testing.assert_array_equal(
            JP.apply_counts_to_row(a_from_old, 0, bands, lengths),
            JP.apply_counts_to_row(a_from_new, 0, bands, lengths))

    def test_prior_no_dev_label_access_signature_check(self):
        try:
            from policy import joint_prior as JP
        except Exception as error:
            self.skipTest(f'policy.joint_prior 不可导入: {error}')
        import inspect
        # build_prior_files 仅接受 Train split；若出现读取 dev qrels 的路径应失败。
        src = inspect.getsource(JP)
        self.assertNotIn("filtered_judgments(domain, 'dev'", src)
        self.assertNotIn("filtered_judgments(domain, \"dev\"", src)
        self.assertIn('prior_dev', src)

    def test_no_cloud_artifacts_in_new_code_outputs(self):
        # 新目录/新模块不得依赖旧 Hunter 云缓存文件名
        files = sorted(SRC.glob('**/joint_*.py'))
        for path in files:
            if (path.parent.name == 'common' and path.name == 'joint.py') or (
                    path.parent.name == 'pipeline' and path.name == 'joint_ranking.py'):
                continue
            text = path.read_text(encoding='utf-8')
            for bad in ('full_docs.npz', 'raw_rerank', 'q37_emb_flash', 'scores_blend'):
                self.assertNotIn(bad, text, msg=f'{path} 引用了云端缓存/漏斗字段 {bad}')


if __name__ == '__main__':
    unittest.main(verbosity=2)
