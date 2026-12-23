"""多源证据融合与历史感知重排：共享数据边界、指纹、原子读写与分折工具。

做什么：
- 只暴露白名单查询字段（当前问题、官方 conversation_history、领域和路由标识）；
- 独立提供 qrels 读取入口（仅有监督训练与独立评测可以调用）；
- 原子写入 JSON/NPZ/JSONL，统一计算 SHA-256 与确定性指纹；
- 生成并校验固定五折（按 domain+conversation 完整分组）。

输入输出：路径、配置对象与纯数据；所有产物只写调用方给定的 root。
关键约束：
- 禁止把原始 benchmark 整条记录（答案、gold_doc_ids、推理）交给特征或模型；
- 查询主键固定为 (split, domain, conversation, turn)，禁止只用 topic 或行号跨文件连接；
- 不包含任何在线推理、商业 API 或云端缓存依赖。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO / 'configs/joint_ranking.json'
DATA_REVISION = 'c21e10ba8aa60eaa201f60fc4604364469c5ec17'
ROOT_PREFIX = 'runs/local-only-joint-ranking'

METHOD_IDS = (
    'hybrid_retrieval',
    'full_pool_rerank',
    'adaptive_prior',
    'history_evidence',
    'ndcg_gain',
    'joint_rerank',
)
METHOD_NAMES_ZH = {
    'hybrid_retrieval': '多源混合检索',
    'full_pool_rerank': '全候选专业重排',
    'adaptive_prior': '动态先验融合',
    'history_evidence': '历史证据感知重排',
    'ndcg_gain': 'nDCG 增益学习',
    'joint_rerank': '完整联合重排',
}
METHOD_ORDER = {m: i for i, m in enumerate(METHOD_IDS)}
SPLITS = ('train', 'dev')

# 额外禁止出现在任何本地运行依赖链里的商业/在线标记。
FORBIDDEN_ONLINE_TOKENS = (
    'dashscope', 'bailian', 'aliyun', 'aliyuncs', 'openai.com', 'api.openai',
    'anthropic.com', 'qwen3.7-text-embedding', 'qwen3.7-text-rerank',
    'commercial_api', 'online_rerank', 'remote_inference',
)


def config(path: Path | str | None = None) -> dict:
    p = Path(path) if path else CONFIG_PATH
    return json.loads(p.read_text(encoding='utf-8'))


def config_sha(path: Path | str | None = None) -> str:
    return sha256_file(Path(path) if path else CONFIG_PATH)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    ).hexdigest()


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def atomic_json(path: Path | str, value: Any) -> Path:
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False)
    return atomic_write_bytes(path, (text + '\n').encode('utf-8'))


def atomic_jsonl(path: Path | str, rows: Iterable[Mapping[str, Any]]) -> Path:
    text = ''.join(json.dumps(dict(r), ensure_ascii=False) + '\n' for r in rows)
    return atomic_write_bytes(path, text.encode('utf-8'))


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_jsonl(path: Path | str) -> list[dict]:
    rows = []
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def atomic_npz(path: Path | str, **arrays: Any) -> Path:
    """无压缩原子 NPZ；先写同目录临时文件再替换。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return path


def atomic_npz_compressed(path: Path | str, **arrays: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return path


def data_root(cfg: dict | None = None) -> Path:
    cfg = cfg or config()
    return Path(str(cfg.get('data_root', '~/datasets/reteco/track2_recor'))).expanduser()


def model_dir(key_or_dir: str, cfg: dict | None = None) -> Path:
    cfg = cfg or config()
    if key_or_dir in ('bge', 'bge_0928'):
        return Path(cfg['bge']['dir']).expanduser()
    if key_or_dir in ('lighton', 'lighton-pw-4b'):
        return Path(cfg['lighton']['dir']).expanduser()
    return Path(key_or_dir).expanduser()


# --------------------------------------------------------------------------- 数据白名单

def _clean_history(value: Any) -> str:
    if not isinstance(value, str):
        return ''
    if value.strip() == 'No previous conversation.':
        return ''
    return value


def queries(domain: str, split: str, cfg: dict | None = None) -> list[dict]:
    """白名单查询表：只保留当前问题、官方 conversation_history 与路由标识。

    不读取 answer、subquestion_reasoning、gold_doc_ids、metadata 或 original_*。
    """
    if split not in SPLITS:
        raise ValueError(f'未知 split: {split}')
    cfg = cfg or config()
    path = data_root(cfg) / domain / f'benchmark_{split}.json'
    conversations = json.loads(path.read_text(encoding='utf-8'))
    rows: list[dict] = []
    for conversation in conversations:
        conv_id = str(conversation['id'])
        turns = conversation['turns']
        for depth, turn in enumerate(turns):
            history = _clean_history(turn.get('conversation_history', ''))
            turn_id = int(turn['turn_id'])
            rows.append({
                'split': split,
                'domain': domain,
                'conversation': conv_id,
                'turn': turn_id,
                'topic': f'{conv_id}_turn_{turn_id}',
                'depth': depth,
                'query': str(turn['query']),
                'history': history,
            })
    topics = [r['topic'] for r in rows]
    if len(topics) != len(set(topics)):
        raise ValueError(f'{domain}/{split}: 查询 topic 重复')
    keys = [(r['conversation'], r['turn']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(f'{domain}/{split}: (conversation, turn) 重复')
    return rows


def expected_turn_counts(cfg: dict | None = None) -> dict[str, tuple[int, int, int]]:
    """(train_turns, dev_turns, documents) 的 11 域固定计数，从官方数据实时核对。"""
    cfg = cfg or config()
    result = {}
    root = data_root(cfg)
    for domain in cfg['domains']:
        n_docs = sum(1 for _ in (root / domain / 'documents.jsonl').open(encoding='utf-8'))
        n_train = len(queries(domain, 'train', cfg))
        n_dev = len(queries(domain, 'dev', cfg))
        result[domain] = (n_train, n_dev, n_docs)
    return result


def corpus(domain: str, cfg: dict | None = None) -> tuple[list[str], list[str]]:
    cfg = cfg or config()
    ids: list[str] = []
    texts: list[str] = []
    with (data_root(cfg) / domain / 'documents.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            ids.append(str(r['doc_id']))
            texts.append(r['content'])
    if len(ids) != len(set(ids)):
        raise ValueError(f'{domain}: 语料存在重复 doc_id')
    return ids, texts


def corpus_sha(domain: str, cfg: dict | None = None) -> str:
    cfg = cfg or config()
    return sha256_file(data_root(cfg) / domain / 'documents.jsonl')


# --------------------------------------------------------------------------- 独立标签入口

def judgments(domain: str, split: str, cfg: dict | None = None) -> dict[str, dict[str, int]]:
    """官方 qrels 原始读取入口。只允许训练与独立评测阶段调用。"""
    if split not in SPLITS:
        raise ValueError(f'未知 split: {split}')
    cfg = cfg or config()
    path = data_root(cfg) / domain / f'qrels_{split}.txt'
    result: dict[str, dict[str, int]] = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        topic, _, doc, rel = line.split()
        result.setdefault(topic, {})[doc] = int(rel)
    return result


def filtered_judgments(domain: str, split: str, topics: Sequence[str] | None = None,
                       cfg: dict | None = None) -> dict[str, dict[str, int]]:
    """过滤到官方本域语料后的 qrels；未列出的有效 topic 不凭空补正例。"""
    cfg = cfg or config()
    corpus_ids = set(corpus(domain, cfg)[0])
    raw = judgments(domain, split, cfg)
    if topics is None:
        topics = [r['topic'] for r in queries(domain, split, cfg)]
    keep_topics = set(topics)
    out: dict[str, dict[str, int]] = {}
    for topic, docs in raw.items():
        if topic not in keep_topics:
            continue
        keep = {d: rel for d, rel in docs.items() if d in corpus_ids}
        if keep:
            out[topic] = keep
    return out


def positive_count_R(domain: str, split: str, topic: str, cfg: dict | None = None) -> int:
    """官方本域语料过滤后的全部正例数 R（只用于训练损失/评测，绝不进入特征）。"""
    labels = filtered_judgments(domain, split, [topic], cfg).get(topic, {})
    return int(sum(1 for v in labels.values() if v > 0))


def label_matrix(domain: str, split: str, topics: Sequence[str],
                 doc_ids: Sequence[Sequence[str]], cfg: dict | None = None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (y [N,K] uint8, R [N] int32, H [N] int32)。

    由监督训练/评测显式调用；不得写入任何无监督共享特征缓存。
    """
    filtered = filtered_judgments(domain, split, topics, cfg)
    y = np.zeros((len(topics), len(doc_ids[0]) if doc_ids else 0), dtype=np.uint8)
    R = np.zeros(len(topics), dtype=np.int32)
    H = np.zeros(len(topics), dtype=np.int32)
    for i, (topic, docs) in enumerate(zip(topics, doc_ids)):
        judged = filtered.get(topic, {})
        pos = {d for d, rel in judged.items() if rel > 0}
        R[i] = len(pos)
        for j, d in enumerate(docs):
            if d in pos:
                y[i, j] = 1
        H[i] = int(y[i].sum())
    return y, R, H


def dcg_at_k(r: int, k: int = 10) -> float:
    return float(sum(1.0 / math.log2(i + 1) for i in range(1, min(int(r), k) + 1)))


def idcg10(R: Any) -> np.ndarray:
    """D(R) = sum_{i=1..min(R,10)} 1/log2(i+1)，输入为标量或数组。"""
    arr = np.asarray(R, dtype=np.int64)
    out = np.zeros(arr.shape, dtype=np.float64)
    flat = arr.reshape(-1)
    vals = out.reshape(-1)
    for idx, value in enumerate(flat):
        vals[idx] = dcg_at_k(int(value), 10)
    return out


# --------------------------------------------------------------------------- 主键与哈希

def query_key(row: Mapping[str, Any]) -> tuple[str, str, str, int]:
    return (str(row['split']), str(row['domain']), str(row['conversation']), int(row['turn']))


def query_keys_hash(rows: Sequence[Mapping[str, Any]]) -> str:
    keys = [query_key(r) for r in rows]
    return fingerprint([[k[0], k[1], k[2], k[3]] for k in keys])


def key_sort(rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    """按主键稳定排序，用于打乱输入顺序后按主键还原的一致性检查。"""
    return sorted((dict(r) for r in rows), key=query_key)


def candidate_order_hash(topics: Sequence[str], doc_matrix: Sequence[Sequence[str]]) -> str:
    payload = [[str(t), [str(d) for d in docs]] for t, docs in zip(topics, doc_matrix)]
    return fingerprint(payload)


def save_feature_bundle(path: Path | str, features: np.ndarray, mask: np.ndarray | None,
                        meta: dict) -> Path:
    """特征矩阵与元数据一起原子落盘；meta 必须带 columns、query_hash、candidate_hash。

    无标签矩阵；shape=(N,K,F)，mask 用 bool，True 表示有效。
    """
    if features.ndim != 3:
        raise ValueError(f'特征必须为三维 (N,K,F)，收到 {features.shape}')
    if mask is not None and mask.shape != features.shape:
        raise ValueError(f'mask 形状 {mask.shape} != features {features.shape}')
    for key in ('schema', 'columns', 'query_hash', 'candidate_hash'):
        if key not in meta:
            raise ValueError(f'特征 meta 缺少字段 {key}')
    arrays = {'features': np.asarray(features, dtype=np.float32)}
    if mask is not None:
        arrays['mask'] = np.asarray(mask, dtype=bool)
    out = atomic_npz(path, **arrays)
    atomic_json(Path(path).with_suffix('.meta.json'), meta)
    return out


def load_feature_bundle(path: Path | str) -> tuple[np.ndarray, np.ndarray | None, dict]:
    path = Path(path)
    meta = read_json(path.with_suffix('.meta.json'))
    data = np.load(path)
    features = np.asarray(data['features'], dtype=np.float32)
    mask = np.asarray(data['mask'], dtype=bool) if 'mask' in data.files else None
    if features.ndim != 3:
        raise ValueError(f'特征形状错误: {features.shape}')
    if len(meta.get('columns', [])) != features.shape[2]:
        raise ValueError('特征列数与 meta.columns 不一致')
    if mask is not None and mask.shape != features.shape:
        raise ValueError('特征 mask 形状不一致')
    return features, mask, meta


def validate_feature_columns(columns: Sequence[str], allowed: Sequence[str],
                             forbidden: Sequence[str] = ()) -> None:
    allowed_set = set(allowed)
    unknown = [c for c in columns if c not in allowed_set]
    if unknown:
        raise ValueError(f'非白名单特征列: {unknown}')
    bad = [c for c in columns if any(tok in c.lower() for tok in forbidden)]
    if bad:
        raise ValueError(f'特征列命中禁止来源: {bad}')


# --------------------------------------------------------------------------- 固定五折

def build_folds(cfg: dict | None = None) -> dict:
    """按 (domain, conversation) 分组，域内 seed 42 打乱对话后轮转分配五折。"""
    cfg = cfg or config()
    n_folds = int(cfg['folds']['n'])
    seed = int(cfg['folds']['seed'])
    folds = [{'fold': f, 'conversations': {}, 'turns': {}, 'topics': {}} for f in range(n_folds)]
    per_domain = {}
    for domain in cfg['domains']:
        rows = queries(domain, 'train', cfg)
        convs = sorted({r['conversation'] for r in rows})
        order = np.random.default_rng(seed).permutation(len(convs))
        shuffled = [convs[i] for i in order]
        assignment = {conv: i % n_folds for i, conv in enumerate(shuffled)}
        for f in range(n_folds):
            fold_convs = sorted([c for c, ff in assignment.items() if ff == f])
            fold_topics = [r['topic'] for r in rows if r['conversation'] in set(fold_convs)]
            folds[f]['conversations'][domain] = fold_convs
            folds[f]['topics'][domain] = fold_topics
            folds[f]['turns'][domain] = len(fold_topics)
        per_domain[domain] = {
            'conversations': len(convs),
            'turns': len(rows),
            'fold_turns': [folds[f]['turns'][domain] for f in range(n_folds)],
        }
    payload = {
        'schema': 'joint-folds-v1',
        'seed': seed,
        'n_folds': n_folds,
        'group_key': ['domain', 'conversation'],
        'folds': folds,
        'per_domain': per_domain,
    }
    payload['hash'] = fingerprint(payload)
    validate_folds(payload, cfg)
    return payload


def validate_folds(folds: dict, cfg: dict | None = None) -> None:
    cfg = cfg or config()
    n_folds = int(cfg['folds']['n'])
    if folds.get('n_folds') != n_folds:
        raise ValueError('折数不一致')
    for domain in cfg['domains']:
        rows = queries(domain, 'train', cfg)
        all_convs = {r['conversation'] for r in rows}
        seen: dict[str, int] = {}
        seen_topics: set[str] = set()
        for f in range(n_folds):
            convs = set(folds['folds'][f]['conversations'].get(domain, []))
            for c in convs:
                if c in seen:
                    raise ValueError(f'{domain}: 对话 {c} 跨折重复')
                seen[c] = f
            topics = set(folds['folds'][f]['topics'].get(domain, []))
            if topics & seen_topics:
                raise ValueError(f'{domain}: 轮次跨折重复')
            seen_topics |= topics
        if set(seen) != all_convs:
            raise ValueError(f'{domain}: 折对话未覆盖完整 Train')
        if seen_topics != {r['topic'] for r in rows}:
            raise ValueError(f'{domain}: 折轮次未覆盖完整 Train')


def save_folds(root: Path | str, folds: dict) -> Path:
    return atomic_json(Path(root) / 'folds/folds.json', folds)


def load_folds(root: Path | str) -> dict:
    folds = read_json(Path(root) / 'folds/folds.json')
    stored = folds.get('hash')
    copy = {k: v for k, v in folds.items() if k != 'hash'}
    if stored != fingerprint(copy):
        raise ValueError('folds.json 哈希校验失败')
    return folds


def fold_assignment(folds: dict, domain: str) -> dict[str, int]:
    out = {}
    for f in range(folds['n_folds']):
        for conv in folds['folds'][f]['conversations'][domain]:
            out[str(conv)] = f
    return out


# --------------------------------------------------------------------------- 域权重

def inverse_domain_turn_weights(domains_per_query: Sequence[str] | np.ndarray) -> np.ndarray:
    """域内轮数倒数权重：w_q = 1 / 该域样本轮数。

    调用方在按批汇总损失时用 Σ w_q L_q / Σ w_q；LGBM 直接作为 query weight，
    使每个域总权重相等。多出或缺失的域不静默补零。
    """
    domains = np.asarray([str(d) for d in domains_per_query], dtype=object)
    if len(domains) == 0:
        return np.zeros(0, dtype=np.float32)
    unique, counts = np.unique(domains, return_counts=True)
    count_map = dict(zip(unique.tolist(), counts.tolist()))
    return np.asarray([1.0 / count_map[d] for d in domains.tolist()], dtype=np.float32)


# --------------------------------------------------------------------------- 离线执行

def enforce_offline_env() -> None:
    """推理/训练进程禁止自动联网与在线回退。"""
    for key, value in {
        'HF_HUB_OFFLINE': '1',
        'TRANSFORMERS_OFFLINE': '1',
        'HF_DATASETS_OFFLINE': '1',
        'HF_HUB_DISABLE_TELEMETRY': '1',
        'DO_NOT_TRACK': '1',
        'TOKENIZERS_PARALLELISM': 'false',
    }.items():
        os.environ.setdefault(key, value)


def find_forbidden_references(root: Path | str, extra_tokens: Sequence[str] = ()) -> list[dict]:
    """扫描文本/JSON 产物中是否混入禁止的在线/商业依赖标记。"""
    tokens = tuple(t.lower() for t in (*FORBIDDEN_ONLINE_TOKENS, *extra_tokens))
    hits: list[dict] = []
    root = Path(root)
    if not root.exists():
        return hits
    for path in root.rglob('*'):
        if not path.is_file() or path.suffix.lower() in {
            '.npy', '.npz', '.pt', '.bin', '.safetensors', '.joblib', '.trec'
        }:
            continue
        if path.stat().st_size > 4 * 1024 * 1024:
            continue
        try:
            text = path.read_text(encoding='utf-8', errors='ignore').lower()
        except OSError:
            continue
        for tok in tokens:
            if tok in text:
                hits.append({'path': str(path.relative_to(root)), 'token': tok})
                break
    return hits
