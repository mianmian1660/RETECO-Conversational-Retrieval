"""十五方案共用的数据边界、指纹、排名与官方BM25接口。

预测样本只暴露query/history；标注通过独立函数显式读取。
原始语料和全部运行产物只在服务器，代码在本机经Git同步。
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parents[2]
DATA = Path.home() / 'datasets/reteco/track2_recor'
DEFAULT_ROOT = REPO / 'runs/method-sweep-20261202'
TOKEN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", re.I)
STOP = frozenset('a an the and or to of in on for from with at by is are was were be been being it its this that these those i you he she they we me my your our their as do does did can could should would will what which who when where how why have has had not no if than then so but about into more also'.split())


def tokenize(text):
    return TOKEN.findall((text or '').lower())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2),encoding='utf-8')
    temp.replace(path)


def config():
    return json.loads((REPO / 'configs/method_sweep.json').read_text(encoding='utf-8'))


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--domains', nargs='+', default=config()['domains'])
    return p


def queries(domain, split):
    conversations = json.loads((DATA / domain / f'benchmark_{split}.json').read_text(encoding='utf-8'))
    result = []
    for conversation in conversations:
        for depth, turn in enumerate(conversation['turns']):
            history = turn.get('conversation_history', '')
            if history == 'No previous conversation.':
                history = ''
            result.append({'topic': f"{conversation['id']}_turn_{turn['turn_id']}",
                           'conversation': str(conversation['id']), 'depth': depth,
                           'query': turn['query'], 'history': history, 'domain': domain})
    assert len({r['topic'] for r in result}) == len(result)
    return result


def selected_queries(domain, split):
    """valid 只映射到官方 train 的完整留出对话，不读取 dev。"""
    if split != 'valid':
        return queries(domain, split)
    rows = queries(domain, 'train')
    held = set(partition(rows, config()['seed'], config()['validation_fraction'])['valid'])
    return [r for r in rows if r['topic'] in held]


def full_query(row):
    return row['query'] + (f"\n\nConversation History:\n{row['history']}" if row['history'] else '')


def judgments(domain, split):
    result = {}
    for line in (DATA / domain / f'qrels_{split}.txt').read_text(encoding='utf-8').splitlines():
        topic, _, doc, rel = line.split()
        result.setdefault(topic, {})[doc] = int(rel)
    return result


def filtered_judgments(domain, split, topics=None):
    """独立标注入口：遵循官方 corpus 外标注过滤，再限制评测话题。"""
    ids = set(corpus(domain)[0])
    labels = judgments(domain, 'train' if split == 'valid' else split)
    if topics is None:
        topics = {r['topic'] for r in selected_queries(domain, split)}
    result = {}
    for topic, docs in labels.items():
        keep = {d: rel for d, rel in docs.items() if d in ids}
        if topic in topics and keep:
            result[topic] = keep
    return result


def require_frozen(root, split):
    if split == 'dev':
        frozen = Path(root) / 'manifests/frozen.json'
        assert frozen.exists(), 'dev 推理必须在完整内部验证和冻结后运行'
        record = json.loads(frozen.read_text(encoding='utf-8'))
        assert record['config_sha'] == sha(REPO / 'configs/method_sweep.json'), '冻结后配置发生变化'


def corpus(domain):
    ids, texts = [], []
    with (DATA / domain / 'documents.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            ids.append(r['doc_id'])
            texts.append(r['content'])
    assert len(ids) == len(set(ids)), '语料存在重复doc_id'
    return ids, texts


def partition(rows, seed=42, fraction=0.2):
    ids = sorted({r['conversation'] for r in rows})
    np.random.default_rng(seed).shuffle(ids)
    held = set(ids[:max(1, math.ceil(len(ids) * fraction))])
    return {'train': [r['topic'] for r in rows if r['conversation'] not in held],
            'valid': [r['topic'] for r in rows if r['conversation'] in held],
            'train_conversations': sorted(set(ids) - held), 'valid_conversations': sorted(held)}


def ranked(scores, ids, depth=100):
    # 分数并列时沿语料顺序；输出TREC时保留该确定顺序。
    order = np.argsort(-np.asarray(scores), kind='stable')[:depth]
    return [(ids[i], float(scores[i])) for i in order]


def write_run(path, run):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w',encoding='utf-8') as f:
        for qid, pairs in run.items():
            assert len(pairs) == 100 and len({p[0] for p in pairs}) == 100, qid
            # 最终得分只编码确定的输出顺序，避免TREC工具用doc_id打破并列。
            # 原模型实数分另存scores.json，便于审计和后续特征使用。
            for rank, (doc, score) in enumerate(pairs, 1):
                assert math.isfinite(score), (qid, doc, score)
                f.write(f'{qid} Q0 {doc} {rank} {101-rank} sweep\n')
    temp.replace(path)
    dump(path.with_suffix('.scores.json'), run)


def read_run(path, raw=True):
    path = Path(path)
    if raw and path.with_suffix('.scores.json').exists():
        return json.loads(path.with_suffix('.scores.json').read_text(encoding='utf-8'))
    run = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        q, _, d, rank, score, _ = line.split()
        assert int(rank) == len(run.setdefault(q, [])) + 1
        run[q].append((d, float(score)))
    return run


def run_path(root, domain, split, method):
    return Path(root) / domain / split / f'{method}.trec'


def rrf(runs, k=60, depth=100):
    assert runs and all(set(r) == set(runs[0]) for r in runs)
    result = {}
    for topic in runs[0]:
        scores = {}
        for run in runs:
            for rank, (doc, _) in enumerate(run[topic], 1):
                scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
        result[topic] = sorted(scores.items(), key=lambda p: (-p[1], p[0]))[:depth]
    return result


def metadata(root, stage, started, **extra):
    info = {'stage': stage, 'code_sha': os.environ.get('SWEEP_CODE_SHA') or subprocess.check_output(
        ['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
        'config_sha': os.environ.get('SWEEP_CONFIG_SHA') or sha(REPO / 'configs/method_sweep.json'), 'seconds': time.time() - started,
        'finished_at': time.time(), 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'command': sys.argv, 'python': sys.version, **extra}
    dump(Path(root) / 'status' / f'{stage}.json', info)
    return info


def require_gpu(root, stage):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    assert visible in {str(i) for i in config()['gpus']}, '必须绑定本轮授权的单张GPU'
    output = subprocess.check_output(['nvidia-smi'], text=True)
    path = Path(root) / 'gpu' / f'{stage}.txt'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output)
    uuid = subprocess.check_output(['nvidia-smi', '-i', visible,
                                    '--query-gpu=index,uuid,pci.bus_id', '--format=csv,noheader'], text=True)
    path.with_suffix('.identity.txt').write_text(uuid)
    return visible


def model_path(key):
    root = Path.home() / 'models/reteco-sweep' / key
    manifest = json.loads((root / 'verified.json').read_text(encoding='utf-8'))
    spec = config()['models'][key]
    assert all(manifest[k] == spec[k] for k in ('repo', 'revision')), '模型版本不匹配'
    for record in manifest['files']:
        assert (root / record['file']).stat().st_size == record['bytes']
    return root


def setup_java():
    home = (Path.home() / '.local/jdks/java-home.txt').read_text(encoding='utf-8').strip()
    os.environ['JAVA_HOME'] = home
    os.environ['JVM_PATH'] = home + '/lib/server/libjvm.so'


class LexicalIndex:
    """原样复用官方BM25打分，另暴露连续特征与加权查询接口。"""
    def __init__(self, root, domain, ids=None, texts=None):
        import joblib
        setup_java()
        sys.path.insert(0, str(REPO / 'vendor/starter_kit'))
        from official_baseline import OfficialBM25
        from pyserini import analysis
        self.analyzer = analysis.Analyzer(analysis.get_lucene_analyzer())
        cache = Path(root) / domain / 'lexical.joblib'
        signature = sha(DATA / domain / 'documents.jsonl')
        if cache.exists():
            payload = joblib.load(cache)
            assert payload['corpus_sha'] == signature
            self.ids, self.dictionary, self.model, self.index = payload['objects']
        else:
            if ids is None:
                ids, texts = corpus(domain)
            official = OfficialBM25(texts, ids)
            self.ids, self.dictionary = ids, official.dictionary
            self.model, self.index = official.model, official.index
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_suffix('.joblib.tmp')
            joblib.dump({'corpus_sha': signature, 'objects':
                         (self.ids, self.dictionary, self.model, self.index)}, temporary)
            temporary.replace(cache)
        self.lookup = {d: i for i, d in enumerate(self.ids)}

    def scores(self, query):
        bow = self.dictionary.doc2bow(self.analyzer.analyze(query))
        return np.asarray(self.index[self.model[bow]], dtype=np.float32)

    def search(self, rows, texts=None):
        texts = [full_query(r) for r in rows] if texts is None else texts
        return {r['topic']: ranked(self.scores(q), self.ids) for r, q in zip(rows, texts)}

    def weighted_search(self, weights):
        # gensim矩阵已包含文档BM25权重；RM3查询用概率权重线性组合。
        terms = [(self.dictionary.token2id[w], float(v)) for w, v in weights.items()
                 if w in self.dictionary.token2id]
        return ranked(np.asarray(self.index[terms]), self.ids)


def feature_rows(row, candidates, doc_tokens, idf, lexical):
    """特征必须依赖q-d交互；不使用文档ID字符串或相关性标注。"""
    current = set(tokenize(row['query'])) - STOP
    history = set(tokenize(row['history'])) - STOP
    last = set(tokenize(row['history'].split('\n')[-1])) - STOP
    quoted = set(re.findall(r'\b[A-Z][A-Za-z0-9_-]{2,}\b', row['query'] + ' ' + row['history']))
    quoted = {t.lower() for t in quoted} - STOP
    qs, hs, fs = lexical.scores(row['query']), lexical.scores(row['history']), lexical.scores(full_query(row))
    arrays = [qs, hs, fs]
    maxima = [max(float(a.max()), 1e-6) for a in arrays]

    def cover(words, doc):
        return len(words & doc) / max(len(words), 1)

    def weighted(words, doc):
        return sum(idf.get(w, 0.0) for w in words & doc) / max(sum(idf.get(w, 0.0) for w in words), 1e-6)

    result = []
    for rank, (doc, _) in enumerate(candidates, 1):
        index = lexical.lookup[doc]
        tokens = doc_tokens[index]
        terms = set(tokens)
        qc, hc = cover(current, terms), cover(history, terms)
        values = [float(a[index]) / mx for a, mx in zip(arrays, maxima)]
        values += [qc, hc, weighted(current, terms), weighted(history, terms),
                   cover(last, terms), cover(quoted, terms), qc * hc,
                   1.0 / rank, math.log1p(rank), math.log1p(len(tokens)),
                   len(current & terms) / max(len(terms), 1)]
        # 轮次全局量本身不能排序，同交互特征组合后才可能起作用。
        values += [qc / (1 + row['depth']), hc * min(row['depth'], 8) / 8]
        result.append(values)
    return np.asarray(result, dtype=np.float32)


def evaluate(run, qrels):
    import pytrec_eval
    assert set(run) == set(qrels), '不能静默丢掉缺失话题'
    scores = pytrec_eval.RelevanceEvaluator(qrels, {'ndcg_cut_10', 'recall_100', 'recip_rank'}).evaluate(
        {q: {d: float(101-i) for i, (d, _) in enumerate(v, 1)} for q, v in run.items()})
    assert set(scores) == set(qrels)
    return {m: float(np.mean([scores[q][m] for q in qrels]))
            for m in ('ndcg_cut_10', 'recall_100', 'recip_rank')}, scores


def query_vectors(rows, vectors, vocab, idf):
    size = vectors.shape[1]
    def mean(text):
        words = [t for t in tokenize(text) if t in vocab and t not in STOP]
        if not words:
            return np.zeros(size, np.float32)
        weights = np.asarray([idf.get(w, 1.0) for w in words], np.float32)
        return np.average(vectors[[vocab[w] for w in words]], axis=0, weights=weights).astype(np.float32)
    return np.asarray([mean(r['query']) for r in rows]), np.asarray([mean(r['history']) for r in rows])
