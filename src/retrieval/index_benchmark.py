#!/usr/bin/env python3
"""在 CPU 上独立重建全部官方词法索引，并记录此次重建耗时。

仅在服务器 Python 3.12 的 .venv 环境运行。这是新增计时实验，不代表历史
原始建索引耗时；冻结的推理模块和已有索引缓存仅供只读核对。

    .venv/bin/python src/retrieval/index_benchmark.py --root runs/method-sweep-20261202

默认输出：<root>/timing/lexical-index-rebuild-v1。未验证完整性的部分重建结果
不会静默复用或覆盖；请先检查、归档，或使用另一个 --benchmark-dir。
--resume 会重新验证已成功的域，不重新构建这些域的索引。
"""
import argparse
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common.base as C


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def initialize_runtime():
    """先完成 CPU 依赖导入，再显式初始化进程内唯一的 JVM。"""
    started = time.perf_counter()
    import joblib  # noqa: F401
    import gensim.corpora  # noqa: F401
    import gensim.models  # noqa: F401
    import gensim.similarities  # noqa: F401
    sys.path.insert(0, str(C.REPO / 'vendor/starter_kit'))
    import official_baseline  # noqa: F401
    imports_seconds = time.perf_counter() - started
    started = time.perf_counter()
    C.setup_java()
    from pyserini import analysis
    analyzer = analysis.Analyzer(analysis.get_lucene_analyzer())
    analyzer.analyze('Independent official lexical index CPU rebuild benchmark')
    return {'cpu_runtime_imports_seconds': imports_seconds,
            'java_initialization_seconds': time.perf_counter() - started,
            'java_scope': '整次顺序计时实验只初始化一次 JVM，后续各域复用该实例',
            'java_home': os.environ['JAVA_HOME'],
            'java_version': subprocess.check_output([str(Path(os.environ['JAVA_HOME']) / 'bin/java'), '-version'],
                                                    stderr=subprocess.STDOUT, text=True).strip()}


def sparse_exact(left, right):
    """将矩阵规范为 CSR 后，逐项精确比较全部文档词项权重。"""
    left = left.tocsr(copy=True)
    right = right.tocsr(copy=True)
    left.sum_duplicates()
    right.sum_duplicates()
    left.sort_indices()
    right.sort_indices()
    assert left.shape == right.shape, ('稀疏矩阵形状不一致', left.shape, right.shape)
    assert np.isfinite(left.data).all() and np.isfinite(right.data).all(), '索引权重存在非有限值'
    assert np.array_equal(left.indptr, right.indptr), '稀疏矩阵行边界不一致'
    assert np.array_equal(left.indices, right.indices), '稀疏矩阵词项位置不一致'
    assert np.array_equal(left.data, right.data), '稀疏矩阵词项权重不一致'
    return {'shape': list(left.shape), 'nnz': int(left.nnz), 'canonical_csr_exact': True,
            'dtype': str(left.dtype)}


def verify(root, benchmark, domain, rebuilt, ids, corpus_sha):
    """计时重建结束后才加载已有参考索引，绝不重建参考索引。"""
    reference = root / domain / 'lexical.joblib'
    assert reference.exists(), f'缺少已有参考索引：{reference}'
    started = time.perf_counter()
    import joblib
    payload = joblib.load(reference)
    assert payload['corpus_sha'] == corpus_sha, (domain, '参考索引对应的语料哈希不一致')
    old_ids, dictionary, model, matrix = payload['objects']
    assert rebuilt.ids == ids == old_ids, (domain, '文档 ID 或次序不一致')
    assert rebuilt.dictionary.token2id == dictionary.token2id, (domain, 'token2id 映射不一致')
    equality = sparse_exact(rebuilt.index.index, matrix.index)
    # 从官方 train 确定性选择查询，不读取 qrels。
    query_started = time.perf_counter()
    row = min(C.queries(domain, 'train'), key=lambda r: r['topic'])
    query = C.full_query(row)
    bow = dictionary.doc2bow(rebuilt.analyzer.analyze(query))
    reference_scores = np.asarray(matrix[model[bow]], dtype=np.float32)
    new_scores = rebuilt.scores(query)
    assert reference_scores.shape == new_scores.shape == (len(ids),), '固定查询分数向量维度与完整语料不一致'
    assert np.isfinite(new_scores).all(), '固定查询分数存在非有限值'
    assert np.array_equal(reference_scores, new_scores), (domain, '固定 train 查询的全库分数不一致')
    query_validation_seconds = time.perf_counter() - query_started
    reference_sha = C.sha(reference)
    rebuilt_path = benchmark / domain / 'lexical.joblib'
    rebuilt_sha = C.sha(rebuilt_path)
    return {'verification_seconds': time.perf_counter() - started,
            'fixed_train_query_validation_seconds': query_validation_seconds,
            'document_ids_exact': True, 'token2id_exact': True, 'sparse': equality,
            'fixed_train_query': {'topic': row['topic'], 'input_sha256': C.fingerprint(query),
                                  'scores_exact': True, 'score_count': len(new_scores),
                                  'max_abs_difference': 0.0},
            'reference_path': str(reference), 'reference_sha256': reference_sha,
            'rebuilt_path': str(rebuilt_path), 'rebuilt_sha256': rebuilt_sha}


def run_domain(args, benchmark, domain, common_signature):
    started = time.perf_counter()
    source = C.DATA / domain / 'documents.jsonl'
    reference = args.root / domain / 'lexical.joblib'
    assert reference.exists(), f'参考索引必须已经存在：{reference}'
    identity_started = time.perf_counter()
    corpus_sha = C.sha(source)
    benchmark_sha = C.sha(C.DATA / domain / 'benchmark_train.json')
    identity_seconds = time.perf_counter() - identity_started
    signature = C.fingerprint({'common': common_signature, 'domain': domain,
                               'corpus_sha256': corpus_sha, 'benchmark_train_sha256': benchmark_sha})
    folder = benchmark / domain
    done = folder / 'benchmark.done.json'
    cache = folder / 'lexical.joblib'
    if done.exists():
        assert args.resume, f'已有成功产物；请使用 --resume：{done}'
        existing = json.loads(done.read_text())
        assert existing['signature'] == signature, f'重建计时实验指纹不一致：{done}'
        assert cache.exists() and C.sha(cache) == existing['verification']['rebuilt_sha256'], '续跑缓存缺失或其哈希与成功记录不一致'
        # 续跑仅重新验证，不声称再次重建，也不替换首次成功重建的耗时。
        ids, _ = C.corpus(domain)
        rebuilt = C.LexicalIndex(benchmark, domain)
        verification = verify(args.root, benchmark, domain, rebuilt, ids, corpus_sha)
        C.dump(folder / 'resume-verification.json', {'at': utc_now(), 'verification': verification,
                                                   'timing_interpretation': '仅重新验证，未重建索引'})
        return existing
    assert not cache.exists(), f'发现未验证的重建索引；请保留并检查，或改用新目录：{cache}'
    folder.mkdir(parents=True, exist_ok=True)
    C.dump(folder / 'status.json', {'status': 'running', 'at': utc_now(), 'signature': signature})
    try:
        read_started = time.perf_counter()
        ids, texts = C.corpus(domain)
        corpus_read_seconds = time.perf_counter() - read_started
        build_started = time.perf_counter()
        # 上面已断言不存在缓存，因此此构造函数必须实际分析、构建并保存索引，
        # 不能将加载已有索引的时间当作重建耗时。
        rebuilt = C.LexicalIndex(benchmark, domain, ids, texts)
        build_save_seconds = time.perf_counter() - build_started
        assert cache.exists(), '索引缓存未保存'
        verification = verify(args.root, benchmark, domain, rebuilt, ids, corpus_sha)
        record = {'status': 'succeeded', 'at': utc_now(), 'signature': signature,
                  'domain': domain, 'documents': len(ids), 'corpus_path': str(source),
                  'corpus_sha256': corpus_sha, 'identity_hash_seconds': identity_seconds,
                  'corpus_read_seconds': corpus_read_seconds,
                  'index_build_save_seconds': build_save_seconds,
                  'build_scope': '向 LexicalIndex 构造函数传入完整语料：计算语料指纹、包装已初始化 JVM 的分析器、按官方实现分析并构建索引、原子保存 joblib、建立文档 ID 查找表',
                  'java_initialization_seconds': 0.0,
                  'java_note': '进程 JVM 已初始化；启动耗时在汇总 runtime 中单独记录一次',
                  'verification': verification,
                  'domain_elapsed_seconds': time.perf_counter() - started,
                  'interpretation': '独立执行的全新 CPU 重建计时，不代表原始实验的建索引耗时',
                  'gpu_used': False}
        C.dump(done, record)
        C.dump(folder / 'status.json', {'status': 'succeeded', 'at': utc_now(), 'signature': signature})
        print(json.dumps({'domain': domain, 'documents': len(ids),
                          'corpus_read_seconds': corpus_read_seconds,
                          'index_build_save_seconds': build_save_seconds,
                          'verification_seconds': verification['verification_seconds'],
                          'exact_verification': True}), flush=True)
        return record
    except Exception as error:
        C.dump(folder / 'status.json', {'status': 'failed', 'at': utc_now(),
                                       'signature': signature, 'error': repr(error)})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=C.DEFAULT_ROOT, help='已有实验根目录，原索引只读')
    p.add_argument('--benchmark-dir', type=Path, help='独立计时输出目录，须位于 root/timing 下')
    p.add_argument('--domains', nargs='+', default=C.config()['domains'], help='需要重建的域；默认全部 11 域')
    p.add_argument('--resume', action='store_true', help='重新验证已成功的域，并继续尚未开始的域')
    args = p.parse_args()
    args.root = args.root.resolve()
    benchmark = (args.benchmark_dir or args.root / 'timing/lexical-index-rebuild-v1').resolve()
    assert benchmark != args.root and benchmark.is_relative_to(args.root / 'timing'), '输出必须是 root/timing 下的新子目录'
    assert len(args.domains) == len(set(args.domains)), '域列表不能重复'
    assert set(args.domains) <= set(C.config()['domains']), '域列表包含配置以外的未知域'
    # 本实验不导入 GPU 库，也不访问 CUDA 设备。
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    started = time.perf_counter()
    benchmark.mkdir(parents=True, exist_ok=True)
    common = {'script_sha256': C.sha(__file__), 'lexical_index_source_sha256': C.fingerprint(inspect.getsource(C.LexicalIndex)),
              'official_baseline_sha256': C.sha(C.REPO / 'vendor/starter_kit/official_baseline.py'),
              'config_sha256': C.sha(C.REPO / 'configs/method_sweep.json'),
              'python': sys.version, 'platform': platform.platform(),
              'git_sha': subprocess.check_output(['git', '-C', str(C.REPO), 'rev-parse', 'HEAD'], text=True).strip(),
              'command': sys.argv, 'domains': args.domains,
              'thread_environment': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
              'gpu_used': False}
    runtime = initialize_runtime()
    # 与索引源码无关的 Git 提交不使已精确验证的缓存身份失效。
    signature = C.fingerprint({k: common[k] for k in ('script_sha256', 'lexical_index_source_sha256',
                                                       'official_baseline_sha256', 'config_sha256', 'domains')})
    C.dump(benchmark / 'invocation.json', {**common, 'runtime': runtime, 'at': utc_now()})
    records = [run_domain(args, benchmark, domain, signature) for domain in args.domains]
    all_domains = set(args.domains) == set(C.config()['domains'])
    documents = sum(r['documents'] for r in records)
    if all_domains:
        assert documents == 507141, ('固定完整语料的文档总数与预期不一致', documents)
    result = {**common, 'status': 'succeeded', 'at': utc_now(), 'runtime': runtime,
              'all_11_domains': all_domains, 'documents': documents,
              'total_corpus_read_seconds': sum(r['corpus_read_seconds'] for r in records),
              'total_index_build_save_seconds': sum(r['index_build_save_seconds'] for r in records),
              'total_verification_seconds': sum(r['verification']['verification_seconds'] for r in records),
              'invocation_elapsed_seconds': time.perf_counter() - started,
              'domains': {r['domain']: r for r in records},
              'interpretation': '本实验独立执行全库 CPU 词法索引重建并精确核对。历史原始建索引耗时未记录，不能用本次计时推断或冒充。',
              'resume_note': '各域重建耗时取自本实验首次成功时保存的记录；续跑仅计重新验证时间，另行保存。'}
    C.dump(benchmark / 'summary.json', result)
    print(json.dumps({'status': 'succeeded', 'documents': documents,
                      'total_index_build_save_seconds': result['total_index_build_save_seconds'],
                      'summary': str(benchmark / 'summary.json')}), flush=True)


if __name__ == '__main__':
    main()
