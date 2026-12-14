"""完整内部验证之后冻结；缺方法、缺领域或不完整索引时拒绝放行 dev。"""

import sys
import argparse
import json
from pathlib import Path
import subprocess
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.base import REPO, config, dump, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=REPO / 'runs/method-sweep-20261202')
    p.add_argument('--validation-report', type=Path)
    p.add_argument('--selection', type=Path, required=True)
    a = p.parse_args()
    frozen_path = a.root / 'manifests/frozen.json'
    assert not frozen_path.exists(), '冻结不可覆盖；实现修复须单独记录并重跑受影响结果'
    report_path = a.validation_report or a.root / 'metrics/valid.json'
    report = json.loads(report_path.read_text())
    # 审计入口必须使用严格完整模式；具体结构同时保存，便于检查冻结依据。
    assert report['complete'], '验证结果不完整'
    expected = set(config()['methods']) | {'b0', 'b1', 'b2'}
    from  evaluation.audit import domain_data, read_checked
    from  common.base import corpus
    from scipy import sparse
    index_audit = {}
    for domain in config()['domains']:
        docs, rows, gold, _ = domain_data(domain, 'valid')
        for method in expected:
            read_checked(a.root / domain / 'valid' / f'{method}.trec', docs, gold)
        for model in ('diver', 'splade'):
            folder = a.root / domain / 'encodings' / model
            index = json.loads((folder / 'complete.json').read_text())
            assert index['count'] == len(docs), (domain, model, '未编码全库')
            assert json.loads((folder / 'ids.json').read_text()) == corpus(domain)[0], (domain, model, '文档次序不一致')
            rows, zeros = 0, 0
            norm_min, norm_max = float('inf'), 0.
            for shard in index['shards']:
                suffix = 'npy' if model == 'diver' else 'npz'
                vector_path = folder / f'docs-{shard["begin"]:07d}.{suffix}'
                assert sha(vector_path) == shard['sha256'], vector_path
                values = np.load(vector_path) if model == 'diver' else sparse.load_npz(vector_path)
                assert values.shape[0] == shard['count']
                assert np.isfinite(values if model == 'diver' else values.data).all(), (vector_path, '非有限向量')
                rows += values.shape[0]
                if model == 'diver':
                    norms = np.linalg.norm(values.astype(np.float32), axis=1)
                    zeros += int((norms == 0).sum())
                    nonzero = norms[norms > 0]
                    if len(nonzero):
                        assert np.allclose(nonzero, 1., atol=.002, rtol=0), (vector_path, '未归一化')
                        norm_min, norm_max = min(norm_min,float(nonzero.min())), max(norm_max,float(nonzero.max()))
                else:
                    assert (values.data >= 0).all(), (vector_path, 'SPLADE负激活')
                    zeros += int((np.diff(values.indptr) == 0).sum())
            assert rows == len(docs)
            index_audit[domain+'-'+model] = {'rows':rows,'zero_vectors':zeros,'all_finite':True,
                'ids_match_source_order':True,'all_shard_hashes_verified':True,
                'nonzero_norm_range':[norm_min,norm_max] if model == 'diver' and norm_max else None}
    dump(a.root/'manifests/index_audit.json',index_audit)
    selection = json.loads(a.selection.read_text())
    reranker_numeric = {}
    for domain in config()['domains']:
        numeric_path = a.root/domain/'valid/15_qwenrerank.numeric.json'
        numeric = json.loads(numeric_path.read_text())
        assert numeric['candidate_count'] == 100 and numeric['allclose'] and numeric['same_order']
        assert numeric['dtype'] == 'float32' and not numeric['tf32']
        reranker_numeric[domain] = {'path':str(numeric_path),'sha256':sha(numeric_path),
                                   'max_abs_diff':numeric['max_abs_diff']}
    probe_path = a.root/'numerical_probe/bf16-stable-position-v1/summary.json'
    probe = json.loads(probe_path.read_text())
    assert probe['complete'] and probe['cases'] == 22
    rm3_path = a.root / 'classical/rm3.frozen.json'
    rm3 = json.loads(rm3_path.read_text())
    for method, settings in selection['methods'].items():
        if method in config()['methods']:
            assert abs(report['macro'][method]['ndcg_cut_10'] - settings['validation_ndcg10']) < 1e-12, (method, '选定checkpoint与独立复算不一致')
    assert abs(report['macro']['07_rm3']['ndcg_cut_10'] - rm3['validation_ndcg10']) < 1e-12
    sources = {str(p.relative_to(REPO)): sha(p) for p in sorted((REPO / 'src').rglob('*.py'))}
    record = {'frozen_at': time.time(), 'code_sha': subprocess.check_output(
        ['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
        'config_sha': sha(REPO / 'configs/method_sweep.json'), 'source_hashes': sources,
        'selection_path': str(a.selection), 'selection_sha256': sha(a.selection),
        'selection': selection, 'validation_path': str(report_path),
        'matched_budget_ablations': {
            '05_dan_no_interaction_matched': {
                **{k:v for k,v in selection['methods']['05_dan'].items() if k != 'validation_ndcg10'},
                'no_interaction':True, 'derived_from':'05_dan', 'validation_ndcg10':None, 'new_tuning':False},
            '06_bigru_no_current_matched': {
                **{k:v for k,v in selection['methods']['06_bigru'].items() if k != 'validation_ndcg10'},
                'no_current':True, 'derived_from':'06_bigru', 'validation_ndcg10':None, 'new_tuning':False},
        },
        'reranker_numeric_policy': {'dtype':'float32','tf32':False,'cudnn_tf32':False,
            'position_ids':'attention_mask.cumsum(-1)-1; padding0', 'batch_size':8,
            'identical_token_inputs':'score exact complete token equivalence once and broadcast to every candidate ID',
            'validation_all100_consistency':reranker_numeric,
            'bf16_probe_sha256':sha(probe_path),
            'bf16_probe_cases':probe['cases'], 'bf16_probe_passed':probe['passed_cases'],
            'selection_criterion':'numerical consistency on train-heldout input; no retrieval quality tuning'},
        'validation_sha256': sha(report_path),
        'rm3_selection': rm3, 'rm3_selection_sha256': sha(rm3_path),
        'data_manifest_sha256': sha(a.root / 'manifests/data.json'),
        'split_manifest_sha256': sha(a.root / 'manifests/splits.json'),
        'index_audit_sha256': sha(a.root / 'manifests/index_audit.json'),
        'pretrained_policy': 'singleton fixed configurations specified before validation; no dev tuning',
        'models': config()['models'], 'dev_status': 'not yet evaluated in this sweep',
        'exploratory_note': 'earlier dev analysis informed method motivation; this is not a blind test'}
    dump(frozen_path, record)
    assert json.loads(frozen_path.read_text()) == record, '冻结记录未正确发布'
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
