"""Read-only P0 checks and reproducible split/input manifests; no dev generation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import subprocess
from common.base import DATA, REPO, config, corpus, dump, fingerprint, partition, queries, sha, model_path
from common.round2 import CONFIG, settings, root


def main():
    from transformers import AutoTokenizer
    from methods.neural import query_ids, DIVER_PREFIX
    cfg = settings()
    tok = AutoTokenizer.from_pretrained(model_path('diver'), local_files_only=True)
    report = {'git_sha': subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'config_sha': sha(CONFIG), 'gpu': subprocess.check_output(['nvidia-smi'],text=True), 'domains': {}}
    totals = {'documents': 0, 'fit': 0, 'valid': 0}
    for domain in config()['domains']:
        rows = queries(domain, 'train')
        split = partition(rows, 42, .2)
        assert not set(split['train_conversations']) & set(split['valid_conversations'])
        ids, _ = corpus(domain)
        counts = {'documents': len(ids), 'fit': len(split['train']), 'valid': len(split['valid'])}
        for key in totals:
            totals[key] += counts[key]
        token_checks = []
        for row in rows:
            old, old_stat = query_ids(tok, [row], 1024, DIVER_PREFIX)
            new, new_stat = query_ids(tok, [row], 2048, DIVER_PREFIX)
            token_checks.append({'topic': row['topic'], 'identical':old['input_ids'].tolist()==new['input_ids'].tolist(),
                                 'old': old_stat[0], 'new': new_stat[0]})
        old_root = REPO/cfg['old_root']
        complete = json.loads((old_root/domain/'encodings/diver/complete.json').read_text())
        assert complete['count'] == len(ids)
        report['domains'][domain] = {**counts, 'split': split, 'train_inputs_sha': fingerprint(rows),
               'corpus_sha': sha(DATA/domain/'documents.jsonl'), 'token_checks': token_checks,
               'old_index_fingerprint': complete['fingerprint']}
        print(f'P0 {domain} {counts}', flush=True)
    assert totals == {'documents':507141,'fit':1685,'valid':428}, totals
    report['totals'] = totals
    dump(root()/'manifests/preflight.json', report)
    print('P0 COMPLETE', totals, flush=True)


if __name__ == '__main__':
    main()
