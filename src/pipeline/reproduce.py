"""用冻结参数重新训练低成本 NB，并逐项核验完整 dev 的原始分数/排序。"""

import sys
from pathlib import Path
import json
import time
import joblib
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common.base as C
from methods.classical import base, load_data, training_pairs


def main():
    args = C.parser(__doc__).parse_args()
    C.require_frozen(args.root, 'dev')
    started = time.time()
    out = base(args.root)
    frozen = json.loads((out / 'frozen.json').read_text())
    train = load_data(args, 'train', refit=True)
    _, x, y = training_pairs(train, refit=True)
    parameter = frozen['methods']['01_nb']['parameter']
    model = make_pipeline(StandardScaler(), GaussianNB(var_smoothing=parameter))
    model.fit(x, y)
    saved = joblib.load(out / '01_nb.final.joblib')
    for name in ('theta_', 'var_', 'class_prior_'):
        np.testing.assert_array_equal(getattr(model[-1], name), getattr(saved[-1], name))
    dev = load_data(args, 'dev')
    largest, queries = 0., 0
    for domain, item in dev.items():
        original = C.read_run(C.run_path(args.root, domain, 'dev', '01_nb'))
        rebuilt = {}
        for qi, row in enumerate(item['rows']):
            scores = model.predict_proba(item['arrays']['features'][qi])[:, 1]
            docs = [item['ids'][di] for di in item['arrays']['candidates'][qi]]
            pairs = C.ranked(scores, docs)
            assert [d for d, _ in pairs] == [d for d, _ in original[row['topic']]]
            largest = max(largest, float(np.max(np.abs(np.asarray([s for _, s in pairs])-
                                                        np.asarray([s for _, s in original[row['topic']]])))))
            rebuilt[row['topic']] = pairs
            queries += 1
        C.write_run(args.root/'reproduce/01_nb'/f'{domain}.trec', rebuilt)
    assert largest < 1e-12
    C.dump(args.root/'reproduce/01_nb/verified.json',
           {'queries':queries, 'max_raw_score_difference':largest,
            'frozen_parameter':parameter, 'train_pairs':len(y),
            'scope':'refit from all official train with frozen settings; full dev predictions rebuilt from saved lexical features',
            'seconds':time.time()-started, 'selected_sha':C.sha(out/'frozen.json')})
    C.metadata(args.root,'reproduce-nb',started,queries=queries,max_difference=largest)
    print('REBUILT AND VERIFIED',queries,largest)


if __name__ == '__main__':
    main()
