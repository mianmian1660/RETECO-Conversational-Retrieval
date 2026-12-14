"""汇总全域实际计时的产物，并逐项核对测量条件确实一致。

run_all_timing.sh 只是把每个域、每个策略的 jar 一样的结果落到磁盘；
真正保证“这些数字可以横向比较”的是本脚本的断言：
- 同一域内 7 个策略必须用完全相同的 16 个话题、相同顺序；
- 各策略的调用轮数必须严格是 0 / 16 / 8（对应零调用、全量、半预算）；
- GPU 号必须等于域序号对 2 取模，保证两卡各跑一半；
- 每行改写记录里的批量、模型修订、解码参数必须和冻结配置一致；
- 热阶段耗时不能超过冷启动总耗时。

全部通过后，产出按域等权平均的 summary.json。

用法：
    python src/evaluation/timing.py --root runs/final/timing_all_domains
"""

import sys
import argparse
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 计时协议固定的两个量：每域抽样话题数与生成批量。
SAMPLE_TOPICS = 16
GENERATION_BATCH = 8

STRATEGIES = ['current', 'history', 'rewrite', 'random', 'confidence', 'logistic', 'ablation']
DECODING_KEYS = ('temperature', 'top_p', 'max_tokens', 'seed')


def parse_args():
    parser = argparse.ArgumentParser(description='校验并汇总全域实际计时产物。')
    parser.add_argument('--root', type=Path, required=True, help='计时产物根目录')
    return parser.parse_args()


def expected_calls(strategy):
    """该策略按设计应该发起多少次改写调用。"""
    if strategy in ('current', 'history'):
        return 0
    if strategy == 'rewrite':
        return SAMPLE_TOPICS
    return SAMPLE_TOPICS // 2


def check_domain(root, domain, index, strategy, config):
    """核对一个域一个策略的计时与改写记录，返回 (timing, 本策略的改写行)。"""
    directory = root / domain / strategy
    timing = json.loads((directory / 'timing.json').read_text())
    pre = json.loads((directory / 'pre.json').read_text())
    calls = expected_calls(strategy)

    assert len(pre['topics']) == len(set(pre['topics'])) == SAMPLE_TOPICS, \
        f'{domain}/{strategy}: 抽样话题数不是 {SAMPLE_TOPICS} 或存在重复'
    assert timing['calls'] == len(pre['selected']) == calls, \
        f'{domain}/{strategy}: 实际调用数与协议不符'
    assert timing['domain'] == domain and timing['strategy'] == strategy, \
        f'{domain}/{strategy}: timing.json 里的域/策略名对不上'
    assert timing['gpu'] == index % 2, f'{domain}/{strategy}: GPU 分配不符合按域交替'
    assert timing['topics'] == SAMPLE_TOPICS and timing['generation_batch'] == GENERATION_BATCH, \
        f'{domain}/{strategy}: 话题数或生成批量与协议不符'
    assert 0 <= timing['warm_stage_seconds'] <= timing['cold_end_to_end_seconds'], \
        f'{domain}/{strategy}: 热阶段耗时超过冷启动总耗时'

    rewrite_file = directory / 'rewrites.jsonl'
    rows = ([json.loads(line) for line in rewrite_file.read_text().splitlines()]
            if rewrite_file.exists() else [])
    assert len(rows) == len({row['topic'] for row in rows}) == calls, \
        f'{domain}/{strategy}: 改写记录条数不对或话题重复'
    assert {row['topic'] for row in rows} == set(pre['selected']), \
        f'{domain}/{strategy}: 改写记录与选择清单不一致'
    assert sum(not row['parse_ok'] for row in rows) == timing['parse_failures'], \
        f'{domain}/{strategy}: 解析失败数与记录不符'

    for row in rows:
        assert row['gpu'] == str(index % 2), f'{domain}/{strategy}: 改写记录的实际卡号不符'
        assert row['configured_batch_size'] == GENERATION_BATCH, \
            f'{domain}/{strategy}: 改写记录的批量配置不符'
        assert row['model_revision'] == config['model_revision'], \
            f'{domain}/{strategy}: 模型修订号不符'
        assert row['decoding'] == {key: config[key] for key in DECODING_KEYS}, \
            f'{domain}/{strategy}: 解码参数与冻结配置不符'

    return timing, rows


def main():
    args = parse_args()
    config = json.loads(Path('configs/frozen_selective.json').read_text())
    domains = config['domains']

    results = {}
    generation_prompts = 0
    warmup_prompts = 0

    for index, domain in enumerate(domains):
        results[domain] = {}
        reference_topics = None
        for strategy in STRATEGIES:
            timing, rows = check_domain(args.root, domain, index, strategy, config)

            # 同域内所有策略必须落在同一批话题上，否则耗时不可比。
            topics = json.loads((args.root / domain / strategy / 'pre.json').read_text())['topics']
            if reference_topics is None:
                reference_topics = topics
            assert topics == reference_topics, (domain, strategy, '不同策略用了不同的计时样本')

            results[domain][strategy] = timing
            generation_prompts += len(rows)
            warmup_prompts += int(expected_calls(strategy) > 0)

    macro = {}
    for strategy in STRATEGIES:
        values = [results[domain][strategy] for domain in domains]
        macro[strategy] = {
            'calls_per_domain': values[0]['calls'],
            'calls_total': sum(value['calls'] for value in values),
            'warm_seconds_per_16_topics': (
                sum(value['warm_stage_seconds'] for value in values) / len(values)),
            'cold_seconds_per_16_topics': (
                sum(value['cold_end_to_end_seconds'] for value in values) / len(values)),
            'parse_failures': sum(value['parse_failures'] for value in values),
        }

    summary = {
        'code_sha': (args.root / 'code-sha.txt').read_text().strip(),
        'validated_measurements': len(domains) * len(STRATEGIES),
        'sample_topics': len(domains) * SAMPLE_TOPICS,
        'generation_prompts': generation_prompts,
        'warmup_prompts': warmup_prompts,
        'domains': results,
        'macro': macro,
    }
    (args.root / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: value for key, value in summary.items() if key != 'domains'}, indent=2))


if __name__ == '__main__':
    main()
