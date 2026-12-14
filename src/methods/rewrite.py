"""用作者权重改写 RETECO 追问（生成后端为 Transformers）。

为什么不用作者仓库的推理入口：那个入口会自己设置可见卡号并覆盖调用方的分配，
而本项目要求“一卡一进程、由调用方钉住物理卡”。所以这里只从作者文件里
用 ast 读出 INSTRUCTION 常量，其余生成流程用服务器已有的 Transformers 环境跑。

一次运行只处理一个域的一个分片（--shard/--shards 做轮次级切分），
结果按行追加写入 --out，天然支持中断后重跑：已完成的轮次会先核对
输入哈希、模型修订、批量配置和解码参数，全部一致才跳过。

用法（由 run_track2.sh 调用，这里给出手动形式）：
    CUDA_VISIBLE_DEVICES=0 python src/methods/rewrite.py \
        --domain biology --split train --out runs/expanded/train/biology/rewrites.0.jsonl \
        --shard 0 --shards 2 --batch-size 32
"""

import sys
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 上下文里保留的历史问答条数上限来自作者提示词，这里只做编号，不改内容。
HISTORY_MARKER = re.compile(r'^([QA]):', flags=re.M)
REWRITE_PATTERN = re.compile(r'<rewrite>(.*?)</rewrite>', re.S)
THINK_PATTERN = re.compile(r'<think>(.*?)</think>', re.S)

NO_HISTORY = 'No previous conversation.'
MAX_REWRITE_TOKENS = 512
WARMUP_TOKENS = 8
DECODING_KEYS = ('temperature', 'top_p', 'max_tokens', 'seed')


def parse_args():
    parser = argparse.ArgumentParser(description='用 ConvSearch-R1 权重改写指定域/划分的追问。')
    parser.add_argument('--domain', required=True, help='RETECO 域，如 biology')
    parser.add_argument('--split', choices=['train', 'dev'], default='train', help='数据划分')
    parser.add_argument('--out', type=Path, required=True, help='改写结果 jsonl（可追加续跑）')
    parser.add_argument('--shard', type=int, default=0, help='当前分片序号')
    parser.add_argument('--shards', type=int, default=2, help='分片总数')
    parser.add_argument('--limit', type=int, help='只处理前 N 轮，调试用')
    parser.add_argument('--conversations', type=int, help='只处理前 N 段对话，冒烟用')
    parser.add_argument('--topics', type=Path, help='只处理这些话题 id（JSON 数组）')
    parser.add_argument('--warmup', action='store_true', help='先跑一次 8 token 的预热')
    parser.add_argument('--batch-size', type=int, default=8, help='生成批量')
    return parser.parse_args()


def load_instruction():
    """用 ast 从作者文件里取 INSTRUCTION，避免 import 带来的副作用（含 CUDA 设置）。"""
    tree = ast.parse(Path('vendor/convsearch/infer.py').read_text())
    return next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == 'INSTRUCTION'
                for target in node.targets)
    )


def format_context(history):
    """把历史重排成 Q1:/A1: 形式；只给历史编号，当前答案和 gold 不进入提示。"""
    if history == NO_HISTORY:
        history = ''

    counter = {'Q': 0, 'A': 0}

    def number(match):
        key = match[1]
        counter[key] += 1
        return f'{key}{counter[key]}:'

    return HISTORY_MARKER.sub(number, history)


def build_samples(conversations, instruction):
    """把每段对话的每一轮展开成一条待生成样本（提示 + 输入指纹）。"""
    samples = []
    for conversation in conversations:
        for turn in conversation['turns']:
            prompt = instruction.format(
                context=format_context(turn.get('conversation_history', '')),
                query=turn['query'],
            )
            samples.append({
                'topic': f"{conversation['id']}_turn_{turn['turn_id']}",
                'prompt': prompt,
                'input_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
            })
    return samples


def load_done(path):
    """读回已完成的轮次，用于断点续跑。"""
    if not path.exists():
        return {}
    return {json.loads(line)['topic']: json.loads(line) for line in path.read_text().splitlines()}


def check_cached(sample, done, config, batch_size):
    """已完成的轮次必须与本次配置完全一致，否则说明缓存不能复用。"""
    old = done[sample['topic']]
    assert old.get('configured_batch_size', 8) == batch_size, \
        '批量配置变了，请换一个新的输出路径'
    assert old['input_sha256'] == sample['input_sha256'] and \
        old['model_revision'] == config['model_revision'], '提示或模型修订变了，请换新的输出路径'
    assert old['decoding'] == {key: config[key] for key in DECODING_KEYS}, \
        '解码参数变了，请换一个新的输出路径'


def batch_seed_for(batch, seed):
    """按批内容派生种子：同样输入必得同样输出，重跑也能对上。"""
    joined = ''.join(sample['input_sha256'] for sample in batch) + str(seed)
    return int(hashlib.sha256(joined.encode()).hexdigest()[:8], 16)


def parse_generation(raw):
    """从模型输出里抽 <think> 与 <rewrite>，两者齐备且非空才算解析成功。"""
    rewrite = REWRITE_PATTERN.search(raw)
    think = THINK_PATTERN.search(raw)
    ok = bool(rewrite and think and rewrite[1].strip())
    # 注意用 split(' ') 而不是 split()：保持与历史产物一致的空格切分口径。
    text = ' '.join(rewrite[1].split(' ')[:MAX_REWRITE_TOKENS]) if ok else None
    return text, ok


def main():
    args = parse_args()
    # 每个进程必须被显式钉在一张物理卡上，避免两张卡抢同一张。
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('0', '1'), \
        '必须显式设置 CUDA_VISIBLE_DEVICES=0 或 1'

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)

    config = json.loads(Path('configs/selective.json').read_text())
    code_sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    instruction = load_instruction()

    data = Path.home() / 'datasets/reteco/track2_recor' / args.domain / f'benchmark_{args.split}.json'
    conversations = json.loads(data.read_text())
    if args.conversations:
        conversations = conversations[:args.conversations]

    samples = build_samples(conversations, instruction)

    if args.topics:
        selected = set(json.loads(args.topics.read_text()))
        samples = [sample for sample in samples if sample['topic'] in selected]
        assert len(samples) == len(selected), '请求的话题在数据里找不到'
    if args.limit:
        samples = samples[:args.limit]

    # 轮次级分片：不同进程拿互不重叠的轮次，按固定步长切。
    samples = samples[args.shard::args.shards]

    args.out.parent.mkdir(parents=True, exist_ok=True)

    # 断点续跑：先读已有结果，核对配置是否仍然兼容。
    done = load_done(args.out)
    for sample in samples:
        if sample['topic'] in done:
            check_cached(sample, done, config, args.batch_size)

    batches = [samples[i:i + args.batch_size] for i in range(0, len(samples), args.batch_size)]
    batches = [batch for batch in batches if any(sample['topic'] not in done for sample in batch)]
    if not batches:
        return  # 全部已完成，没必要加载模型

    model_path = str(Path.home() / 'models/ConvSearch-R1-TopiOCQA')
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left', local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()

    if args.warmup:
        # 预热不进计时：先把首个提示喂一遍，让 CUDA 完成上下文与 kernel 初始化。
        warm_prompt = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': samples[0]['prompt']}],
            tokenize=False, add_generation_prompt=True)
        warm_inputs = tokenizer(warm_prompt, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            model.generate(**warm_inputs, max_new_tokens=WARMUP_TOKENS, do_sample=False,
                           pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()

    # 追加写：每写完一条就 flush，进程被杀也不丢已完成的轮次。
    with args.out.open('a') as handle:
        for batch in batches:
            seed = batch_seed_for(batch, config['seed'])
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()

            started = time.perf_counter()
            prompts = [
                tokenizer.apply_chat_template([{'role': 'user', 'content': sample['prompt']}],
                                              tokenize=False, add_generation_prompt=True)
                for sample in batch
            ]
            inputs = tokenizer(prompts, return_tensors='pt', padding=True).to('cuda')
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=config['temperature'],
                    top_p=config['top_p'],
                    top_k=0,
                    max_new_tokens=config['max_tokens'],
                    pad_token_id=tokenizer.eos_token_id,
                )
            torch.cuda.synchronize()
            # 只解码新生成的部分，prompt 长度按本批 padding 后的宽度算。
            outputs = tokenizer.batch_decode(
                generated[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            elapsed = time.perf_counter() - started

            for sample, raw in zip(batch, outputs):
                if sample['topic'] in done:
                    continue  # 同一批里可能混有续跑前就完成的轮次
                rewrite, ok = parse_generation(raw)
                sample.update(
                    code_sha=code_sha,
                    script_sha256=script_sha,
                    configured_batch_size=args.batch_size,
                    batch_seed=seed,
                    gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                    gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    torch_version=torch.__version__,
                    engine='transformers',
                    raw=raw,
                    rewrite=rewrite,
                    parse_ok=ok,
                    batch_seconds=elapsed,
                    batch_size=len(batch),
                    model_revision=config['model_revision'],
                    decoding={key: config[key] for key in DECODING_KEYS},
                )
                handle.write(json.dumps(sample) + '\n')
                handle.flush()


if __name__ == '__main__':
    main()
