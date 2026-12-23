"""BGE-0928 分词模板与特殊符号边界（移植自团队固定快照 retrieval25_tokens.py）。

做什么：
- 解析快速分词器真实的单序列特殊符号模板（Qwen 系 Rust 后处理器会追加 EOS，
  但 Python 继承接口可能是 no-op）；
- 校验“带特殊符号后的分块 == 原生 truncation 结果”；
- 提供 with_special_tokens() 供查询与文档分块共享同一 token 预算。

输入输出：仅依赖 tokenizer 对象与 token id 列表，不联网、不加载模型。
关键约束：未知后处理器必须显式报错，禁止静默改变池化/预算。
"""
from __future__ import annotations

import json


def special_template(tokenizer):
    """返回 (before_ids, after_ids)；小样本/慢分词器返回 None 走原生接口。"""
    backend = getattr(tokenizer, 'backend_tokenizer', None)
    if backend is None:
        return None
    processor = backend.post_processor
    state = json.loads(processor.__getstate__()) if processor is not None else None
    templates = []

    def visit(node):
        if node is None:
            return
        kind = node['type']
        if kind == 'Sequence':
            for child in node['processors']:
                visit(child)
        elif kind == 'TemplateProcessing':
            templates.append(node)
        elif kind != 'ByteLevel':
            raise ValueError('Unsupported tokenizer post-processor: ' + kind)

    visit(state)
    if len(templates) > 1:
        raise ValueError('Multiple special-token templates')
    before, after = [], []
    if templates:
        template = templates[0]
        target = before
        sequences = 0
        for item in template['single']:
            if 'Sequence' in item:
                if item['Sequence']['id'] != 'A' or sequences:
                    raise ValueError('Unsupported single-sequence template')
                sequences += 1
                target = after
            elif 'SpecialToken' in item:
                target.extend(
                    template['special_tokens'][item['SpecialToken']['id']]['ids']
                )
            else:
                raise ValueError('Unknown special-token template item')
        if sequences != 1:
            raise ValueError('Missing sequence in tokenizer template')
    if len(before) + len(after) != tokenizer.num_special_tokens_to_add(False):
        raise ValueError('Special-token budget disagrees with actual post-processor')
    return before, after


def with_special_tokens(tokenizer, ids):
    """按真实模板包裹单序列 token id。"""
    template = special_template(tokenizer)
    if template is None:
        return tokenizer.build_inputs_with_special_tokens(list(ids))
    before, after = template
    return before + list(ids) + after


def validate_tokenizer(tokenizer, max_length: int = 512):
    """校验首块/短文本/长文本的带特殊符号截断与原生 tokenizer 完全一致。"""
    if getattr(tokenizer, 'truncation_side', 'right') != 'right':
        raise ValueError('分块协议要求 right truncation')
    capacity = int(max_length) - tokenizer.num_special_tokens_to_add(False)
    if capacity <= 0:
        raise ValueError('max_length 小于特殊符号数量')
    checks = ('short example', 'word ' * 2000, '中文 test 123\n' * 300)
    for text in checks:
        raw = tokenizer.encode(text, add_special_tokens=False)
        expected = tokenizer(text, truncation=True, max_length=max_length)['input_ids']
        if with_special_tokens(tokenizer, raw[:capacity]) != expected:
            raise ValueError('First-block tokenization disagrees with native tokenizer')
    return {
        'special_tokens': tokenizer.num_special_tokens_to_add(False),
        'template': special_template(tokenizer),
        'max_length': int(max_length),
    }
