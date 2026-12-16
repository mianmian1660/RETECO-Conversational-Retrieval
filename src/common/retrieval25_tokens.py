"""Apply the pinned fast tokenizer's real single-sequence special-token template.

Qwen2TokenizerFast.build_inputs_with_special_tokens is a no-op even when its
Rust post-processor appends EOS. Parsing that public serialized template avoids
decoding/re-tokenizing windows and preserves exact raw token boundaries.
Unknown post-processors fail explicitly instead of silently changing pooling.
"""
import json

def special_template(tokenizer):
    backend = getattr(tokenizer, 'backend_tokenizer', None)
    if backend is None:
        # Small test tokenizers and slow tokenizers use their native API.
        return None
    processor = backend.post_processor
    state = json.loads(processor.__getstate__()) if processor is not None else None
    templates = []
    def visit(node):
        if node is None: return
        kind = node['type']
        if kind == 'Sequence':
            for child in node['processors']: visit(child)
        elif kind == 'TemplateProcessing': templates.append(node)
        elif kind != 'ByteLevel':
            raise ValueError('Unsupported tokenizer post-processor: '+kind)
    visit(state)
    if len(templates) > 1: raise ValueError('Multiple special-token templates')
    before, after = [], []
    if templates:
        template = templates[0]; target = before; sequences = 0
        for item in template['single']:
            if 'Sequence' in item:
                if item['Sequence']['id'] != 'A' or sequences:
                    raise ValueError('Unsupported single-sequence template')
                sequences += 1; target = after
            elif 'SpecialToken' in item:
                target.extend(template['special_tokens'][item['SpecialToken']['id']]['ids'])
            else: raise ValueError('Unknown special-token template item')
        if sequences != 1: raise ValueError('Missing sequence in tokenizer template')
    if len(before)+len(after) != tokenizer.num_special_tokens_to_add(False):
        raise ValueError('Special-token budget disagrees with actual post-processor')
    return before, after

def with_special_tokens(tokenizer, ids):
    template = special_template(tokenizer)
    if template is None: return tokenizer.build_inputs_with_special_tokens(list(ids))
    before, after = template
    return before+list(ids)+after

def validate_tokenizer(tokenizer):
    if tokenizer.truncation_side != 'right':
        raise ValueError('First-block protocol requires right truncation')
    capacity = 512-tokenizer.num_special_tokens_to_add(False)
    for text in ('short example', 'word '*2000, '中文 test 123\n'*300):
        raw = tokenizer.encode(text, add_special_tokens=False)
        expected = tokenizer(text, truncation=True, max_length=512)['input_ids']
        if with_special_tokens(tokenizer, raw[:capacity]) != expected:
            raise ValueError('First-block tokenization disagrees with native tokenizer')
    return {'special_tokens':tokenizer.num_special_tokens_to_add(False),
            'template':special_template(tokenizer)}
