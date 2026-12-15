"""Contract section 2: fixed task text, data tags, and the PW author template."""
import pytest

import test_round3_support  # noqa: F401 - puts ``src`` on sys.path
from methods import round3_prompts as prompts


class ChatTokenizer:
    """Minimal chat template: exposes which system/user text was selected."""

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False):
        self.calls.append({'messages': messages, 'tokenize': tokenize,
                           'enable_thinking': enable_thinking})
        text = (f"<|system|>{messages[0]['content']}</|system|>"
                f"<|user|>{messages[1]['content']}</|user|><|assistant|>")
        if tokenize:
            return [len(part) for part in text.split('<|')]
        return text

    def encode(self, text, add_special_tokens=False):
        return [len(piece) for piece in text.split()] or [0]

    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(str(value) for value in ids)


ROW = {'query': 'Who wrote it?', 'history': '', 'conversation': 'c1', 'depth': 0}


def test_native_messages_use_fixed_task_and_data_tags():
    messages = prompts.build_messages(ROW, 'a passage', template='native')
    assert messages[0]['content'] == prompts.TASK
    assert '<current_question>' in messages[1]['content']
    assert '<passage>' in messages[1]['content']
    assert '<conversation_history>' not in messages[1]['content']


def test_native_messages_include_history_when_present():
    row = dict(ROW, history='previous turn')
    messages = prompts.build_messages(row, 'a passage', template='native')
    user = messages[1]['content']
    assert '<conversation_history>\nprevious turn\n</conversation_history>' in user


def test_author_template_moves_history_into_the_query_field():
    row = dict(ROW, history='previous turn')
    messages = prompts.build_messages(row, 'a passage', template='author')
    assert messages[0]['content'] == prompts.AUTHOR_SYSTEM
    user = messages[1]['content']
    assert user.startswith('Given a query, determine if the document is relevant.')
    assert 'Conversation history:\nprevious turn' in user
    assert 'Current question:\nWho wrote it?' in user
    assert 'Document: a passage' in user
    # The author template never uses the round-three data tags.
    assert '<passage>' not in user


def test_author_template_without_history_keeps_question_label():
    messages = prompts.build_messages(ROW, 'a passage', template='author')
    assert 'Conversation history:' not in messages[1]['content']
    assert 'Current question:\nWho wrote it?' in messages[1]['content']


def test_prompt_hash_tracks_template_and_version():
    assert prompts.prompt_sha('native') == prompts.PROMPT_SHA
    assert prompts.prompt_sha('author') != prompts.prompt_sha('native')
    spec = prompts._prompt_spec('author')
    assert spec['template'] == 'author'
    assert spec['task'] == prompts.TASK
    assert spec['labels'] == ['Yes', 'No']
    assert spec['answer_boundary'] == 'first token after native chat-template generation prompt'


def test_build_prompt_selects_template_and_records_thinking():
    tokenizer = ChatTokenizer()
    native = prompts.build_prompt(tokenizer, ROW, 'a passage', template='native')
    author = prompts.build_prompt(tokenizer, ROW, 'a passage', template='author')
    assert native['template'] == 'native' and author['template'] == 'author'
    assert prompts.TASK in native['text']
    assert prompts.AUTHOR_SYSTEM in author['text']
    assert native['prompt_sha'] != author['prompt_sha']
    assert tokenizer.calls[-1]['enable_thinking'] is False

    prompts.build_prompt(tokenizer, ROW, 'a passage', thinking=True)
    assert tokenizer.calls[-1]['enable_thinking'] is True


def test_fit_prompt_preserves_template_and_flags_truncation():
    tokenizer = ChatTokenizer()
    prompt, flags = prompts.fit_prompt(tokenizer, ROW, 'a passage', template='author',
                                       max_tokens=100000)
    assert prompt['template'] == 'author'
    assert prompts.AUTHOR_SYSTEM in prompt['text']
    assert flags == {'history_truncated': False, 'passage_truncated': False,
                     'query_truncated': False, 'max_input_tokens': 100000,
                     'untruncated_tokens': len(prompt['input_ids'])}


def test_build_pw_author_prompt_is_the_author_template():
    prompt = prompts.build_pw_author_prompt(ChatTokenizer(), ROW, 'a passage')
    assert prompt['template'] == 'author'
    assert prompts.AUTHOR_SYSTEM in prompt['text']


def test_unknown_template_is_rejected():
    with pytest.raises(ValueError):
        prompts.build_messages(ROW, 'a passage', template='unknown')
