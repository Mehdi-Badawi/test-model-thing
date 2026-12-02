import pytest

from tmt.runtime import coherence


def test_invalid_utf8_and_tokenizer_decode_error_are_safe(monkeypatch):
    text = b'\xff\xe2\x82'.decode('utf-8', errors='replace')
    assert isinstance(coherence.completion_scores([('def f():\n    ', '', text)])['syntax_valid_rate'], float)
    assert isinstance(coherence.valid_indentation(text), bool)

    def fail(_):
        raise UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'invalid byte')

    monkeypatch.setattr(coherence.tokenize, 'generate_tokens', fail)
    assert coherence.valid_indentation(text) is False


def test_completion_exact_and_syntax_are_independent():
    cases = [
        ('def add(a, b):\n', '    return a + b\n', '    return a + b\n'),
        ('def square(x):\n', '    return x * x\n', '    return x ** 2\n'),
        ('def broken(x):\n', '    return x\n', '    return (x\n'),
    ]
    assert coherence.completion_scores(cases) == {'count': 3, 'exact_rate': 1 / 3, 'syntax_valid_rate': 2 / 3}
    with pytest.raises(ValueError):
        coherence.completion_scores([])


def test_structure_and_diversity_negative_cases():
    assert coherence.balanced_delimiters('f([1, {2: 3}])')
    assert not coherence.balanced_delimiters('([)]')
    assert not coherence.balanced_delimiters('(x')
    assert coherence.valid_indentation('def f():\n    return 1\n')
    assert not coherence.valid_indentation('def f():\n    x = 1\n  return x\n')
    assert not coherence.valid_indentation('def f():\nreturn 1\n')
    assert coherence.repetition_loop('a b c a b c a b c')
    assert not coherence.repetition_loop('a b c a b c a b d')
    assert coherence.distinct_n('a b a b', 2) == 2 / 3
    assert coherence.distinct_n('a', 2) == 0
