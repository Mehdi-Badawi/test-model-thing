"""Deterministic, text-level metrics for generated prose and Python completions."""
from __future__ import annotations

import ast
import io
import tokenize


def balanced_delimiters(text: str) -> bool:
    """Check nesting of literal (), [] and {}; characters inside strings count."""
    stack = []
    opening = {'(': ')', '[': ']', '{': '}'}
    for char in text:
        if char in opening:
            stack.append(opening[char])
        elif char in opening.values():
            if not stack or stack.pop() != char:
                return False
    return not stack


def valid_indentation(source: str) -> bool:
    """Check tokenization and indentation errors detectable by Python's parser.

    A different syntax error may prevent the parser from reaching later lines.
    """
    try:
        list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (IndentationError, SyntaxError, tokenize.TokenError, UnicodeError):
        return False
    try:
        ast.parse(source)
    except (IndentationError, UnicodeError):
        return False
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        pass
    return True


def python_syntax_valid(source: str) -> bool:
    try:
        ast.parse(source)
    except (SyntaxError, ValueError, MemoryError, RecursionError, UnicodeError):
        return False
    return True


def distinct_n(text: str, n: int) -> float:
    """Unique word n-grams divided by all word n-grams; zero for short text."""
    if n < 1:
        raise ValueError('n must be positive')
    words = text.split()
    grams = list(zip(*(words[i:] for i in range(n))))
    return len(set(grams)) / len(grams) if grams else 0.0


def repetition_loop(text: str, *, n: int = 3, repetitions: int = 3) -> bool:
    """Detect an immediately repeated word n-gram at least `repetitions` times."""
    if n < 1 or repetitions < 2:
        raise ValueError('n must be positive and repetitions at least two')
    words = text.split()
    size = n * repetitions
    return any(all(words[i:i + n] == words[i + j * n:i + (j + 1) * n]
                   for j in range(1, repetitions))
               for i in range(len(words) - size + 1))


def completion_scores(cases: list[tuple[str, str, str]]) -> dict[str, float | int]:
    """Score (prompt, expected suffix, generated suffix) triples without execution."""
    if not cases:
        raise ValueError('at least one completion is required')
    count = len(cases)
    return {
        'count': count,
        'exact_rate': sum(expected == generated for _, expected, generated in cases) / count,
        'syntax_valid_rate': sum(python_syntax_valid(prompt + generated) for prompt, _, generated in cases) / count,
    }
