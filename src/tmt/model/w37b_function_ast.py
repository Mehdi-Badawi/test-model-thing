"""Wave 37b function-definition scoring, the two-tier summary trace and Robin body units.

``function_semantics`` never runs the candidate text. It parses with the
standard library, requires one single-argument function whose body is one
``return`` of a whitelisted arithmetic expression, and folds that expression
with an ``ast.NodeVisitor`` over integer constants, the one parameter name,
unary signs, addition, subtraction, and multiplication. Every other node is
refused. No code object is built from candidate text.

``summary_tree_selection`` is a deterministic, parameter-free retrieval trace.
Tier one scores overlapping 16-byte summaries (their byte multisets) against
the rarity-weighted bytes that end at the query. Tier two exposes the 16 raw
positions of the winning summary. A summary is eligible only when its last
byte is at or before ``position - window``.

``UnitProfile`` is the Robin writer. It keeps the Wave 34 label-free branch
cluster, but a bank slot is the start of a whole *body unit*: the maximal run
of admitted bytes (at most ``UNIT_RUN`` bytes) plus the single stop byte that
ends it. A body therefore carries its terminating newline. ``select_pointer``
reads the slot the reader attends to at the first query, and ``chain_sets``
turns that one pointer into the single-slot reads that follow it along the
unit. Nothing here reads a label, a definition position or the gold body.
"""

import ast

import mlx.core as mx

from tmt.model.w34_multiscale_kv import BranchProfile, ending_windows

TEST_INPUTS = (-7, -2, -1, 0, 1, 2, 3, 5, 11)
MAX_SOURCE_BYTES = 512
MAX_NODES = 48
MAX_CONSTANT = 10 ** 6
MAX_MAGNITUDE = 10 ** 12
BLOCK = 16
STRIDE = 4
QUERY_BYTES = 8
SLOTS = BLOCK
UNIT_RUN = 2
_PARSE_FAILURES = (SyntaxError, ValueError, RecursionError, MemoryError, OverflowError)


class UnsafeProgram(ValueError):
    """Raised for any node, name, or magnitude outside the whitelist."""


def parse_source(source):
    """Return the parsed module or ``None``. Only ``ast.parse`` reads the text."""
    if type(source) is not str or len(source.encode('utf-8', 'replace')) > MAX_SOURCE_BYTES:
        return None
    try:
        return ast.parse(source)
    except _PARSE_FAILURES:
        return None


def ast_valid(source):
    return parse_source(source) is not None


class ExpressionEvaluator(ast.NodeVisitor):
    """Fold a whitelisted arithmetic expression over integers."""

    def __init__(self, names):
        self.names = dict(names)

    def evaluate(self, tree):
        nodes = sum(1 for _ in ast.walk(tree))
        if nodes > MAX_NODES:
            raise UnsafeProgram('expression is too large')
        return self.visit(tree)

    def generic_visit(self, node):
        raise UnsafeProgram(f'{type(node).__name__} is outside the arithmetic whitelist')

    def visit_Expression(self, node):
        return self.visit(node.body)

    def visit_Constant(self, node):
        if type(node.value) is not int or abs(node.value) > MAX_CONSTANT:
            raise UnsafeProgram('only small integer constants are allowed')
        return node.value

    def visit_Name(self, node):
        if not isinstance(node.ctx, ast.Load) or node.id not in self.names:
            raise UnsafeProgram('unbound or non-load name')
        return self.names[node.id]

    def visit_UnaryOp(self, node):
        value = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return value
        raise UnsafeProgram('unary operator is outside the whitelist')

    def visit_BinOp(self, node):
        left, right = self.visit(node.left), self.visit(node.right)
        if isinstance(node.op, ast.Add):
            result = left + right
        elif isinstance(node.op, ast.Sub):
            result = left - right
        elif isinstance(node.op, ast.Mult):
            result = left * right
        else:
            raise UnsafeProgram('binary operator is outside the whitelist')
        if abs(result) > MAX_MAGNITUDE:
            raise UnsafeProgram('intermediate magnitude is out of range')
        return result


def _single_function(module):
    if (not isinstance(module, ast.Module) or len(module.body) != 1
            or type(module.body[0]) is not ast.FunctionDef):
        return None
    function = module.body[0]
    arguments = function.args
    if (function.decorator_list or function.returns is not None or arguments.posonlyargs
            or arguments.vararg or arguments.kwarg or arguments.kwonlyargs or arguments.defaults
            or arguments.kw_defaults or len(arguments.args) != 1 or arguments.args[0].annotation is not None
            or len(function.body) != 1 or type(function.body[0]) is not ast.Return
            or function.body[0].value is None):
        return None
    return function


def function_semantics(source, inputs=TEST_INPUTS):
    """Return ``(name, outputs)`` on the fixed inputs, or ``None`` for any unsafe program."""
    function = _single_function(parse_source(source))
    if function is None:
        return None
    parameter = function.args.args[0].arg
    outputs = []
    try:
        for value in inputs:
            outputs.append(ExpressionEvaluator({parameter: value}).evaluate(function.body[0].value))
    except UnsafeProgram:
        return None
    return function.name, tuple(outputs)


def semantically_equivalent(candidate, gold, inputs=TEST_INPUTS):
    """Same function name and identical outputs on every fixed input."""
    left, right = function_semantics(candidate, inputs), function_semantics(gold, inputs)
    return left is not None and right is not None and left == right


def summary_tree_selection(tokens, rarity, window):
    """Return ``(index, valid)`` with 16 raw slots per position. No learned weights."""
    if type(window) is not int or window < 1:
        raise ValueError('window must be a positive integer')
    batch, length = tokens.shape
    vocab = rarity.shape[0]
    slot = mx.arange(SLOTS)
    if length < BLOCK:
        return mx.zeros((batch, length, SLOTS), dtype=mx.int32), mx.zeros((batch, length, SLOTS), dtype=mx.bool_)
    starts = mx.arange(0, length - BLOCK + 1, STRIDE)
    one_hot = (tokens[..., None] == mx.arange(vocab)).astype(mx.float32)
    one_hot = mx.concatenate([one_hot[..., :1] * 0.0, one_hot[..., 1:]], axis=-1)
    cumulative = mx.concatenate([mx.zeros((batch, 1, vocab)), mx.cumsum(one_hot, axis=1)], axis=1)
    counts = cumulative[:, starts + BLOCK] - cumulative[:, starts]
    windows = ending_windows(tokens, QUERY_BYTES)
    same = windows[..., :, None] == windows[..., None, :]
    lower = mx.arange(QUERY_BYTES)[:, None] >= mx.arange(QUERY_BYTES)[None, :]
    rank = (same & lower).astype(mx.int32).sum(axis=-1)
    weight = mx.stop_gradient(rarity)[windows] * (windows != 0)
    rows = mx.arange(batch)[:, None, None]
    present = mx.transpose(counts, (0, 2, 1))[rows, windows] >= rank[..., None]
    score = (weight[..., None] * present).sum(axis=-2)
    eligible = mx.arange(length)[:, None] >= (starts + BLOCK - 1 + window)[None, :]
    ranked = mx.where(eligible[None], score, -1.0) + starts.astype(mx.float32) * 1e-5
    best = mx.argmax(ranked, axis=-1)
    found = mx.max(mx.where(eligible[None], score, -1.0), axis=-1) > 0.0
    index = (starts[best][..., None] + slot).astype(mx.int32)
    valid = found[..., None] & (index < length)
    return mx.where(valid, index, 0), valid


class UnitProfile(BranchProfile):
    """Branch-cluster admission whose offers are body-unit starts, not single bytes."""

    def admitted_table(self):
        """Boolean table over ids 0..256. Padding id 0 and the stop id 256 are never admitted."""
        table = [self.profile[byte] >= self.cutoff and byte != 0 for byte in range(len(self.profile))]
        return mx.array(table + [False] * (257 - len(table)))

    def offers(self, streams, length):
        """Score 1 on the first byte of each admitted run. Position ``t`` reads bytes ``t-1`` and ``t`` only."""
        table = []
        for stream in streams:
            scores = [0.0] * length
            previous = False
            for end in range(min(len(stream), length)):
                admitted = end >= 1 and self.profile[stream[end]] >= self.cutoff
                if admitted and not previous:
                    scores[end] = 1.0
                previous = admitted
            table.append(scores)
        return mx.array(table)


def unit_lengths(tokens, starts, admitted):
    """Bytes in the body unit that starts at each slot: the run (1 to ``UNIT_RUN``) plus its stop byte.

    Reads ``tokens[start]`` and ``tokens[start + 1]`` only. Both lie at or before
    the query once the window mask has admitted the slot, so the length is causal.
    """
    rows = mx.arange(tokens.shape[0]).reshape(-1, *([1] * (starts.ndim - 1)))
    following = mx.minimum(starts + 1, tokens.shape[1] - 1)
    second = admitted[tokens[rows, following]] & (starts + 1 < tokens.shape[1])
    return 2 + second.astype(mx.int32)


def select_pointer(reader, tokens, positions, slots, valid, rarity, window):
    """Return ``(pointer, found)``: the slot with the largest attention weight at ``positions``.

    The null entry wins when no live slot beats the reader's null score, in which
    case ``found`` is false. The slot mask is the reader's own causal mask.
    """
    cutoff = positions.astype(mx.int64)[..., None] - window
    live = valid & (slots > 0) & (slots <= cutoff) & (slots < tokens.shape[1])
    safe = mx.where(live, slots, 0)
    logits = reader.attention_logits(tokens, positions, safe, live, rarity)
    best = mx.argmax(logits, axis=-1)
    clipped = mx.minimum(best, slots.shape[-1] - 1)[..., None]
    live_best = mx.take_along_axis(live, clipped, axis=-1)[..., 0]
    found = (best < slots.shape[-1]) & live_best
    pointer = mx.take_along_axis(safe, clipped, axis=-1)[..., 0]
    return mx.where(found, pointer, 0), found


def chain_sets(pointer, found, lengths, steps, slot_count):
    """Single-slot reads ``pointer + k`` for ``k`` in ``range(steps)``, live while ``k < lengths``.

    Returns ``(slots, live)`` of shape ``(batch, steps, slot_count)``.
    """
    first = mx.arange(slot_count) == 0
    slots, live = [], []
    for step in range(steps):
        slots.append(mx.where(first, (pointer + step)[:, None], 0))
        live.append(first & (found & (step < lengths))[:, None])
    return mx.stack(slots, axis=1).astype(mx.int32), mx.stack(live, axis=1)
