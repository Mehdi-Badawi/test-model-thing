"""Record-addressed persistence for the salience KV unlearning experiment."""
from __future__ import annotations

import mlx.core as mx

from tmt.model.blocks import BLOCKS, FieldNames
from tmt.model.salience_kv import SalienceKVSWABlock


BLOCK = 'w30_fact_kv'
BANK_FIELDS = ('bank_k', 'bank_v', 'bank_s', 'bank_pos', 'bank_filled', 'fact_tags', 'step_count')


class FactKVBlock(SalienceKVSWABlock):
    """Use the existing salience competition for completed, causally observed records.

    A closed record is separated from the next by a logical window gap. Its answer
    is the only token offered at the boundary, coupled to the observed entity and
    answer IDs. Ordinary long-sequence offers still work and carry no fact tag.
    """

    def __init__(self, config, aux):
        super().__init__(config, aux)
        self.fact_tags = mx.zeros((self.slots, 2), dtype=mx.int32)

    @property
    def statefields(self) -> FieldNames:
        return (*super().statefields, 'fact_tags')

    def reset_episode(self) -> None:
        bank = {name: getattr(self, name) for name in BANK_FIELDS}
        self.reset()
        for name, value in bank.items():
            setattr(self, name, value)

    def _writes(self, bank):
        return (bank['bank_pos'] != self.bank_pos) | (bank['bank_filled'] != self.bank_filled)

    def __call__(self, inputs, probe):
        pred, state, aux = super().__call__(inputs, probe)
        state['fact_tags'] = mx.where(self._writes(state)[:, None], 0, self.fact_tags)
        return pred, state, aux

    def offer_fact(self, entity: int, answer: int, *, obsolete: bool) -> bool:
        if obsolete:
            return False
        # The current answer and its predecessor have already been consumed.
        cur = self.norm(self.window_x[-1])
        prev = self.norm(self.window_x[-2])
        self.step_count = self.step_count + float(self.window)
        bank = self.update_bank(self.k_proj(cur) + self.k_prev_proj(prev), self.v_proj(cur),
                                cur, prev, self.window_filled[-1])
        writes = self._writes(bank)
        self.fact_tags = mx.where(writes[:, None], mx.array([entity, answer], dtype=mx.int32), self.fact_tags)
        for name, value in bank.items():
            setattr(self, name, value)
        self.evaluate()
        return bool(mx.any(writes).item())

    def evict_fact(self, entity: int, answer: int) -> int:
        matches = (self.bank_filled > 0.5) & (self.fact_tags[:, 0] == entity) & (self.fact_tags[:, 1] == answer)
        count = int(mx.sum(matches).item())
        if count:
            for name in ('bank_k', 'bank_v', 'bank_s', 'bank_pos', 'bank_filled', 'fact_tags'):
                value = getattr(self, name)
                mask = matches[:, None] if value.ndim == 2 else matches
                setattr(self, name, mx.where(mask, 0, value))
            self.evaluate()
        return count


BLOCKS[BLOCK] = FactKVBlock
