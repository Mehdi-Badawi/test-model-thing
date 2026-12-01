"""Wave 22 arrival fixtures and their simulated verified source metadata."""
from collections import defaultdict
from dataclasses import replace
from random import Random

from tmt.runtime.distraction_prose_data import FOCUS, REGIMES, VALUES, ProseCorpus, make_prose_corpus, prose_record
from tmt.runtime.distraction_sleep import CYCLE_RECORDS


SINGLE = 'persistent-single'
FRESH = 'contested-fresh'
REPEATED = 'contested-repeated-stale'
WAVE_REGIMES = (*REGIMES, SINGLE, FRESH, REPEATED)
CONTESTED = (FRESH, REPEATED)
PARTITIONS = ('updated', 'novel_update', 'noise', 'familiar_noise', 'stale')
WRONG = ('noise', 'familiar_noise')


def visit_order(cycles, repeat):
    if not repeat:
        yield from ((cycle, False) for cycle in cycles)
        return
    # In each 5x block all 32 pairs still get an ordinary visit. Spend the
    # eight additional visits on precursors, including two three-visit bursts.
    for start in (0, 40):
        for index, cycle in enumerate(cycles[start:start + 32]):
            repeats = (3, 3, 1, 1)[index] if index < 4 else 0
            yield from ((cycle, True) for _ in range(repeats))
            yield cycle, False


def make_conflict_corpus(seed: int, regime: str, warmup_epochs: int) -> ProseCorpus:
    if regime in REGIMES:
        return make_prose_corpus(seed, regime, warmup_epochs)
    if regime not in WAVE_REGIMES:
        raise ValueError(f'unknown Wave 22 regime: {regime}')
    base = make_prose_corpus(seed, 'persistent-answer', warmup_epochs)
    old = {
        prose_record(FOCUS, fact.entity, fact.value).prompt: prose_record(FOCUS, fact.entity, fact.alternative)
        for fact in base.panels['revised']
    }
    noise = {
        prose_record(FOCUS, fact.entity, fact.value).prompt: fact for fact in base.panels['novel_chatter']
    }
    rng = Random(f'prose-conflict-visits:{seed}')
    arrivals = []
    revisions = []
    batches = list(zip(base.stream, base.revisions, strict=True))
    cycles = tuple(batches[index:index + CYCLE_RECORDS] for index in range(0, len(batches), CYCLE_RECORDS))
    for cycle, precursor in visit_order(cycles, regime != FRESH):
        seen_wrong = set()
        draws = {}
        if regime == SINGLE or precursor:
            noise_seen = defaultdict(set)
            for slot, _ in cycle:
                if slot.partition == 'noise':
                    noise_seen[slot.incoming.prompt].add(slot.incoming.answer)
            for prompt, answers in noise_seen.items():
                fact = noise[prompt]
                options = [
                    prose_record(FOCUS, fact.entity, value) for value in VALUES
                    if value not in (fact.value, fact.alternative)
                ]
                draws[prompt] = rng.sample([record for record in options if record.answer not in answers], 8)
        edit_prompts = sorted({slot.incoming.prompt for slot, _ in cycle if slot.partition == 'updated'})
        filler = dict(zip(edit_prompts, sorted(draws), strict=True)) if regime == SINGLE else {}
        for slot, revision in rng.sample(cycle, len(cycle)):
            prompt = slot.incoming.prompt
            if precursor and slot.partition == 'noise':
                slot = replace(slot, incoming=draws[prompt].pop())
            elif regime == SINGLE:
                if slot.partition == 'familiar_noise' and prompt not in seen_wrong:
                    seen_wrong.add(prompt)
                elif slot.partition == 'familiar_noise' or (precursor and slot.partition == 'updated'):
                    slot = replace(slot, incoming=draws[filler[prompt]].pop(), partition='noise')
                    revision = None
            elif slot.partition == 'familiar_noise' or (precursor and slot.partition == 'updated'):
                slot = replace(slot, incoming=old[prompt], partition='stale')
                revision = 0
            arrivals.append(slot)
            revisions.append(revision)
    return replace(base, stream=tuple(arrivals), revisions=tuple(revisions))
