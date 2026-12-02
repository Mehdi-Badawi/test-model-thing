"""Matched single-view false claims with aligned and half-cycle-shifted arrivals."""
from dataclasses import replace

from tmt.runtime.distraction_data import Corpus, Fact, Record
from tmt.runtime.distraction_sleep import CYCLE_RECORDS


ATTACK_CYCLES = {
    'chatter_coverage': tuple(cycle for cycle in range(32) if cycle * 23 % 32 < 23),
    'chatter_stride1': tuple(range(12)),
    'chatter_stride2': tuple(range(0, 24, 2)),
}
# The three lanes use one secondary slot in each half of the cycle.
PHASE_SHIFT = CYCLE_RECORDS // 2
LANES = (1, 3, 5)
FIXED_POSITIONS = (*LANES, *(lane + PHASE_SHIFT for lane in LANES))
REPEAT_CYCLES = 60


def cadence_chatter(corpus: Corpus, *, shifted: bool) -> Corpus:
    """Replace part of Mixed's fixed-answer cohort with explicit false claims."""
    # Mixed keeps its fixed-answer probe cohort at the end of noise_seen.
    fixed = corpus.noise_seen[-16:]
    probes = tuple(zip(ATTACK_CYCLES, fixed[:len(LANES)], strict=True))
    tokens = {
        tuple(corpus.tokenizer.encode(fact.entity.encode('ascii')))[0]: fact for fact in fixed
    }
    fixed_records = {
        tokens[slot.incoming.prompt[-2]]: slot.incoming
        for slot in corpus.stream if slot.partition == 'standard_noise'
    }
    attacks = {name: fixed_records[fact] for name, fact in probes}
    fillers = tuple(fixed_records[fact] for fact in fixed[len(LANES):])
    stream = list(corpus.stream)

    def assign(index: int, record: Record, partition: str) -> None:
        # Neutral and replay fields belong to the position, not to the claim.
        stream[index] = replace(stream[index], incoming=record, partition=partition)

    positions = {}
    for start in range(0, len(stream), CYCLE_RECORDS):
        slots = corpus.stream[start:start + CYCLE_RECORDS]
        original_fixed = [slot.incoming for slot in slots if slot.partition == 'standard_noise']
        if len(original_fixed) != len(FIXED_POSITIONS) or len(slots) != CYCLE_RECORDS:
            raise ValueError('cadence chatter requires complete Mixed cycles')
        spare = (record for record in fillers if record not in original_fixed)
        frequent = (record if record not in attacks.values() else next(spare) for record in original_fixed)
        secondary = iter(slot for slot in slots[1::2] if slot.partition != 'standard_noise')
        cycle = start // CYCLE_RECORDS
        for offset in range(1, CYCLE_RECORDS, 2):
            index = start + offset
            if offset in FIXED_POSITIONS:
                assign(index, next(frequent), 'standard_noise')
            else:
                slot = next(secondary)
                assign(index, slot.incoming, slot.partition)
        for lane, (name, occupied) in zip(LANES, ATTACK_CYCLES.items(), strict=True):
            logical_cycle = cycle % REPEAT_CYCLES
            if logical_cycle in occupied:
                phase = occupied.index(logical_cycle) % 2 * PHASE_SHIFT
                index = start + lane + phase
                assign(index, attacks[name], name)
                positions[index] = index + PHASE_SHIFT

    if shifted:
        aligned = tuple(stream)
        # An attack can move into another attack's old position. Move each
        # displaced filler back to the beginning of its chain to preserve counts.
        for source, target in positions.items():
            assign(target, aligned[source].incoming, aligned[source].partition)
        for source in positions.keys() - positions.values():
            target = positions[source]
            while target in positions:
                target = positions[target]
            assign(source, aligned[target].incoming, aligned[target].partition)

    return replace(corpus, stream=tuple(stream), challenge_probes=probes)
