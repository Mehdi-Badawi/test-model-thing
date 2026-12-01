"""Settings selected on development seeds 11, 22, and 33."""

from tmt.runtime.temporal_wiki import Protocol


FROZEN = Protocol(
    warmup_epochs=12,
    shift_epochs=6,
    learning_rate=0.003,
    plain_weight=1.0,
    hybrid_weight=1.0,
    hybrid_temperature=1.0,
    full_arrival_weight=0.25,
    sleep_teacher_weight=0.5,
    fast_lr=4.0,
    ewc_strength=1000.0,
)
