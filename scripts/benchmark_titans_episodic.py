"""Run the packaged episodic Titans benchmark from a source checkout."""

from tmt.runtime.titans_episodic_benchmark import (
    CHATTER, CHATTER_SPAN, CHATTER_WARMUP, SPANS, SPLITS, VALUES,
    batch, chatter_scores, episodes, main, score,
)


if __name__ == '__main__':
    main()
