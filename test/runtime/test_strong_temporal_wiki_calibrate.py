import mlx.core as mx
import pytest

from tmt.model.tokenizers import BPE
from tmt.runtime import strong_temporal_wiki_calibrate as calibrate
from tmt.runtime import strong_temporal_wiki_data as data


class UniformModel:
    tokenizer = BPE([])

    def rollout_window(self, rows, **kwargs):
        return None, mx.zeros((len(rows), max(map(len, rows)), self.tokenizer.size))

    def train_window(self, current, target, *, logit_loss, **kwargs):
        width = max(map(len, target))
        self.extra = logit_loss(mx.zeros((len(target), width, self.tokenizer.size)))['fact_weight'].tolist()


def test_fact_weight_targets_only_completion_tokens():
    model = UniformModel()
    doc = b'Aa paints with red pigment.'
    calibrate.weighted_batch(model, [(doc, 'red')] * 16, 8)
    start = len(b'Aa paints with ') - 1
    assert [i for i, value in enumerate(model.extra[0]) if value] == list(range(start, start + len(b'red')))


def test_dev_score_checks_every_fact_and_template():
    _, _, unchanged, revised, _ = data.make_corpus(11)
    # Uniform byte logits pick the first shortest candidate, red.  Each cohort
    # has four red facts in sixteen, regardless of template.
    for facts in (unchanged, revised):
        assert calibrate.score_dev(UniformModel(), facts) == {
            'pct': 25.0, 'by_template_pct': [25.0, 25.0]}


def test_calibration_refuses_held_out_seed():
    with pytest.raises(ValueError, match='development'):
        calibrate.calibrate(256, 'tmt0', 308, 1, lr=0.0005, weight=8)
