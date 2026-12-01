import mlx.core as mx

from tmt.runtime import checkpoint, metal_maxsim_prose as prose
from tmt.runtime.metal_maxsim import MaxSimRouter
from tmt.runtime.metal_maxsim_prose_nights import SUPPRESSION, THRESHOLD, documents, prompt, value


def test_value_digits_are_suppressed_in_training_gates():
    with mx.stream(mx.cpu), checkpoint.preserve_seed():
        seed = prose.DEV_SEEDS[0]
        tokenizer, model, background, _ = prose.prepare(256, seed, warmup=4)
        name = prose.pools()[seed]['enrolled'][0]
        enrollment = [tokenizer.encode(prose.prose(name, 'Save', 0))]
        router = MaxSimRouter(model, 1, enrollment, background, suppression=SUPPRESSION,
                              threshold=THRESHOLD, representation='embedding_contrast')

        digit_rows = [tokenizer.encode(value(0, night).encode()) for night in range(4)]
        assert [score['slot_cosines'] for score in router.scores(digit_rows)] == [[None]] * 4
        assert router.gates(digit_rows).tolist() == [[0.0]] * 4

        without_values = [tokenizer.encode(prompt(name, kind, 0) + b'.') for kind in ('Save', 'Read')]
        expected = router.gates(without_values).tolist()
        assert expected == [[1.0], [1.0]]
        for night in range(4):
            assert router.gates(documents(tokenizer, [name], night)).tolist() == expected
