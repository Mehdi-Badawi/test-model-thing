"""Checks for temporal stream ownership and candidate scoring."""
import mlx.core as mx
import pytest

from tmt.runtime import checkpoint, metal_temporal_wiki as wiki, temporal_wiki_data as data


def test_lead_stratified_buffer_only_keeps_observed_documents_and_updates_revision():
    memory = wiki.StreamingBuffer(2, 11, stratified=True)
    seen = [b'Aa uses red dye.', b'Bb uses tan dye.', b'Aa uses gold dye.']
    for item in seen:
        memory.observe(item)
    assert memory.items == [seen[2], seen[1]]
    for item in (b'Cc uses blue dye.', b'Dd uses tan dye.'):
        seen.append(item)
        memory.observe(item)
        assert len(memory.items) <= 2
        assert set(memory.items) <= set(seen)


def test_bpe_training_uses_prior_and_preserves_answer_boundary():
    prior, _, _, _, _ = data.make_corpus(11)
    tokenizer = wiki.tokenizer_for(prior)
    for template in data.PROBE_TEMPLATES:
        prompt = template.format(name='Aa')
        for value in data.VALUES:
            assert tokenizer.encode((prompt + value).encode()) == (tokenizer.encode(prompt.encode())
                                                                   + tokenizer.encode(value.encode()))


def test_heldout_freeze_rejects_wrong_head_and_dirty_tree(tmp_path, monkeypatch):
    import subprocess
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    subprocess.run(['git', '-C', str(tmp_path), 'config', 'user.name', 'test'], check=True)
    subprocess.run(['git', '-C', str(tmp_path), 'config', 'user.email', 'test@example.invalid'], check=True)
    (tmp_path / 'file').write_text('one')
    subprocess.run(['git', '-C', str(tmp_path), 'add', 'file'], check=True)
    subprocess.run(['git', '-C', str(tmp_path), 'commit', '-qm', 'one'], check=True)
    monkeypatch.chdir(tmp_path)
    head = wiki.check_freeze('HEAD')
    assert len(head) == 40
    (tmp_path / 'file').write_text('two')
    subprocess.run(['git', 'add', 'file'], check=True)
    subprocess.run(['git', 'commit', '-qm', 'two'], check=True)
    with pytest.raises(RuntimeError, match='clean tree'):
        wiki.check_freeze(head)
    current = wiki.check_freeze('HEAD')
    (tmp_path / 'file').write_text('three')
    with pytest.raises(RuntimeError, match='clean tree'):
        wiki.check_freeze(current)


def test_all_arms_train_on_cpu_with_correct_replay_accounting(monkeypatch):
    original = wiki.config
    monkeypatch.setattr(wiki, 'config', lambda arch, dim: {
        **original(arch, dim), 'dim': 4, 'spread': 4, 'layers': 1, 'ffn_dim': 8})
    with mx.stream(mx.cpu), checkpoint.preserve_seed():
        result = wiki.run_one(128, 'tmt0', 11, 2, 2, pretrain=2)
    assert tuple(result['arms']) == wiki.METHODS
    for method, arm in result['arms'].items():
        assert arm['training']['updates'] == 2
        assert arm['training']['optimized_documents'] == 2 * wiki.BATCH
        assert 0 <= arm['after']['unchanged_pct'] <= 100
        assert 0 <= arm['after']['revised_pct'] <= 100
        assert arm['training']['replay_tokens'] <= arm['training']['optimized_tokens']
        assert (arm['training']['replay_tokens'] == 0) == (method in wiki.METHODS[:2])
    assert result['arms']['Online']['training']['buffer_resident_bytes'] == 0
    replay = result['arms']['1:1 Replay']['training']
    assert replay['replay_documents'] == replay['stream_documents_seen'] == wiki.BATCH
    micro = result['arms']['Lead-Stratified Micro-Replay']['training']
    assert micro['resident_to_sleep_payload_pct'] < 2
    assert micro['processed_tokens'] > micro['optimized_tokens']


def test_completion_mask_keeps_only_observed_value_in_replay_lanes():
    prior, _, _, _, _ = data.make_corpus(11)
    tokenizer = wiki.tokenizer_for(prior)
    docs = [prior[0], prior[1]]
    rows = [tokenizer.encode(doc) for doc in docs]
    start, end = wiki.completion_span(docs[0], tokenizer)
    assert b''.join(tokenizer.decode(token) for token in rows[0][start + 1:end + 1]) in tuple(
        value.encode() for value in data.VALUES)
    width = max(map(len, rows))
    mask = wiki.completion_mask(docs, 1, tokenizer, width).tolist()
    assert [i for i, keep in enumerate(mask[0]) if keep] == list(range(start, end))
    assert all(mask[1])
    logits = mx.zeros((2, width, tokenizer.size))
    targets = mx.zeros((2, width), dtype=mx.int32)
    cancel = wiki.completion_only_loss(logits, targets, mx.array(mask)).tolist()
    assert all(value == 0.0 for value in cancel[1])
    assert cancel[0][0] < 0 and cancel[0][start] == 0.0


def test_replay_timing_is_not_overwritten_by_document_offset(monkeypatch):
    from types import SimpleNamespace

    prior, arriving, *_ = data.make_corpus(11)
    model = SimpleNamespace(tokenizer=wiki.tokenizer_for(prior), train_window=lambda *args, **kwargs: None)
    monkeypatch.setattr(wiki.cl, 'restore_training', lambda *args: None)
    clock = iter((100.0, 105.0))
    monkeypatch.setattr(wiki, 'perf_counter', lambda: next(clock))
    result = wiki.run_method(model, (None, None), prior, arriving, 11, '1:1 Replay', 2)
    assert result['seconds'] == 5.0
