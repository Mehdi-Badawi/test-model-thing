def test_generate_uses_saved_temperature_by_default(run_cli, model_init, tmp_path):
    from tmt.runtime.checkpoint import save

    model = model_init({'temp': 2.5})
    saved_model = tmp_path / 'model.safetensors'
    save(saved_model, model, model.config, model.tokenizer.mergelist())
    args = ('ab', '--seed', '11', '--steps', '16')
    code, _, stderr = run_cli('generate', str(saved_model), 'default.bin', *args)
    assert code == 0, stderr
    code, _, stderr = run_cli(
        'generate', str(saved_model), 'explicit.bin', *args, '--temperature', '2.5'
    )
    assert code == 0, stderr
    assert (tmp_path / 'default.bin').read_bytes() == (tmp_path / 'explicit.bin').read_bytes()
