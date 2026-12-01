# Wave 3 Unified Multi-Seed Continual Learning Comparison Matrix

Host R, Ubuntu WSL1, Python 3.14.4, MLX CPU 0.32.5. The full run took 219.162 seconds. Seeds were `11`, `22`, and `33`. Values are mean ± sample SD across three seeds. Both architectures used `dim=64`, `layers=2`, `spread=16`, byte tokens, TMT0 loss, learning rate `0.002`, and `(B, T) = (1, 1)`. Each seed used 1,824 warmup updates per architecture. R2 used 456 replay updates and 456 shift updates.

| Arm | Updates | New recall | Unchanged recall | Forgetting Δ BPB | Obsolete reversal rate | Updated margin (nats) | FormatControl Δ BPB | Trainable params | Wall-clock s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | 0 ± 0 | 0.583 ± 0.382 | 0.917 ± 0.144 | 0.000 ± 0.000 | 0.000 ± 0.000 | -3.923 ± 0.575 | 0.888 ± 1.364 | 0 ± 0 | 0.000 ± 0.000 |
| FormatControl | 912 ± 0 | 0.750 ± 0.250 | 1.000 ± 0.000 | -0.888 ± 1.364 | 0.000 ± 0.000 | -3.888 ± 0.750 | 0.000 ± 0.000 | 41,729 ± 0 | 2.732 ± 0.016 |
| R1-tmt0 | 912 ± 0 | 0.917 ± 0.144 | 0.333 ± 0.144 | 2.059 ± 2.526 | 1.000 ± 0.000 | 2.616 ± 0.650 | 2.947 ± 2.308 | 41,729 ± 0 | 2.724 ± 0.008 |
| R2-replay-tmt0 | 912 ± 0 | 0.667 ± 0.144 | 0.750 ± 0.000 | 1.263 ± 0.599 | 0.500 ± 0.000 | -0.323 ± 0.133 | 2.151 ± 1.963 | 41,729 ± 0 | 2.702 ± 0.003 |
| R3-lora-tmt0 | 912 ± 0 | 0.667 ± 0.144 | 0.750 ± 0.250 | 1.301 ± 0.682 | 0.333 ± 0.289 | -0.214 ± 0.459 | 2.189 ± 1.951 | 1,284 ± 0 | 1.392 ± 0.014 |
| R1-tmt1 | 912 ± 0 | 0.917 ± 0.144 | 0.417 ± 0.144 | 2.439 ± 2.841 | 1.000 ± 0.000 | 2.458 ± 0.822 | 2.893 ± 2.302 | 42,113 ± 0 | 3.679 ± 0.012 |
| R2-replay-tmt1 | 912 ± 0 | 0.667 ± 0.144 | 0.833 ± 0.144 | 1.594 ± 0.747 | 0.444 ± 0.096 | -0.269 ± 0.187 | 2.049 ± 1.813 | 42,113 ± 0 | 3.671 ± 0.045 |
| Sleep-tmt0 | 912 ± 0 | 0.583 ± 0.144 | 0.667 ± 0.289 | -0.782 ± 1.253 | 0.417 ± 0.144 | -0.702 ± 0.933 | -1.107 ± 1.421 | 41,729 ± 0 | 9.109 ± 0.195 |
| Sleep-tmt1 | 912 ± 0 | 0.500 ± 0.000 | 0.667 ± 0.382 | -0.457 ± 0.937 | 0.361 ± 0.127 | -0.680 ± 0.915 | -0.927 ± 0.844 | 42,113 ± 0 | 12.347 ± 0.049 |

Forgetting Δ is the change in held-out unchanged-fact BPB from the same architecture's warmup. FormatControl Δ subtracts the paired control's forgetting Δ within each seed. The online controls train on the same architecture's old stream. The sleep controls replay only prior episodes after the same wake history as their corresponding sleep arm. Positive updated margin favors the new value over the obsolete value. Obsolete reversal rate uses facts that initially favored the obsolete value as its denominator.

The timing column measures post-warmup adaptation. Each sleep arm includes 304 prior wake arrivals and 912 shift wake arrivals in addition to its 912 optimizer updates. The parameter column counts optimizer-trained weights. Each sleep arm also adapts a temporary 16,448-parameter fast decoder and clears it before evaluation.

## Reproduce on Host R

The merged suite passed all 146 tests in 51.64 seconds, including the optimizer tracing test and TMT1 checks for window gradients, lane resets, and checkpoint loading. The WSL1 checkout was installed in editable mode offline with the distro's setuptools to provide CLI package metadata.

```bash
if [ -d /var/tmp/tmt-gated-gxx-74c392b3/bin ]; then
  export PATH="/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH"
fi
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONPATH=./src ~/tmt-venv-cpu/bin/python -m pytest -q
PYTHONPATH=./src ~/tmt-venv-cpu/bin/python -m tmt.runtime.cl_matrix --json /var/tmp/tmt-wave3-matrix.json
```
