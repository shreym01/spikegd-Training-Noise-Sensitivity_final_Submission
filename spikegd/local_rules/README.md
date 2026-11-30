# Local learning-rule components

Install the package from the repository root with `python -m pip install -e .`. See the [experiment README](../../experiments/local_rules/README.md) for the notebook workflow and published outputs.

| File | Contents |
| --- | --- |
| `config.py` | CPU, float64, and Threefry defaults, published task parameters, and output paths |
| `gradients.py` | QIF eligibility traces, frozen-surround and fitted gradients, spike counts, and Lyapunov probes |
| `rflo.py` | QIF simulation and kernel readout, `LocalRule`, `Init`, teacher phases, ablation grid, and result archives |
| `paper.py` | Published spike-time task, perturbations, exact-gradient recording, ridge fitting, training, and rate and reproduction checks |

The paper task and the RNN experiment share their input, target, and output-spike helpers in [spikegd/utils/rnn.py](../utils/rnn.py).

Start with a fresh notebook kernel so the configuration cell sets JAX precision and Threefry behavior before JAX loads. The published reproduction workflow uses 10,000 trials and a 200-trial probe interval.
