# QIF capacity bound

This experiment reproduces six figures for *Exact Gradients of QIF Neurons and Online Learning Rules* and checks the event-driven simulator, gradients, and capacity bounds.

## Run the notebook

From the repository root, install the package and open the notebook in the same Python environment. [capacity_bound.ipynb](capacity_bound.ipynb)

```sh
python -m pip install -e .
python -m jupyter notebook experiments/capacity_bound/capacity_bound.ipynb
```

Use **Run All** to generate all six figures, display them inline, and run the simulator and weight-bound checks. For a shorter run, set `FIGURE_NAMES` to a subset of the figure names below.

## File structure

```text
experiments/capacity_bound/
  capacity_bound.ipynb  Figure selection, inline plots, and validation
  capacity_bound.py     Figure generation and validation helpers
  README.md
  outputs/              Generated SVGs, numerical report, and pseudospike cache
```

The reusable numerical modules are in `spikegd/capacity_bound/`.

| File | Contents |
| --- | --- |
| [simulation.py](../../spikegd/capacity_bound/simulation.py) | NumPy closed-form flow, complex-step event Jacobians, eligibility traces, QR accumulation, and a values-only delayed-recurrence reference |
| [paper_forms.py](../../spikegd/capacity_bound/paper_forms.py) | Analytic voltage and spike-time formulas, event derivatives, capacity bounds, and RTRL for single, recurrent, and multi-neuron systems |
| [jax_reference.py](../../spikegd/capacity_bound/jax_reference.py) | Float64 wrappers around SpikeGD's QIF neuron for comparisons with JAX autodiff |
| [validation.py](../../spikegd/capacity_bound/validation.py) | Simulator and weight-bound checks, full gradient validation, and Markdown report updates |

## Figures

| Figure | Published settings |
| --- | --- |
| `r1_train` | Recurrent current with and without delayed re-entry. Recurrent weight 12, delay 0.15, external weight 10 at time 0.3, duration 6.5. |
| `pseudospike` | Gradient decay for spike counts 2, 5, and 10 and softplus scales 1, 10, and 100. Time after the last spike ranges from 0.02 to 6, with float64, tau 1, and eps 1e-10. |
| `qr_train` | QR exponents and gradient growth after one input at time 0.1. The three values of c2/pi are 5.5, 10.5, and 20.5, with duration 200. |
| `capacity` | Output counts for weight 250, input counts 1, 2, 4, and 8, and trial lengths 1, 2, 4, 8, and 16. There are 300 draws per pair, with seed 11. |
| `qr_seeds` | QR variability at input rate 1, duration 60, and two synapses. Input, weight, initial-state, and QR-basis seeds vary over 20 runs each. |
| `random_weights` | Gaussian weights across 100 synapses, with gains 1, 10, 30, 100, and 300. There are 1,000 draws per gain, with duration 40 and seed 21. |

## Validation and outputs

The NumPy simulator and basic checks run by default. For full gradient validation, install SciPy and mpmath with `python -m pip install scipy mpmath` and set `RUN_FULL_VALIDATION = True` in the notebook. Full validation uses float64 JAX and records the reference implementation, tolerance, and known errata.

The notebook saves SVGs and `RUN_RESULTS.md` under the Git-ignored `outputs/` folder. To keep runs separate, set `OUTPUT_DIR = bench.OUTPUT_DIR / "my-run"` in the configuration cell. Rerunning a figure or check updates its own report section. The first pseudospike run writes `data/pseudospike_data.npz` inside the output folder. Later runs use that cache unless `RECOMPUTE_PSEUDOSPIKE = True`.
