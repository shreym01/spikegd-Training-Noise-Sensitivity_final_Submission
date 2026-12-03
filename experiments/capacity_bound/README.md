# QIF capacity bound

The notebook reproduces six figures from "Exact Gradients of QIF Neurons and Online Learning Rules."

## Run the notebook

From the repository root, open the [capacity-bound notebook](capacity_bound.ipynb).

```sh
python -m pip install -e .
python -m jupyter notebook experiments/capacity_bound/capacity_bound.ipynb
```

Run All generates the figures and checks the simulator and weight bounds. To run fewer figures, set `FIGURE_NAMES`. To run the full gradient checks, install SciPy and mpmath and set `RUN_FULL_VALIDATION = True`.

## Figures

| Figure | Settings |
| --- | --- |
| `r1_train` | Compare current with and without delayed re-entry. Recurrent weight 12, delay 0.15, external weight 10 at time 0.3, duration 6.5. |
| `pseudospike` | Gradient decay for spike counts 2, 5, and 10 and softplus scales 1, 10, and 100. Time after the last spike spans 0.02–6, with float64, tau 1, and eps 1e-10. |
| `qr_train` | QR exponents and gradient growth, with c2/pi of 5.5, 10.5, and 20.5. One input at time 0.1, duration 200. |
| `capacity` | Weight 250, input counts 1, 2, 4, and 8, and trial lengths 1, 2, 4, 8, and 16. 300 draws per pair, seed 11. |
| `qr_seeds` | Input rate 1, duration 60, and two synapses. The input, weight, initial-state, and QR-basis seeds each vary over 20 runs. |
| `random_weights` | 100 synapses with Gaussian weights at gains 1, 10, 30, 100, and 300. 1,000 draws per gain, duration 40, seed 21. |

## Results

The notebook shows the figures inline and writes SVGs and `RUN_RESULTS.md` to `outputs/`. Rerunning a figure or check updates its section of the report. Set `OUTPUT_DIR = bench.OUTPUT_DIR / "my-run"` to save a separate run.

The pseudospike figure reuses `outputs/data/pseudospike_data.npz`. Set `RECOMPUTE_PSEUDOSPIKE = True` to regenerate it.
Earlier figure exports are in `outputs/reference/`.
