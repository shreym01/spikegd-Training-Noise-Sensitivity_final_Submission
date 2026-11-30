# Local learning rules

This folder contains the QIF RFLO benchmark and the spike-time learning-rule ablations for *Exact Gradients of QIF Neurons and Online Learning Rules*. The RFLO benchmark compares exact and readout-only controls with local rules that use random or teacher-fitted feedback. The published spike-time workflow fits corrections to recorded exact gradients, then compares exact, local, and fitted rules under input jitter and perturbed initial weights.

## Run the notebook

From the repository root, install the package and open the notebook in the same Python environment. [rflo_bench.ipynb](rflo_bench.ipynb)

```sh
python -m pip install -e .
python -m jupyter notebook experiments/local_rules/rflo_bench.ipynb
```

Use **Run All** in a fresh kernel so the setup cell configures CPU, float64, and Threefry before importing JAX. The default demo runs ten trials per rule with one teacher correction and plots the initial readout, training loss, and teacher feedback. Set `RUN_PAPER_PREVIEW = True` for a four-trial preview of the published spike-time task.

## File structure

```text
experiments/local_rules/
  rflo_bench.ipynb  RFLO demo, batch sweeps, and paper ablations
  local_rules.py    Notebook workflow helpers, paper panels, and tables
  README.md
  outputs/          Git-ignored experiment files
    bench_results/  RFLO run archives, job lists, logs, and summary
    logs/           Paper training logs
    data/           Paper recordings, fits, ablation runs, and firing rates
    figs/           Paper panels and tables
```

The reusable modules are in `spikegd/local_rules/`.

| File | Contents |
| --- | --- |
| [config.py](../../spikegd/local_rules/config.py) | JAX defaults, published task parameters, and output paths |
| [gradients.py](../../spikegd/local_rules/gradients.py) | QIF eligibility traces, frozen-surround and fitted gradients, spike counts, and Lyapunov probes |
| [rflo.py](../../spikegd/local_rules/rflo.py) | QIF simulation and kernel readout, local rules, teacher phases, ablation grid, and result archives |
| [paper.py](../../spikegd/local_rules/paper.py) | Published spike-time task, perturbations, exact-gradient recording, ridge fitting, training, firing rates, and reproduction checks |

The published task and the RNN experiment share helpers for input, target, and output spikes. [spikegd/utils/rnn.py](../../spikegd/utils/rnn.py)

## RFLO benchmark

Under **Run full workflows**, open **RFLO jobs**. Use `RFLO_FILTER` to match job names or `RFLO_JOB_INDICES` to select specific indices. Enable `SHOW_RFLO_JOBS` to preview the selection or `RUN_RFLO_BATCH` to run it. Set `RFLO_WORKERS` for parallel jobs. The batch reuses completed runs and writes a job list, per-job logs, and `summary.csv` to `RFLO_OUTPUT`, which defaults to `outputs/bench_results/`. To summarize saved runs, enable `SUMMARIZE_RFLO`.

## Published spike-time ablations

Enable the relevant cells under **Run full workflows** and run them in this order.

1. In **Record exact-gradient runs**, enable `RUN_PAPER_RECORD` and set `PAPER_RECORD_INPUTS` to the input indices you need. The cell reuses existing recordings.
2. In **Fit corrections**, enable `RUN_PAPER_FIT` and set `PAPER_FIT_INPUT_COUNTS` to the number of recorded inputs for each fit. Enable `REFIT_EXISTING` to replace existing fits.
3. In **Train the paper ablations**, enable `RUN_PAPER_BATCH` for exact, local, and selected fitted rules, or fill `PAPER_TRAIN_CASES` with individual runs. The batch reuses saved runs.
4. In **Measure firing rates**, set `PAPER_RATE_CASES` to compute rates for the associated panels. In **Generate paper panels and tables**, enable `RUN_PAPER_PANELS` to generate the figures and `RUN_PAPER_TABLES` to generate the LaTeX tables. The cell displays any saved SVG panels inline.
5. In **Check reproduced losses**, enable `RUN_PAPER_CHECK` to retrain the first three runs for each case and rule for 400 trials and compare the losses with the saved exact, local, and base-fit runs.

For the input-count comparison, use `PAPER_RECORD_INPUTS = range(20)` and `PAPER_FIT_INPUT_COUNTS = (1, 5, 10, 20)`. Then set `PAPER_FITS = ("base_in5", "base_in10", "base_in20")` to select those fitted rules in the training batch.

### Task and fitting parameters

The published settings are defined in the package configuration. [config.py](../../spikegd/local_rules/config.py)

| Setting | Published parameters |
| --- | --- |
| Task | 10 neurons, duration 10, two target neurons with 7 and 2 target spikes, one excitatory and one inhibitory Poisson input per neuron (rate 1, weights ±5), seed 7, zero start |
| Input jitter (`perturb`) | Each input time shifts by `sigma * xi` with `xi ~ N(0, 1)` drawn once per run. Levels are 0.25, 0.5, 0.75, 1, 1.5, and 2 with three seeds each. Level 0 uses the original task input. |
| Initial weights (`init`) | `w0 = (w_sigma / sqrt(N)) * xi` on the task input, with the same levels and seed counts |
| Training | 10,000 AdaBelief trials at learning rate `1e-2 * exp(-n / 2000)`, probes every 200 trials, and final loss averaged over the last 250 trials |
| Base fit | Record every 10th trial of the exact rule on the task input. Hold out alternate blocks of 50 recordings. Use the first 8 outputs of each hidden neuron with ridges `r_A = 1`, `r_C = 1e-3`, and `r_C_off = 1`. |
| Fit configurations | `base`, `noA` (A = 0), `noCx` (C = 0), `noCoff` (C_off = 0), and `noC` (C and C_off = 0). Each ridge also sweeps from 1e-5 to 2 with the other two fixed at their base values. |
| Fit inputs | 1, 5, 10, or 20 inputs. Input 0 is the task input. Each input index `k > 0` uses a new Poisson sample with key `3000 + k` and the same targets. |
| Firing rates | Compute rates for each neuron in bins of width 0.5 and average over checkpoints. |

## Paper figures and tables

| Paper output | Path under `outputs/figs/` |
| --- | --- |
| Fig. 2. Loss curves at level 0 and final loss versus input jitter or initial weight scale | `panels/loss_perturb_level0`, `panels/final_perturb`, `panels/final_init` |
| Table 2. Final loss × 1e3 per rule and level | `table_final_loss.tex` |
| Fig. 13. Cosine with the exact gradient for a target and hidden neuron | `panels/cos_<case>_target`, `panels/cos_<case>_offtarget` |
| Figs. 14 and 15. Largest Lyapunov exponent, fit switches, and ridge sweeps | `panels/lyap_<case>`, `panels/switches_<case>`, `panels/ridge_<case>_<tag>` for tags `rA`, `rC`, and `rCoff` |
| Fig. 16. Final loss by fit input count and rate correlation with the teacher's run | `panels/final_<case>_inputs`, `panels/rate_match_<case>` |
| Table 3. Final loss by fit input count | `table_fit_inputs.tex` |

Fig. 14 uses `perturb` and Fig. 15 uses `init`. The notebook saves every panel as SVG and PDF, including `panels/loss_init_level0` for the shared level-zero run and the `panels/rate_<case>_<rule>` firing-rate profiles. To rebuild the paper, place the PDF panels and both tables in its `figs/abl/` directory.

## Data

| Path under `outputs/data/` | Contents |
| --- | --- |
| `fit_data.npz` | Exact-gradient recording on the task input |
| `fit_inputs/` | Recordings for additional inputs |
| `fits/` | One JSON file per fit configuration |
| `ablation/` | One `train_v2_<case>_<rule>.npz` archive per rule and case |
| `rates/` | Firing-rate archives |

New ablation archives contain `level`, `seed`, and `probe_trials`. For rule prefix `<r>` (`exact`, `local`, or `fitted`), they store `<r>_loss`, `<r>_gnorm`, and `<r>_counts` per trial. They also store `<r>_theta`, `<r>_cos`, `<r>_gnorm_exact`, `<r>_lyap`, `<r>_lyap_block`, and `<r>_n_events` every 200 trials. Older archives may omit the per-trial update norms and spike counts.
