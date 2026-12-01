# Local learning rules

The RFLO benchmark compares exact gradients, readout-only training, and local rules with random or teacher-fitted feedback. The paper experiments fit corrections to exact gradients, then test them with jittered input and perturbed initial weights.

## Run the notebook

From the repository root, open the [RFLO notebook](rflo_bench.ipynb).

```sh
python -m pip install -e .
python -m jupyter notebook experiments/local_rules/rflo_bench.ipynb
```

Start with a fresh kernel so the setup cell can configure JAX. Run All runs ten trials per RFLO rule by default. Set `RUN_PAPER_PREVIEW = True` to run four trials of the paper task.

In the RFLO jobs cell, select jobs with `RFLO_FILTER` or `RFLO_JOB_INDICES`. Set `SHOW_RFLO_JOBS` to see the list or `RUN_RFLO_BATCH` to run it. `RFLO_WORKERS` sets the number of workers. Completed runs are reused. The archives, job list, logs, and `summary.csv` go to `RFLO_OUTPUT`, which defaults to `outputs/bench_results/`. To regenerate just the summary, set `SUMMARIZE_RFLO`.

## Reproduce the paper ablations

Run these cells in order under Run full workflows.

| Cell | Settings |
| --- | --- |
| Record exact-gradient runs | Enable `RUN_PAPER_RECORD` and choose `PAPER_RECORD_INPUTS`. Existing recordings are reused. |
| Fit corrections | Enable `RUN_PAPER_FIT` and choose `PAPER_FIT_INPUT_COUNTS`. Set `REFIT_EXISTING` to replace saved fits. |
| Train the paper ablations | Enable `RUN_PAPER_BATCH` and select fits with `PAPER_FITS`, or list individual runs in `PAPER_TRAIN_CASES`. |
| Measure firing rates | List the runs to measure in `PAPER_RATE_CASES`. |
| Generate paper panels and tables | Enable `RUN_PAPER_PANELS` and `RUN_PAPER_TABLES`. |
| Check reproduced losses | Enable `RUN_PAPER_CHECK` to retrain the first three runs per case and rule for 400 trials and compare losses. |

For the input-count comparison, set `PAPER_RECORD_INPUTS = range(20)`, `PAPER_FIT_INPUT_COUNTS = (1, 5, 10, 20)`, and `PAPER_FITS = ("base_in5", "base_in10", "base_in20")`.

The main task uses 10 neurons and a trial length of 10. The two target neurons fire 7 and 2 spikes. Each neuron receives two rate-1 Poisson inputs with weights +5 and −5. The base run uses seed 7 and starts at zero. Train for 10,000 trials with AdaBelief at `1e-2 * exp(-n / 2000)`, probe every 200 trials, and average the final loss over the last 250 trials. [Published settings](../../spikegd/local_rules/config.py)

The jitter and initial-weight sweeps use levels 0.25, 0.5, 0.75, 1, 1.5, and 2 with three seeds each, plus the shared level-zero run. The base fit records every tenth exact trial, holds out alternate blocks of 50 recordings, and uses the first eight spikes of each hidden neuron. Its penalties are `r_A = 1`, `r_C = 1e-3`, and `r_C_off = 1`. Additional fit inputs use seed `3000 + k` with the original targets.

## Paper outputs

The `outputs/data/` folder contains exact-gradient recordings (`fit_data.npz` and `fit_inputs/`), fit JSON files (`fits/`), training archives (`ablation/`), and firing rates (`rates/`). Older training archives may lack per-trial update norms and spike counts. Paper training logs go to `outputs/logs/`.

Figures and tables are in `outputs/figs/`. Copy the PDF panels and LaTeX tables to the paper's `figs/abl/` directory to rebuild it.

| Paper output | Files under `outputs/figs/` |
| --- | --- |
| Fig. 2 and Table 2 | `panels/loss_perturb_level0`, `panels/final_perturb`, `panels/final_init`, `table_final_loss.tex` |
| Fig. 13 | `panels/cos_<case>_target`, `panels/cos_<case>_offtarget` |
| Figs. 14–15 | `panels/lyap_<case>`, `panels/switches_<case>`, `panels/ridge_<case>_<tag>` with tags `rA`, `rC`, `rCoff` |
| Fig. 16 and Table 3 | `panels/final_<case>_inputs`, `panels/rate_match_<case>`, `table_fit_inputs.tex` |
