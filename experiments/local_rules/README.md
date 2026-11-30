# Local learning rules

This folder contains the QIF RFLO benchmark and the spike-time learning-rule ablations for *Exact Gradients of QIF Neurons and Online Learning Rules*. The RFLO benchmark compares exact and readout-only controls with local rules that use random or teacher-fitted feedback. The published spike-time workflow fits corrections to recorded exact gradients, then compares exact, local, and fitted rules under input jitter and perturbed initial weights.

```text
experiments/local_rules/
  rflo_bench.ipynb  RFLO demos, batch sweeps, and paper ablations
  local_rules.py   Notebook workflow helpers, paper panels, and tables
  bench_results/   Saved RFLO runs, job lists, and logs
  README.md        Setup and reproduction instructions
spikegd/local_rules/
  config.py        Reproducibility settings, constants, and output paths
  gradients.py     Eligibility traces, spike counts, and Lyapunov probes
  rflo.py          RFLO system, rule definitions, teacher, and ablation grid
  paper.py         Spike-time tasks, training, fitting, rates, and reproduction checks
```

## Notebook

From the repository root, install the package and open the notebook in the same Python environment.

```sh
python -m pip install -e .
python -m jupyter notebook experiments/local_rules/rflo_bench.ipynb
```

Use **Run All** in a fresh Python kernel. Setup enables CPU, float64, and the original JAX Threefry behavior before importing JAX. The default demonstration runs ten trials per rule and includes one teacher correction. The notebook plots the readout at initialization, loss curves, and the teacher's feedback values. It also lists the full grid and has an optional four-trial preview of the published spike-time task.

## RFLO benchmark

Open **Run full workflows** in [rflo_bench.ipynb](rflo_bench.ipynb). In **RFLO jobs**, use `RFLO_FILTER` to match job names or `RFLO_JOB_INDICES` to select specific indices. Enable `SHOW_RFLO_JOBS` for a preview or `RUN_RFLO_BATCH` to run the selection. Set `RFLO_WORKERS` for parallel jobs and `RFLO_OUTPUT` for the results folder. The cell writes a job list, per-job logs, and `summary.csv` and reuses completed runs. To summarize saved runs, enable `SUMMARIZE_RFLO`.

## Published spike-time ablations

Enable the relevant cells under **Run full workflows** and run them in this order.

1. **Record exact-gradient runs**. Set `PAPER_RECORD_INPUTS` to the input indices you need. Existing recordings are reused.
2. **Fit corrections**. Use `PAPER_FIT_INPUT_COUNTS` to control how many recorded inputs each fit uses. Enable `REFIT_EXISTING` to replace existing fits.
3. **Train the paper ablations**. Enable the batch for exact, local, and selected fitted rules, or fill `PAPER_TRAIN_CASES` with individual runs. The batch reuses saved runs.
4. **Measure firing rates** and **Generate paper panels and tables**. Set `PAPER_RATE_CASES` to compute rates before generating the associated panels. The notebook displays saved SVG panels inline. Enable `RUN_PAPER_PANELS` to refresh them.
5. **Check reproduced losses**. This optional cell retrains the first three runs per case for 400 trials and compares them with the saved exact, local, and base-fit runs.

For the input-count comparison, use `PAPER_RECORD_INPUTS = range(20)` and `PAPER_FIT_INPUT_COUNTS = (1, 5, 10, 20)`. Then set `PAPER_FITS = ("base_in5", "base_in10", "base_in20")` to select those fitted rules in the training batch.

### Task and fitting parameters

The paper constants are in [config.py](../../spikegd/local_rules/config.py).

`task` The task of Klos & Memmesheimer: N = 10 neurons, T = 10, two target neurons with 7 and 2 target spikes, one
excitatory and one inhibitory Poisson input per neuron (rate 1, weights ±5), seed 7, zero start.

`perturb` Input jitter: every input time shifted by sigma xi, xi ~ N(0, 1), drawn once per run; sigma = 0.25, 0.5,
0.75, 1, 1.5, 2; three seeds each; level 0 is the task input (one run).

`init` Perturbed initial weights: w0 = (w_sigma / sqrt N) xi on the task input; same levels and seeds.

`training` 10,000 trials, AdaBelief, learning rate 1e-2 exp(-n / 2000); cosines and Lyapunov exponents every 200
trials; final loss is the mean of the last 250 trials.

`fit` The exact run on the task input, every 10th trial recorded, alternate blocks of 50 recordings held out;
ridges r_A = 1, r_C = 1e-3, r_C,off = 1; the first 8 outputs of each hidden neuron.

`fit configurations` base; A = 0 (`noA`); C = 0 (`noCx`); C_off = 0 (`noCoff`); C = C_off = 0 (`noC`); each ridge
swept over 1e-5 to 2 with the other two at base (`rA_*`, `rC_*`, `rCoff_*`).

`fit inputs` The base fit made on n = 1, 5, 10, 20 inputs; input 0 is the task input, input k > 0 a new Poisson
sample with key 3000 + k and the same targets.

`rates` Spikes of each neuron at every checkpoint of every run, binned in bins of 0.5 over the trial and averaged
over checkpoints.

## Paper figures and tables

| paper | files in `output/figs` | made by |
|---|---|---|
| Fig. 2 (a) loss curves at level 0, (b) final loss vs sigma, (c) final loss vs w_sigma | `panels/loss_perturb_level0`, `final_perturb`, `final_init` | **Generate paper panels and tables** |
| Table 2, final loss x 1e3 per rule and level | `table_final_loss.tex` | **Generate paper panels and tables** |
| Fig. 13, cosine with the exact gradient, target / hidden neuron | `panels/cos_<case>_target`, `cos_<case>_offtarget` | **Generate paper panels and tables** |
| Figs. 14 and 15 (a) largest Lyapunov exponent, (b) switches, (c-e) ridge sweeps | `panels/lyap_<case>`, `switches_<case>`, `ridge_<case>_<rA, rC, rCoff>` | **Generate paper panels and tables** |
| Fig. 16 (a, b) final loss for fits on n inputs, (c, d) rate correlation with the teacher's run | `panels/final_<case>_inputs`, `rate_match_<case>` | **Generate paper panels and tables** |
| Table 3, final loss for fits on n inputs | `table_fit_inputs.tex` | **Generate paper panels and tables** |

Fig. 14 is input jitter (`<case>` = `perturb`) and Fig. 15 perturbed initial weights (`init`). Every panel is saved
as svg and pdf; the paper includes the pdf files from `figs/abl/`, so copy the panels and both tables there after
new runs. **Generate paper panels and tables** also writes `loss_init_level0` (the same run as `loss_perturb_level0`) and
`rate_<case>_<rule>`, which are not in the paper.

## Data

`output/data` holds `fit_data.npz` (the recording on the task input), `fit_inputs/` (inputs 1-19), `fits/` (one
json per fit configuration), `ablation/` (one `train_v2_<case>_<rule>.npz` per rule and case) and `rates/`. The saved
runs keep `level`, `seed`, `probe_trials` and, with `<r>` = exact, local or fitted, `<r>_loss` per trial and
`<r>_theta`, `<r>_cos`, `<r>_gnorm_exact`, `<r>_lyap`, `<r>_lyap_block`, `<r>_n_events` every 200 trials. The
per-trial update norms and spike counts (`<r>_gnorm`, `<r>_counts`) were removed to keep the data small; the training cells still write them.
