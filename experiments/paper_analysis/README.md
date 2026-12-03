# Paper figure reproduction

Install the project dependencies from the [repository setup instructions](../../README.md#setup).
Launch [paper_analysis.ipynb](paper_analysis.ipynb) from the repository root.

```sh
python -m jupyter notebook experiments/paper_analysis/paper_analysis.ipynb
```

Run the notebook's setup and configuration cells, then run the block for any
figure. Each block uses the [PaperFigures class](../../spikegd/paper_analysis/figures.py),
displays its figure inline, and saves an SVG to `outputs/`.
Use **Run All** to generate all nine figures. Analysis CSVs and LaTeX tables also
go to `outputs/`. Earlier figure exports are in `outputs/reference/`.

| Output | Input | What it shows |
| --- | --- | --- |
| `fig_B_phases.svg` | `b_and_cos.npz` | Five phases of feedback for hidden neurons at fixed `k`, `N=5`, seeds 0–4. |
| `fig_B_examples.svg` | `b_and_cos.npz` | The two `N=7` examples named in the paper caption, seed 3 neuron 2 and seed 1 neuron 1. |
| `fig_nu_small.svg` | `b_and_cos.npz` | Teacher and random feedback for both readouts at `N=2`, seeds 0–4. |
| `fig_sign.svg`, `sign_agreement.csv` | `b_and_cos.npz` | Agreement of teacher and random feedback signs over five phases versus mean gradient cosine. |
| `fig_nu_shift.svg` | `b_and_cos.npz` | Teacher feedback and random feedback against the standard normal distribution. |
| `fig_hidden_alignment.svg` | `b_and_cos.npz` | Hidden-row gradient cosine over training at `N=20,10,5`. |
| `fig_update_sizes.svg`, `table_update_sizes.tex` | `update_sizes.csv` | Relative gradient size and hidden-weight displacement. |
| `fig_jitter.svg` | `jitter_losses.csv` | Seed means and ranges of post-training test loss. The zero-training-jitter series at `N=20` uses seeds 0 and 2, as specified in the paper. |
| `fig_silent_floors.svg`, `table_silent_floors.tex` | `floors.json`, `final_losses.csv` | Best loss with a subset of readouts firing, compared with initial and final training losses. |

The feedback plots write `runs_used.json` with the archive paths recorded in the inputs.
The jitter CSV records the archive path, rule, seed and test jitter for each held-out loss mean.

## Regenerate the numerical inputs

Run the fixed-`k` and ratio training workflows with the full 10,000 trials and all
seeds, then run fixed-`k` transfer and the zero-training-jitter check. See the
[benchmark README](../QIF_test_bench/README.md). Keep smoke runs in a
different directory because the notebook resumes jobs by filename.

In the paper analysis notebook, enable `USE_BENCHMARK_RUNS` and set `RUNS_DIR` to
the directory containing `fixed_k_results/`, `ratio_results/`, and
`jitter_check_results/`. This defaults to `experiments/QIF_test_bench/outputs/`.
The regenerated results go to `outputs/from_runs/`. Run **Prepare feedback
inputs from benchmark runs** once to share the extracted inputs across feedback
blocks. Enable `RUN_SPIKE_REORDERING` to recompute the transfer spike-order
measurements.

To regenerate the benchmark LaTeX tables, also run curvature for both benchmarks,
teacher ablation training, and the optimizer check in the QIF notebook. Enable
`RUN_BENCHMARK_TABLES` to write the tables to `outputs/from_runs/tables/`.

The [capacity-bound figures](../capacity_bound/README.md) and the
[local-learning ablations](../local_rules/README.md) have their own notebooks.
