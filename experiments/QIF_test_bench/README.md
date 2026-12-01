# QIF test bench

Compare exact autodiff, a readout-only reservoir, H1, RFLO, and e-prop on the cyclic task. The readout-ratio benchmark varies the number of readouts in a 10-neuron network. The fixed-k benchmark keeps two readouts and varies the network size.

## Run the benchmarks

From the repository root, install the package and open the [QIF notebook](QIF_test_bench.ipynb) in the same Python environment.

```sh
python -m pip install -e .
python -m jupyter notebook experiments/QIF_test_bench/QIF_test_bench.ipynb
```

Run the setup cells and **Batch configuration** in a fresh kernel. Each workflow starts when you run its cell. **Run All** executes every workflow.

- **Readout ratio** and **Fixed-k training** run the main benchmarks and plot their summaries.
- **Transfer** uses input jitter or perturbed initial weights. Run the corresponding training cell first so teacher rules can replay saved supervision.
- **Curvature** analyzes completed runs from the benchmark selected by `curvature_bench`.
- **Murray rule and teacher comparison** compares six variants on the cyclic task.

Set `batch_workers` for parallelism and `batch_trials` for trials per job. Filters match substrings of job IDs. Ratio transfer also supports `ratio_transfer_pattern` as a regular expression. For a short run, set `batch_workers = 1`, `batch_trials = 10`, and `ratio_filter = "exact|0.3|0"`, then run **Readout ratio**.

## Results

| Workflow | Location under `outputs/` |
| --- | --- |
| Ratio training | `ratio_results/runs/` |
| Fixed-k training | `fixed_k_results/runs/` |
| Transfer | `transfer/<case>_<level>/runs/` inside the corresponding benchmark folder |
| Curvature | `curvature/` inside the selected benchmark folder |

Each job writes an NPZ archive. Summary tables and training figures sit alongside the run directories. Completed jobs are reused across kernel restarts. Choose a new output subfolder to rerun the same jobs with different settings, or set `ratio_output` or `fixed_k_output` to `None` to keep that benchmark in memory.

Training and transfer archives contain per-trial losses, checkpoint weights and gradients, initial and final parameters, the target, and evaluation inputs, readouts, and spike events. Load them with `np.load(path, allow_pickle=False)`. Under `test/<before|after>/<jitter>/`, the two entries at `input_offsets[i:i+2]` delimit sample `i` in the flattened input arrays. Curvature archives contain per-input Hessians and matched exact-run results when available.
