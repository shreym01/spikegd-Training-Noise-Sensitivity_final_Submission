# QIF test bench

Both benchmarks train on the cyclic task and compare exact autodiff, a readout-only reservoir, H1, RFLO, and e-prop. Readout ratio varies the number of readouts in a 10-neuron network. Fixed-k training varies the network size with two readouts.

## Run the benchmarks

Install SpikeGD from the repository root, then launch the notebook in the same Python environment. [QIF notebook](QIF_test_bench.ipynb)

```sh
python -m pip install -e .
python -m jupyter notebook experiments/QIF_test_bench/QIF_test_bench.ipynb
```

Start with the setup and Batch configuration cells in a fresh kernel. Then run the cell for the experiment you want.

- Run Readout ratio or Fixed-k training before the matching transfer cell. Transfer jitters the input or perturbs the initial weights and replays saved teacher supervision.
- Curvature uses completed runs from the benchmark named in `curvature_bench`.
- The H1+copy suite has separate blocks for training, transfer, teacher ablation, and curvature. Run Teacher ablation training before Teacher ablation transfer.
- Perturbation teachers evaluate branches and spike credits in chunks of 48 by default. Lower `teacher_branch_chunk` in Batch configuration to reduce working memory for teacher-ablation jobs. This setting controls batching while keeping the same branch samples.
- Run Teacher ablation comparison or Teacher transfer comparison to review the saved runs. The transfer comparison reports the median final loss relative to the exact gradient over the available perturbation levels.
- The training jitter check compares zero-jitter runs with the fixed-k results. The optimizer check sweeps SGD learning rates, selects a rate, and compares those runs with AdaBelief. Set `optimizer_rate` in Batch configuration to skip the sweep.
- The jitter and optimizer summary cells display comparisons inline and can use existing archives.
- Murray rule and teacher comparison runs six variants on the cyclic task.

For a quick ratio run, set `batch_workers = 1`, `batch_trials = 10`, and `ratio_filter = "exact|0.3|0"`, then run Readout ratio. Filters match text in job IDs. Ratio transfer also accepts a regular expression in `ratio_transfer_pattern`.

## Results

| Workflow | Location under `outputs/` |
| --- | --- |
| Ratio training | `ratio_results/runs/` |
| Fixed-k training | `fixed_k_results/runs/` |
| Transfer | `transfer/<case>_<level>/runs/` inside the corresponding benchmark folder |
| Curvature | `curvature/` inside the selected benchmark folder |
| Teacher ablation | `teacher_ablation_results/` |
| Training jitter check | `jitter_check_results/` |
| Optimizer check | `optimizer_check_results/` |

Each batch job writes one NPZ file by default. Summary tables and training plots go in the benchmark folder. The fixed-k and readout-ratio summaries each save `summary.png` and `summary.svg`. The notebook reuses finished runs, even after a kernel restart. Use a new subfolder if you change the settings for the same job IDs. Set a workflow's `*_output` option to `None` to keep its runs in memory.

The benchmark examples look for MNIST and TIMIT under `outputs/data/mnist/` and
`outputs/data/TIMIT/` by default. Pass `data_root` to use an existing dataset
elsewhere. Archived run logs and the teacher-ablation smoke run are in
`outputs/logs/` and `outputs/abl_smoke/`.

Load an archive with `np.load(path, allow_pickle=False)`. Training and transfer archives store trial losses, checkpoint weights and gradients, initial and final parameters, targets, and test inputs, readouts, and spike events. Under `test/<before|after>/<jitter>/`, use `input_offsets[i:i+2]` to find the start and end of sample `i` in the input arrays. Curvature archives store a Hessian for each input and include the matched exact run when available.
