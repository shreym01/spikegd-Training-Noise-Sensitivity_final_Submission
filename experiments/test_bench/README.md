# QIF test bench

This experiment uses the same notebook and Python companion layout as [RNN](../rnn/). The notebook runs the QIF network, task, loss, RFLO rule, and trainer described in the refactored test bench specification.

```text
experiments/
  test_bench/
    test_bench.ipynb  Short demo, plots, export, and batch workflows
    bench.py          Experiment presets, plots, and batch worker support
    ratio_bench.py, ratio_transfer.py, fixed_k_bench.py, curvature.py
                   Batch experiment and analysis functions
    murray_tests.py  Short comparisons of the Murray rule and its teacher variants
    README.md      Setup and run instructions
spikegd/
  test_bench/      Reusable network, tasks, rules, and training classes
```

## Run the notebook

From the repository root, install the package and start Jupyter in the same Python environment.

```sh
python -m pip install -e .
python -m jupyter notebook experiments/test_bench/test_bench.ipynb
```

Use **Run All** in a fresh kernel. The default cyclic run uses CPU float64, takes 10 training trials, and needs no external data. The notebook shows the training loss and a sample rollout with the final readout, target, and network spike raster. Set `export_path` to save the trained network and verify the reload. Restart the kernel before changing JAX startup settings.

## Configure the demo

Set `task_name` and `task_options` in the configuration cell. Increase `K` in `TrainerConfig` if the automatic cap is too small for a later sample. In **Export results**, use `export_path` for the trained network and `figure_dir` for `loss.png` and `rollout.png`.

| Task | Inputs |
| --- | --- |
| `cyclic` | Seeded Poisson background drive, with a continuous target derived from the network's readout kernel |
| `copy` | Seeded symbol sequences, with one class label per step |
| `add` | Seeded value and marker sequences, with a numeric target |
| `mnist` | Local MNIST IDX files, with one class label per image |
| `timit` | Local TIMIT corpus, with one phone label per frame |

For MNIST and TIMIT, set `task_options = {"data_root": "/path/to/dataset"}` in the notebook. See the [package README](../../spikegd/test_bench/README.md) for the expected files, optional dependencies, and library usage.

The notebook runner uses the online RFLO variants `murray`, `e`, `exact_decay`, and `exact_own`.

## Ratio, fixed-k, and transfer benchmarks

The ratio benchmark varies the number of readouts in a 10-neuron network. The fixed-k benchmark uses two readouts and varies the network size. Both compare exact autodiff, a readout-only reservoir, H1, RFLO, and e-prop on the cyclic task. Transfer runs use input jitter or perturbed initial recurrent weights and replay saved supervision for teacher rules. Curvature analysis reads completed main runs.

In [test_bench.ipynb](test_bench.ipynb), open **Run batch benchmarks** and enable the cells you want in **Batch configuration**. Batch runs are off by default so **Run All** runs the short demo.

| Setting | Workflow |
| --- | --- |
| `run_ratio` | Train and summarize the ratio benchmark |
| `run_ratio_transfer` | Run transfer using the ratio run archives |
| `run_fixed_k` | Train and summarize the fixed-k benchmark |
| `run_fixed_k_transfer` | Run transfer using the fixed-k run archives |
| `run_curvature` | Analyze completed main runs from `curvature_bench` |

Each job runs in a separate process using the notebook kernel's Python environment. Set `batch_workers` for parallel runs and `batch_trials` for trials per training job. The filters match text in each job ID. Ratio transfer also accepts a regular expression through `ratio_transfer_pattern`. Batch cells write job lists, logs, and summaries to `ratio_results/` or `fixed_k_results/` by default. The **Readout ratio** and **Fixed-k training** cells display the corresponding saved summary figures inline, including when the batch flags are off. Rerunning a cell reuses completed run archives in the selected output folder.

For a short ratio smoke test, set `run_ratio = True`, `batch_workers = 1`, `batch_trials = 10`, and `ratio_filter = "exact|0.3|0"`. Choose a separate `ratio_output` folder for the smoke run.

Enable **Murray rule and teacher comparison** to run the diagnostic across six variants.
