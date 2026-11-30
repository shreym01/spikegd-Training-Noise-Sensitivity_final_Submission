# QIF test bench

The notebook runs the QIF network, tasks, losses, learning rules, and trainer described in the refactored test bench specification. It includes an RFLO demo, readout-ratio and fixed-k benchmarks, transfer experiments, and diagnostics.

## Run the notebook

From the repository root, install the package and open the notebook in the same Python environment. [QIF_test_bench.ipynb](QIF_test_bench.ipynb)

```sh
python -m pip install -e .
python -m jupyter notebook experiments/QIF_test_bench/QIF_test_bench.ipynb
```

Use **Run All** in a fresh kernel. The default cyclic run generates its own inputs and takes 10 training trials on CPU in float64. The notebook displays the training loss and a sample rollout with the final readout, target, and spike raster. Restart the kernel before changing JAX startup settings.

## File structure

```text
experiments/QIF_test_bench/
  QIF_test_bench.ipynb   Demo, inline figures, optional export, and batch workflows
  bench.py               Demo presets, plots, batch coordination, and Murray comparisons
  ratio_bench.py         Readout-ratio benchmark
  ratio_transfer.py      Transfer experiments for the readout-ratio benchmark
  fixed_k_bench.py       Fixed-k benchmark and transfer experiments
  curvature.py           Curvature analysis of completed runs
  README.md
```

The reusable modules are in `spikegd/QIF_test_bench/`.

| File | Contents |
| --- | --- |
| [network.py](../../spikegd/QIF_test_bench/network.py) | `NetConfig`, `QIFNet`, the event loop and alpha-kernel head, and NPZ export and loading |
| [tasks.py](../../spikegd/QIF_test_bench/tasks.py) | `Sample`, `NetRequirements`, spike encodings, and the cyclic, copy, adding, MNIST, and TIMIT tasks |
| [rules.py](../../spikegd/QIF_test_bench/rules.py) | QIF event maps and Jacobians, exact autodiff, RFLO, H1, and e-prop |
| [training.py](../../spikegd/QIF_test_bench/training.py) | Losses, trainer configuration, checkpoints, records, metrics, and figure interfaces |
| [checks.py](../../spikegd/QIF_test_bench/checks.py) | Shared parameter validation |
| [oracle.py](../../spikegd/QIF_test_bench/oracle.py) | JIT-compiled simulation, exact and perturbed gradients, and spike credit |
| [teachers.py](../../spikegd/QIF_test_bench/teachers.py) | Perturbation-based feedback and H1 ridge fitting |
| [tester.py](../../spikegd/QIF_test_bench/tester.py) | Input jitter, transfer conditions, supervision replay, and run archives |
| [results.py](../../spikegd/QIF_test_bench/results.py) | In-memory results and optional disk archives |

## Configure the demo

Set `task_name` and `task_options` in **Configuration**. Set `jacobian` to `murray`, `e`, `exact_decay`, or `exact_own` to choose the online RFLO variant. Increase `K` in `TrainerConfig` if a later sample exceeds the automatic event cap. Set `evaluation_split = "test"` to inspect a held-out sample for tasks with that split.

| Task | Inputs |
| --- | --- |
| `cyclic` | Seeded Poisson background drive, with a continuous target derived from the network's readout kernel |
| `copy` | Seeded symbol sequences, with one class label per step |
| `add` | Seeded value and marker sequences, with a numeric target |
| `mnist` | Local MNIST IDX files, with one class label per image |
| `timit` | Local TIMIT corpus, with one phone label per frame |

Set `export_path = "network.npz"` to write the network structure and final parameters to an NPZ archive. **Export results** reloads the archive and verifies the parameters and readout. Set `figure_dir = "figures"` to save `loss.png` and `rollout.png`. Relative output paths are resolved under this experiment's Git-ignored `outputs/` folder.

### Dataset setup

For MNIST or TIMIT, set `task_options = {"data_root": "/path/to/dataset"}` in the notebook.

- **MNIST** uses `train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, and `t10k-labels-idx1-ubyte`, with optional `.gz` compression. Place them in `data_root` or its `MNIST/raw` subfolder. To use the optional TorchVision downloader, install TorchVision and add `"download": True` to `task_options`.
- **TIMIT** expects `TRAIN` and `TEST` directories containing dialect and speaker subfolders with `.PHN` and `.WAV` files. To compute features, run `python -m pip install soundfile python_speech_features` in the notebook environment. The notebook keeps computed features in memory. Set `"cache_file": "timit_mfcc39.npz"` in `task_options` to reuse features from `outputs/` across sessions.

## Ratio, fixed-k, and transfer benchmarks

The ratio benchmark varies the number of readouts in a 10-neuron network. The fixed-k benchmark uses two readouts and varies the network size. Both compare exact autodiff, a readout-only reservoir, H1, RFLO, and e-prop on the cyclic task. Transfer runs use input jitter or perturbed initial recurrent weights and replay supervision from the corresponding training run for teacher rules. Curvature analyzes completed training runs.

Under **Run batch benchmarks**, open **Batch configuration** and enable the workflows you want. The default **Run All** runs the short demo.

| Setting | Workflow |
| --- | --- |
| `run_ratio` | Train and summarize the ratio benchmark |
| `run_ratio_transfer` | Run transfer using the completed ratio runs |
| `run_fixed_k` | Train and summarize the fixed-k benchmark |
| `run_fixed_k_transfer` | Run transfer using the completed fixed-k runs |
| `run_curvature` | Analyze completed main runs for the benchmark selected by `curvature_bench` |

Worker processes use the notebook kernel's Python environment and return their results to it. Set `batch_workers` for parallel runs and `batch_trials` for trials per training job. The filters match text in each job ID. Ratio transfer also accepts a regular expression through `ratio_transfer_pattern`.

By default, `ratio_results` and `fixed_k_results` hold completed runs in the kernel. Training figures and job messages are displayed inline, and summary rows are available in the notebook variables. Rerunning a batch cell reuses completed runs until you restart the kernel. After changing `batch_trials`, clear the in-memory runs or start a fresh kernel to retrain the same job IDs.

For large sweeps or to resume after a restart, set `ratio_output = "ratio_results"` or `fixed_k_output = "fixed_k_results"`. That benchmark reads and writes NPZ archives and exports its summary tables and training figure under `outputs/`. Use an absolute path to resume from an existing results directory elsewhere.

For a short ratio smoke test, set `run_ratio = True`, `batch_workers = 1`, `batch_trials = 10`, and `ratio_filter = "exact|0.3|0"`.

Set `run_murray_comparison = True` in **Murray rule and teacher comparison** to run the six-variant diagnostic.

## Trainer behavior

The trainer binds custom tasks or validates standard tasks against the network. For each simulated sample, it passes the events and the readout loss derivative to the learning rule. It applies the optimizer update, projects the parameters to enforce connectivity and Dale's law, and returns the final parameters and metrics in a `Record`.

Teacher phases use exact autodiff for supervision and can record feedback or fitted coefficients for replay. The benchmark uses the alpha-kernel head, and the Klos loss accepts caller-supplied spike times. Future work includes completing the exact and masked RTRL recursion and adding a pseudospike readout.
