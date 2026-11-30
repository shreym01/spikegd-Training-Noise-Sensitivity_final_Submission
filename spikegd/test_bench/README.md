# QIF test bench components

Install the package with `python -m pip install -e .` from the repository root. Run the [experiment notebook](../../experiments/test_bench/README.md) to use the preconfigured CPU float64 bench.

| File | Contents |
| --- | --- |
| `network.py` | `NetConfig` and its settings, `QIFNet` using SpikeGD's event loop, the alpha-kernel head, and NPZ export and loading |
| `tasks.py` | `Sample`, `NetRequirements`, task interfaces, spike encodings, and the cyclic, copy, adding, MNIST, and TIMIT tasks |
| `rules.py` | Closed-form QIF event maps and Jacobians, rule templates, exact autodiff, RFLO, H1, and e-prop presets |
| `training.py` | Four loss functions and `LOSSES`, `Trainer`, `TrainerConfig`, `Checkpoint`, `Record`, and metric and figure interfaces |
| `checks.py` | Argument validation shared by the benchmark components |
| `oracle.py` | JIT-compiled simulation, exact and perturbed gradients, and spike credit |
| `teachers.py` | Perturbation-based feedback and H1 ridge fitting |
| `tester.py` | Jittered inputs, transfer conditions, supervision replay, and run archives |

The trainer binds custom tasks or validates standard tasks against the network, simulates each sample, and evaluates the loss and its derivative with respect to the readout. The rule receives the simulated events and that derivative. The trainer applies the optimizer update and projects parameters to enforce connectivity and Dale's law. It returns the final parameters and metrics in a `Record`.

The notebook's **Export results** cell can archive the fitted parameters and network structure, reload the archive, and compare the readout on a sample.

## Dataset setup

- **MNIST** uses `train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, and `t10k-labels-idx1-ubyte`, with optional `.gz` compression. Place them in the supplied `data_root` or its `MNIST/raw` subfolder. Set `download=True` in `MnistTask` to use the optional TorchVision downloader.
- **TIMIT** expects `TRAIN` and `TEST` directories containing the dialect and speaker subfolders with their `.PHN` and `.WAV` files. Install the feature dependencies with `python -m pip install soundfile python_speech_features`. Features are cached as `timit_mfcc39.npz` under `data_root` by default. Set `cache_file` to change the destination.

The integrated teacher rules use exact autodiff and record the selected feedback or fitted coefficients per phase. The explicit exact and masked RTRL recursion and the pseudospike readout remain future work. The Klos loss is available for caller-supplied spike times.
