"""Configure, train, and inspect a QIF benchmark from the notebook."""

import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from multiprocessing import get_context
from numbers import Integral
from pathlib import Path

# Set the experiment defaults before importing JAX. Shell overrides remain available.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "True")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault(
    "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)

import numpy as np

from experiments._batch import configure_worker
from spikegd.QIF_test_bench.network import (
    Background,
    InputChannels,
    NetConfig,
    WeightInit,
    build_net,
)
from spikegd.QIF_test_bench.rules import ExactGradient, rflo
from spikegd.QIF_test_bench.tasks import (
    AddTask,
    CopyTask,
    CyclicTask,
    MnistTask,
    TimitTask,
)
from spikegd.QIF_test_bench.training import LOSSES, Figure, Trainer, TrainerConfig

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def output_path(path):
    """Resolve an artifact path inside this experiment's outputs directory."""
    destination = (OUTPUT_DIR / path).resolve()
    if not destination.is_relative_to(OUTPUT_DIR.resolve()):
        raise ValueError(f"Output path must be inside {OUTPUT_DIR}: {path}")
    return destination


def format_table(rows, columns=None):
    """Format benchmark summaries for inline display in the notebook."""
    if not rows:
        return "No completed runs to summarize."

    columns = tuple(rows[0]) if columns is None else columns

    def line(values):
        cells = (f"{value:.3g}" if isinstance(value, float) else str(value) for value in values)
        return "| " + " | ".join(cell.replace("|", r"\|") for cell in cells) + " |"

    return "\n".join([
        line(columns),
        line(["---"] * len(columns)),
        *(line(row.get(column, "") for column in columns) for row in rows),
    ])


TASKS = {
    "cyclic": (CyclicTask, dict(dt=0.1)),
    "copy": (
        CopyTask,
        dict(n_symbols=3, sequence_length=3, delay=3, n_train=16, n_test=4),
    ),
    "add": (AddTask, dict(sequence_length=4, n_train=16, n_test=4)),
    "mnist": (MnistTask, dict(n_train=16, n_test=4, data_root=str(OUTPUT_DIR / "data" / "mnist"))),
    "timit": (TimitTask, dict(max_sentences=4, data_root=str(OUTPUT_DIR / "data" / "TIMIT"))),
}


def build_task(name, **options):
    """Build a small task for the example, with overrides for its constructor."""
    task_type, defaults = TASKS[name]
    if name == "timit":
        cache_file = options.get("cache_file")
        options["cache_file"] = output_path(cache_file) if cache_file else False
    return task_type(**(defaults | options))


def build_task_network(task):
    """Build a small recurrent network with the channel counts the task needs."""
    if isinstance(task, CyclicTask):
        config = NetConfig(
            neurons_per_layer=[4],
            n_input_neurons=0,
            n_readout_neurons=2,
            input_channels=InputChannels(0),
        )
    else:
        config = NetConfig(
            neurons_per_layer=[6],
            n_input_neurons=2,
            n_readout_neurons=2,
            input_channels=InputChannels(task.n_input_channels, mode="shared"),
            n_output_channels=task.n_outputs,
        )
    return build_net(config)


def evaluate(trainer, record, index=0, split=None):
    """Run a sample with the final weights and return its readout, events, and loss."""
    split = trainer.config.split if split is None else split
    sample = trainer.task.sample(index, split)
    y, events = trainer.net.forward(
        record.params,
        sample.spikes_in,
        sample.T,
        trainer.K,
        read_at=sample.read_at,
    )
    loss = LOSSES[trainer.task.loss](y, sample.y_star, **trainer.task.loss_kwargs)
    return sample, y, events, float(loss)


class LossFigure(Figure):
    name = "loss"
    needs = ("loss",)

    def draw(self, record, ax=None):
        import matplotlib.pyplot as plt

        self.check(record)
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 3), layout="constrained")
        ax.plot(np.asarray(record.trials) + 1, record.metrics["loss"], marker=".")
        ax.set(xlabel="Training trial", ylabel="Loss", title=record.task)
        return ax.figure


def plot_rollout(task, sample, y, events):
    """Plot the final readout against the target, and the network spike raster."""
    import matplotlib.pyplot as plt

    fig, (ax, raster) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(8, 5),
        layout="constrained",
    )
    read_at = np.asarray(sample.read_at)
    time = read_at if read_at.ndim == 1 else read_at.mean(axis=1)
    if task.loss == "softmax":
        ax.plot(time, sample.y_star, "o-", label="Target")
        ax.plot(time, np.argmax(y, axis=0), "x--", label="Prediction")
        ax.set_ylabel("Class index")
    else:
        for channel, (target, prediction) in enumerate(zip(sample.y_star, y), start=1):
            (line,) = ax.plot(time, target, ".-", label=f"Target {channel}")
            ax.plot(
                time,
                prediction,
                "x--",
                color=line.get_color(),
                label=f"Readout {channel}",
            )
        ax.set_ylabel("Readout")
    ax.legend()

    times, is_input, neuron, _ = map(np.asarray, events)
    spikes = ~is_input & (neuron >= 0)
    raster.scatter(times[spikes], neuron[spikes], marker="|")
    raster.set(xlim=(0, sample.T), xlabel="Time", ylabel="Firing neuron")
    return fig


def _flatten_weight_gradients(grads):
    return np.concatenate(
        [np.asarray(grads[key]).ravel() for key in ("weights_net", "weights_in")]
    )


def _median_gradient_cosine(trainer, n_samples=10):
    """Compare rule and exact gradients for recurrent and input weights at the final parameters."""
    values = []
    for index in range(n_samples):
        sample = trainer.sample(index)
        y, events = trainer.oracle.forward(trainer.params, sample)
        _, dloss_dy = trainer.oracle.loss_and_dloss_dy(y, sample)
        grads, _, _ = trainer.rule.gradient(
            trainer.net,
            trainer.params,
            sample,
            y,
            events,
            dloss_dy,
            trainer.rule_state,
        )
        exact = _flatten_weight_gradients(
            trainer.oracle.value_grad(trainer.params, sample)[1]
        )
        estimate = _flatten_weight_gradients(grads)
        values.append(
            exact
            @ estimate
            / max(np.linalg.norm(exact) * np.linalg.norm(estimate), 1e-30)
        )
    return float(np.median(values))


def _run_murray_variant(rule, n_trials):
    config = NetConfig(
        architecture="fc_rnn",
        neurons_per_layer=[3],
        n_input_neurons=0,
        n_readout_neurons=2,
        input_channels=InputChannels(n_input_channels=0),
        background=Background(rate=1.0),
        recurrent_init=WeightInit(scheme="gaussian", scale=1.0, seed=1),
    )
    net = build_net(config)
    task = CyclicTask()
    trainer = Trainer(
        net, task, rule, TrainerConfig(n_trials=n_trials, checkpoints_across_trials=10)
    )
    start = time.time()
    record = trainer.train()
    losses = record.metrics["loss"]
    return dict(
        name=rule.name,
        first=np.mean(losses[:2]),
        last=np.mean(losses[-2:]),
        cos=_median_gradient_cosine(trainer),
        seconds=time.time() - start,
        record=record,
    )


def compare_murray(n_trials=300):
    """Compare the six Murray variants and return their records."""
    rules = [
        ExactGradient(),
        rflo("murray"),
        rflo("murray", "teacher", 3, branch_trials=2, copies=8),
        rflo("murray", "teacher", 3, copy=True, branch_trials=2, copies=8),
        rflo("murray", "fit", 3),
        rflo("murray", "fit", 3, copy=True),
    ]
    results = []
    for rule in rules:
        result = _run_murray_variant(rule, n_trials)
        results.append(result)
        print(
            f"{result['name']:28s} loss {result['first']:.4f} -> {result['last']:.4f}   "
            f"cos(exact) {result['cos']:+.3f}   {result['seconds']:.0f}s",
            flush=True,
        )
        for info in result["record"].teacher:
            keys = {
                key: value
                for key, value in info.items()
                if key in ("phase", "teacher_loss", "n_branches")
            }
            if "cos_fit" in info:
                keys["cos_local"] = {
                    i: round(v, 3) for i, v in info["cos_local"].items()
                }
                keys["cos_fit"] = {i: round(v, 3) for i, v in info["cos_fit"].items()}
            if "B" in info:
                keys["B"] = np.round(info["B"][:, 0], 3).tolist()
            print("    ", keys, flush=True)
    return results


def _compute_job(run, job, args):
    log = StringIO()
    with redirect_stdout(log), redirect_stderr(log):
        try:
            result = run(job, *args)
        except Exception:
            traceback.print_exc()
            result = None
    return result, log.getvalue()


def run_batch(run, jobs, results, run_path, *, workers, job_args):
    """Run jobs in worker processes and return their data to the notebook."""
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ValueError("The worker count must be a positive integer.")
    keys = {job: run_path("", job) for job in jobs}
    pending = {job: key for job, key in keys.items() if key not in results}
    print(
        f"{len(keys)} jobs selected, {len(keys) - len(pending)} already complete.",
        flush=True,
    )
    if not pending:
        return

    failed = []
    pool = ProcessPoolExecutor(
        max_workers=min(workers, len(pending)),
        mp_context=get_context("spawn"),
        initializer=configure_worker,
    )
    try:
        futures = {}
        for job in pending:
            try:
                args = job_args(job)
                futures[pool.submit(_compute_job, run, job, args)] = job
            except Exception as error:
                print(f"{job}: {error}", flush=True)
                failed.append(job)

        for future in as_completed(futures):
            job = futures.pop(future)
            try:
                data, log = future.result()
                if log:
                    print(log, end="", flush=True)
                if data is None:
                    failed.append(job)
                    continue
                results.save(pending[job], data)
            except Exception as error:
                print(f"{job}: {error}", flush=True)
                failed.append(job)
    finally:
        pool.shutdown(cancel_futures=True)
    if failed:
        raise RuntimeError(f"{len(failed)} batch jobs failed. See the cell output.")
