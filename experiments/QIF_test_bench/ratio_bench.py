"""Read-out ratio ablation: N = 10 neurons, k = round(ratio * N) read-outs (ratio 0.1 = 9 hidden ... 1.0 = none
hidden), 15 rules, 5 seeds, 10 000 trials, on the cyclic task with slightly jittered input (Tester).

Use the readout-ratio batch cell in QIF_test_bench.ipynb for parallel jobs.

Each job returns the loss of every trial, weights, rule
gradient and exact gradient every CHECKPOINT_EVERY trials, the teacher's picked B per phase (perturbation teacher)
or its fit (H1), the final rule state, and the tests (jittered input and firing order) before and after training.
"""

import os
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "True")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault(
    "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)

import jax
import jax.numpy as jnp
import numpy as np

from spikegd.QIF_test_bench.network import (
    Background,
    InputChannels,
    NetConfig,
    WeightInit,
    build_net,
)
from spikegd.QIF_test_bench.results import RunResults, as_results, mean_and_sd
from spikegd.QIF_test_bench.rules import ExactGradient, eprop, h1, rflo
from spikegd.QIF_test_bench.tasks import CyclicTask
from spikegd.QIF_test_bench.tester import Tester
from spikegd.QIF_test_bench.training import (
    ExactGradientAt,
    RuleGradient,
    Trainer,
    TrainerConfig,
    Weights,
)

jax.config.update("jax_enable_x64", True)

# %%
############################
### The bench
############################
N_NEURONS = 10
RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
SEEDS = (0, 1, 2, 3, 4)
N_TRIALS = 10_000
CHECKPOINT_EVERY = 100
TEACHER_PHASES = (
    5  # the perturbation teacher's defaults (qif_bench): P = 5, R = 3, M = 16,
)
# sigma = 0.05, trimmed mean (0.1), B drawn from N(mean, se^2)
JACOBIANS = {"murray": "murray", "e-form": "e", "exact_form": "exact_own"}

# %%
############################
### The network and task (the old bench's: input w = 4 at rate 1 on every neuron, w = -1 everywhere)
############################
BACKGROUND_RATE, BACKGROUND_WEIGHT = 1.0, 4.0
W_OUT0 = (0.5, 1.5)  # W_out(0) ~ U(0.5, 1.5) per seed
N_CYCLES = 2  # every read-out fires twice (qif_bench base task cycle2), at any k
FREE_SIGNS = True  # no Dale constraint (qif_bench: clip_inhibitory = False)

# %%
############################
### The tester
############################
TRAIN_JITTER = 0.05
TEST_JITTERS = (0.05, 0.1, 0.25, 0.5, 1.0)
N_TEST = 10
SUMMARY_FIELDS = (
    "losses",
    "rule_gradient/weights_net",
    "exact_gradient/weights_net",
    *(
        f"test/after/{sigma:g}/{metric}"
        for sigma in (0, *TEST_JITTERS)
        for metric in ("loss", "order_score", "first_order")
    ),
)


def rules():
    """name -> a function seed -> rule object."""
    out = {
        "exact": lambda seed: ExactGradient(),
        "H1": lambda seed: h1(seed=seed),
        "H1+copy": lambda seed: h1(seed=seed, P=5, copy=True),
        "reservoir": lambda seed: ExactGradient("reservoir", ("w_out",)),
    }
    for label, jacobian in JACOBIANS.items():
        out[f"RFLO_randB@{label}"] = lambda seed, j=jacobian: rflo(j, seed=seed)
        out[f"RFLO_teachB@{label}"] = lambda seed, j=jacobian: rflo(
            j, "teacher", TEACHER_PHASES, seed=seed
        )
        out[f"RFLO_teachB+copy@{label}"] = lambda seed, j=jacobian: rflo(
            j, "teacher", TEACHER_PHASES, copy=True, seed=seed
        )
    out["eprop_random"] = lambda seed: eprop("random", seed=seed)
    out["eprop_symmetric"] = lambda seed: eprop("symmetric", seed=seed)
    return out


def jobs():
    """Teacher jobs first (the longest), then the rest."""
    names = list(rules())
    slow = [name for name in names if "teachB" in name]
    order = slow + [name for name in names if name not in slow]
    return [
        f"{name}|{ratio:g}|{seed}"
        for name in order
        for ratio in RATIOS
        for seed in SEEDS
    ]


def run_path(out, job):
    name, ratio, seed = job.split("|")
    safe = name.replace("@", "_at_").replace("+", "_plus_")
    return Path(out) / "runs" / f"{safe}__r{ratio}__s{seed}.npz"


def build(ratio, seed):
    n_readout = max(1, int(round(ratio * N_NEURONS)))
    net = build_net(
        NetConfig(
            architecture="fc_rnn",
            neurons_per_layer=[N_NEURONS],
            n_input_neurons=0,
            n_readout_neurons=n_readout,
            input_channels=InputChannels(n_input_channels=0),
            background=Background(
                rate=BACKGROUND_RATE, weight=BACKGROUND_WEIGHT, seed=seed
            ),
            recurrent_init=WeightInit(scheme="constant", scale=1.0),
        )
    )
    if FREE_SIGNS:
        net.neuron_signs = np.zeros_like(net.neuron_signs)
    params = net.init_params()
    rng = np.random.default_rng(10_000 + seed)
    params["w_out"] = jnp.asarray(rng.uniform(*W_OUT0, size=params["w_out"].shape))
    task = CyclicTask(cycles_per_readout=N_CYCLES / n_readout)
    return net, params, task


def run_job(job, out, n_trials):
    results = RunResults(out)
    key = run_path("", job)
    if key in results:
        print(f"{job}: done already")
        return
    results.save(key, compute_job(job, n_trials))


def compute_job(job, n_trials):
    name, ratio, seed = job.split("|")
    ratio, seed = float(ratio), int(seed)
    net, params, task = build(ratio, seed)
    tester = Tester(
        train_jitter=TRAIN_JITTER, test_jitters=TEST_JITTERS, n_test=N_TEST, seed=seed
    )
    task = tester.wrap(task, net)
    rule = rules()[name](seed)
    config = TrainerConfig(
        n_trials=n_trials,
        checkpoints_across_trials=max(1, n_trials // CHECKPOINT_EVERY),
        seed=seed,
    )
    trainer = Trainer(
        net,
        task,
        rule,
        config,
        metrics=[Weights(), RuleGradient(), ExactGradientAt()],
        params=params,
    )
    start = time.time()
    before = tester.evaluate(trainer, trainer.params, raw=True)
    record = trainer.train()
    after = tester.evaluate(trainer, trainer.params, raw=True)
    seconds = time.time() - start
    data = tester.run_data(
        trainer,
        record,
        dict(before=before, after=after),
        extra=dict(
            job=job,
            ratio=ratio,
            seed=seed,
            n_readout=int(task.k),
            seconds=seconds,
            net=dict(
                N=N_NEURONS,
                background_rate=BACKGROUND_RATE,
                background_weight=BACKGROUND_WEIGHT,
                w_out0=W_OUT0,
                n_cycles=N_CYCLES,
                free_signs=FREE_SIGNS,
            ),
        ),
    )
    tail = max(1, n_trials // 40)
    print(
        f"{job}: train loss {np.mean(record.losses[:tail]):.4f} -> {np.mean(record.losses[-tail:]):.4f}, "
        f"test (sigma {TEST_JITTERS[0]:g}) {np.mean(after[f'{TEST_JITTERS[0]:g}']['loss']):.4f}, "
        f"order {np.mean(after[f'{TEST_JITTERS[0]:g}']['order_score']):.2f}  ({seconds:.0f}s)",
        flush=True,
    )
    return data


# %%
############################
### Summary
############################


def cosine(first, second):
    first, second = first.reshape(len(first), -1), second.reshape(len(second), -1)
    norms = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    return np.where(
        norms > 0, np.sum(first * second, 1) / np.where(norms > 0, norms, 1.0), np.nan
    )


def row_cosines(rule, exact, n_readout):
    """Mean gradient alignment of the readout and hidden rows across checkpoints."""
    dot = np.sum(rule * exact, axis=2)
    norm = np.linalg.norm(rule, axis=2) * np.linalg.norm(exact, axis=2)
    rows = np.full_like(dot, np.nan)
    np.divide(dot, norm, out=rows, where=norm > 0)
    return mean_and_sd(rows[:, -n_readout:])[0], mean_and_sd(rows[:, :-n_readout])[0]


def summarize(out):
    """Return table rows and a figure. Per rule and ratio, mean and sd over seeds of the final train loss (last 2.5% of
    trials), the test loss and order score at every test sigma, and the median cosine of the recurrent update with
    the exact gradient over training. Also a summary figure of the final train and test loss against the
    ratio."""
    results = as_results(out)
    rows, missing = [], 0
    for name in rules():
        for ratio in RATIOS:
            values = []
            for seed in SEEDS:
                data = results.get(
                    run_path("", f"{name}|{ratio:g}|{seed}"), SUMMARY_FIELDS
                )
                if data is None:
                    missing += 1
                    continue
                losses = data["losses"]
                entry = dict(train=np.mean(losses[-max(1, len(losses) // 40) :]))
                for sigma in ("0",) + tuple(f"{s:g}" for s in TEST_JITTERS):
                    entry[f"test_{sigma}"] = np.mean(data[f"test/after/{sigma}/loss"])
                    entry[f"order_{sigma}"] = np.mean(
                        data[f"test/after/{sigma}/order_score"]
                    )
                    entry[f"first_{sigma}"] = np.mean(
                        data[f"test/after/{sigma}/first_order"]
                    )
                if "rule_gradient/weights_net" in data:
                    entry["cos_rec"] = np.nanmedian(
                        cosine(
                            data["rule_gradient/weights_net"],
                            data["exact_gradient/weights_net"],
                        )
                    )
                values.append(entry)
            if values:
                row = dict(rule=name, ratio=ratio, n_seeds=len(values))
                for key in values[0]:
                    row[key], row[key + "_sd"] = mean_and_sd(
                        [value[key] for value in values]
                    )
                rows.append(row)
    if not rows:
        print("no finished runs")
        return rows, None
    results.write_table("table.csv", rows)
    print(f"{len(rows)} (rule, ratio) cells, {missing} runs missing")
    sigma = f"{TEST_JITTERS[0]:g}"
    print(f"{'rule':28s} " + " ".join(f"{ratio:>13g}" for ratio in RATIOS))
    for name in rules():
        cells = {row["ratio"]: row for row in rows if row["rule"] == name}
        line = []
        for ratio in RATIOS:
            row = cells.get(ratio)
            line.append(
                f"{row['train']:.3f}/{row[f'test_{sigma}']:.3f}" if row else "-"
            )
        print(f"{name:28s} " + " ".join(f"{cell:>13s}" for cell in line))
    print(f"(cells: final train loss / test loss at input jitter {sigma})")
    try:
        from matplotlib.figure import Figure
    except ImportError:
        return rows, None
    figure = Figure(figsize=(15, 4.5))
    axes = figure.subplots(1, 3)
    for name in rules():
        cells = [row for row in rows if row["rule"] == name]
        ratios = [row["ratio"] for row in cells]
        for axis, key in zip(axes, ("train", f"test_{sigma}", f"order_{sigma}")):
            axis.errorbar(
                ratios,
                [row[key] for row in cells],
                [row[key + "_sd"] for row in cells],
                label=name,
                marker="o",
                markersize=3,
                capsize=2,
            )
    for axis, title in zip(
        axes,
        (
            "final train loss",
            f"test loss, input jitter {sigma}",
            f"order score, input jitter {sigma}",
        ),
    ):
        axis.set_xlabel("read-out ratio k / N")
        axis.set_title(title)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[2].legend(fontsize=6)
    figure.tight_layout()
    if results.directory is not None:
        figure.savefig(results.directory / "summary.png", dpi=150)
        figure.savefig(results.directory / "summary.svg")
    return rows, figure
