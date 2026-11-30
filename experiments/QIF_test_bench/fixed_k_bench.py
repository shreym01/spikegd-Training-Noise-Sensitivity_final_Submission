"""Fixed-k bench: k = 2 read-outs at every network size, N = 20, 10, 7, 5, 4, 3, 2, so the read-out ratio k / N runs
0.1, 0.2, 0.29, 0.4, 0.5, 0.67, 1.0 while the task stays the same (the same y* at every N: the two read-outs fire in
turn, A B A B, each twice; W* and the target times drawn with the same seeds; the ratio bench's base task at k = 2).
Connectivity: every neuron connects to every other neuron, no self-synapses (N_READOUT = 1 with N = 1 would give the
single neuron one synapse onto itself). Everything else is ratio_bench.py's: the 12 rules, 5 seeds, 10 000 trials,
the input (rate 1, weight 4 per neuron), w = -1, W_out(0) ~ U(0.5, 1.5), no Dale constraint, the Tester (training
jitter 0.05; tests at 0.05 ... 1.0; order test) and what is saved per run.


Run files: fixed_k_results/runs/<rule>__N<N>__s<seed>.npz (the layout of ratio_bench's).

Transfer test (tester.py), after the main runs: under each condition of TRANSFER (input jitter of the base input,
or a perturbation of the initial weights, at each level), every rule trains again. The supervised rules (teacher B,
H1) get the supervision of their finished main run frozen and replayed, with no teacher; exact, reservoir and random
B train as usual under the same condition, as references.


Transfer run files: fixed_k_results/transfer/<case>_<level>/runs/<rule>__N<N>__s<seed>.npz.
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "True")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import time  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

from spikegd.QIF_test_bench.tasks import CyclicTask  # noqa: E402
from spikegd.QIF_test_bench.training import ExactGradientAt, RuleGradient, Weights  # noqa: E402
from spikegd.QIF_test_bench.network import Background, InputChannels, NetConfig, SelfConnections, WeightInit, build_net  # noqa: E402
from experiments.QIF_test_bench.ratio_bench import (BACKGROUND_RATE, BACKGROUND_WEIGHT, CHECKPOINT_EVERY, FREE_SIGNS, N_CYCLES,  # noqa: E402
                         N_TEST, SEEDS, TEST_JITTERS, TRAIN_JITTER, W_OUT0, cosine, rules)
from spikegd.QIF_test_bench.tester import TRANSFER_CASES, TRANSFER_LEVELS, Tester  # noqa: E402
from spikegd.QIF_test_bench.training import Trainer, TrainerConfig  # noqa: E402

TRANSFER = {case: TRANSFER_LEVELS for case in TRANSFER_CASES}   # the paper's levels 0.25 ... 2.0, both cases
TRANSFER_SEEDS = (0, 1, 2)                                         # local_rules/config.py: N_SEEDS = 3
N_READOUT = 2
N_VALUES = (20, 10, 7, 5, 4, 3, 2)          # k / N = 0.1, 0.2, 0.29, 0.4, 0.5, 0.67, 1.0 (N = round(k / ratio) for the
                                            # ratios 0.1 ... 1.0 of ratio_bench.py; repeated N run once)


def jobs():
    """Teacher jobs first, largest N first (the longest), then the rest."""
    names = list(rules())
    slow = [name for name in names if "teachB" in name]
    order = slow + [name for name in names if name not in slow]
    return [f"{name}|{n_neurons}|{seed}" for name in order for n_neurons in N_VALUES for seed in SEEDS]


def run_path(out, job):
    name, n_neurons, seed = job.split("|")
    safe = name.replace("@", "_at_").replace("+", "_plus_")
    return Path(out) / "runs" / f"{safe}__N{n_neurons}__s{seed}.npz"


def build(n_neurons, seed):
    """N neurons, the last N_READOUT read out, the rest hidden; the same task at every N. N > 1: all-to-all, no
    self-synapses. N = 1: the neuron's only recurrent synapse is onto itself."""
    self_connections = SelfConnections(enabled=True, n_per_layer=[1]) if n_neurons == 1 else SelfConnections()
    net = build_net(NetConfig(
        architecture="fc_rnn", neurons_per_layer=[n_neurons], n_input_neurons=0, n_readout_neurons=N_READOUT,
        input_channels=InputChannels(n_input_channels=0),
        background=Background(rate=BACKGROUND_RATE, weight=BACKGROUND_WEIGHT, seed=seed),
        recurrent_init=WeightInit(scheme="constant", scale=1.0), self_connections=self_connections))
    if FREE_SIGNS:
        net.neuron_signs = np.zeros_like(net.neuron_signs)
    params = net.init_params()
    rng = np.random.default_rng(10_000 + seed)
    params["w_out"] = jnp.asarray(rng.uniform(*W_OUT0, size=params["w_out"].shape))
    task = CyclicTask(cycles_per_readout=N_CYCLES / N_READOUT)
    return net, params, task


def supervised(name):
    """Rules whose supervision comes from a teacher (and is frozen in the transfer test)."""
    return "teachB" in name or name == "H1"


def train_and_save(job, path, net, params, task, tester, rule, n_neurons, seed, n_trials, extra=None):
    """Train, test before and after, save (Tester.save) and print one line."""
    config = TrainerConfig(n_trials=n_trials, checkpoints_across_trials=max(1, n_trials // CHECKPOINT_EVERY),
                           seed=seed)
    trainer = Trainer(net, task, rule, config, metrics=[Weights(), RuleGradient(), ExactGradientAt()], params=params)
    start = time.time()
    before = tester.evaluate(trainer, trainer.params)
    record = trainer.train()
    after = tester.evaluate(trainer, trainer.params)
    seconds = time.time() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    tester.save(path, trainer, record, dict(before=before, after=after),
                extra=dict(job=job, N=n_neurons, ratio=N_READOUT / n_neurons, seed=seed, n_readout=N_READOUT,
                           seconds=seconds, **(extra or {}),
                           net=dict(N=n_neurons, background_rate=BACKGROUND_RATE, background_weight=BACKGROUND_WEIGHT,
                                    w_out0=W_OUT0, n_cycles=N_CYCLES, free_signs=FREE_SIGNS)))
    tail = max(1, n_trials // 40)
    sigma = f"{TEST_JITTERS[0]:g}"
    print(f"{job}: loss {record.losses[0]:.4f} (trial 0), {np.mean(record.losses[:tail]):.4f} -> "
          f"{np.mean(record.losses[-tail:]):.4f} (first / last {tail}), test (sigma {sigma}) "
          f"{np.mean(after[sigma]['loss']):.4f}, order {np.mean(after[sigma]['order_score']):.2f}  ({seconds:.0f}s)",
          flush=True)


def make_tester(seed):
    return Tester(train_jitter=TRAIN_JITTER, test_jitters=TEST_JITTERS, n_test=N_TEST, seed=seed)


def run_job(job, out, n_trials):
    name, n_neurons, seed = job.split("|")
    n_neurons, seed = int(n_neurons), int(seed)
    path = run_path(out, job)
    if path.exists():
        print(f"{job}: done already")
        return
    net, params, task = build(n_neurons, seed)
    tester = make_tester(seed)
    task = tester.wrap(task, net)
    train_and_save(job, path, net, params, task, tester, rules()[name](seed), n_neurons, seed, n_trials)


# ---- transfer test ----

def transfer_jobs():
    """Every rule under every transfer condition (supervised rules first: they replay a finished main run)."""
    names = list(rules())
    order = [name for name in names if supervised(name)] + [name for name in names if not supervised(name)]
    return [f"{case}|{level:g}|{name}|{n_neurons}|{seed}" for case, levels in TRANSFER.items() for level in levels
            for name in order for n_neurons in N_VALUES for seed in TRANSFER_SEEDS]


def transfer_path(out, job):
    case, level, name, n_neurons, seed = job.split("|")
    return run_path(Path(out) / "transfer" / f"{case}_{level}", f"{name}|{n_neurons}|{seed}")


def run_transfer(job, out, n_trials):
    case, level, name, n_neurons, seed = job.split("|")
    level, n_neurons, seed = float(level), int(n_neurons), int(seed)
    path = transfer_path(out, job)
    if path.exists():
        print(f"{job}: done already")
        return
    net, params, task = build(n_neurons, seed)
    tester = make_tester(seed)
    task = tester.wrap(task, net)
    params = tester.transfer(task, net, params, case, level)
    rule = rules()[name](seed)
    source = None
    if supervised(name):
        source = run_path(out, f"{name}|{n_neurons}|{seed}")
        if not source.exists():
            raise SystemExit(f"{job}: the main run {source} is missing; run the main bench first")
        rule = tester.frozen(rule, Tester.load_supervision(source))
    train_and_save(job, path, net, params, task, tester, rule, n_neurons, seed, n_trials,
                   extra=dict(transfer=dict(case=case, level=level, mode=tester.transfer_mode,
                                            source=str(source) if source else None)))


def summarize(out):
    """table.csv per rule and N: mean and sd over seeds of the loss at trial 0, the final train loss (mean of the
    last 2.5% of trials), final / trial 0, the test loss and order score at every test sigma, and the median cosine of
    the recurrent update with the exact gradient. Also summary.png against the read-out ratio k / N."""
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    rows, missing = [], 0
    for name in rules():
        for n_neurons in N_VALUES:
            values = []
            for seed in SEEDS:
                path = run_path(out, f"{name}|{n_neurons}|{seed}")
                if not path.exists():
                    missing += 1
                    continue
                data = np.load(path)
                losses = data["losses"]
                final = np.mean(losses[-max(1, len(losses) // 40):])
                entry = dict(initial=losses[0], train=final, relative=final / losses[0])
                for sigma in ("0",) + tuple(f"{s:g}" for s in TEST_JITTERS):
                    entry[f"test_{sigma}"] = np.mean(data[f"test/after/{sigma}/loss"])
                    entry[f"order_{sigma}"] = np.mean(data[f"test/after/{sigma}/order_score"])
                    entry[f"first_{sigma}"] = np.mean(data[f"test/after/{sigma}/first_order"])
                if "rule_gradient/weights_net" in data:
                    entry["cos_rec"] = np.nanmedian(cosine(data["rule_gradient/weights_net"],
                                                           data["exact_gradient/weights_net"]))
                values.append(entry)
            if values:
                row = dict(rule=name, N=n_neurons, ratio=N_READOUT / n_neurons, n_seeds=len(values))
                for key in values[0]:
                    numbers = np.array([value[key] for value in values], float)
                    row[key], row[key + "_sd"] = np.nanmean(numbers), np.nanstd(numbers)
                rows.append(row)
    if not rows:
        print("no finished runs")
        return
    keys = list(rows[0])
    with open(Path(out) / "table.csv", "w") as handle:
        handle.write(",".join(keys) + "\n")
        for row in rows:
            handle.write(",".join(str(row.get(key, "")) for key in keys) + "\n")
    print(f"{len(rows)} (rule, N) cells, {missing} runs missing -> {Path(out) / 'table.csv'}")
    sigma = f"{TEST_JITTERS[0]:g}"
    print(f"{'rule':28s} " + " ".join(f"{f'N={n} ({N_READOUT / n:.2g})':>14s}" for n in N_VALUES))
    for name in rules():
        cells = {row["N"]: row for row in rows if row["rule"] == name}
        line = [f"{cells[n]['train']:.3f}/{cells[n][f'test_{sigma}']:.3f}" if n in cells else "-" for n in N_VALUES]
        print(f"{name:28s} " + " ".join(f"{cell:>14s}" for cell in line))
    print(f"(cells: final train loss / test loss at input jitter {sigma}; the task is the same in every column)")
    try:
        from matplotlib.figure import Figure
    except ImportError:
        return
    figure = Figure(figsize=(15, 4.5))
    axes = figure.subplots(1, 3)
    for name in rules():
        cells = [row for row in rows if row["rule"] == name]
        ratios = [row["ratio"] for row in cells]
        for axis, key in zip(axes, ("train", f"test_{sigma}", f"order_{sigma}")):
            axis.errorbar(ratios, [row[key] for row in cells], [row[key + "_sd"] for row in cells], label=name,
                          marker="o", markersize=3, capsize=2)
    for axis, title in zip(axes, ("final train loss", f"test loss, input jitter {sigma}",
                                  f"order score, input jitter {sigma}")):
        axis.set_xlabel(f"read-out ratio k / N (k = {N_READOUT}, N = {N_READOUT} / ratio)")
        axis.set_title(title)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[2].legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(Path(out) / "summary.png", dpi=150)


def final_loss(path):
    losses = np.load(path)["losses"]
    return np.mean(losses[-max(1, len(losses) // 40):])


def summarize_transfer(out):
    """transfer_table.csv: per condition, rule and N, the mean over seeds of the final train loss, the same rule's
    final loss in its main run (no transfer), their ratio, and the ratio to exact under the same condition."""
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    rows = []
    for case, levels in TRANSFER.items():
        for level in levels:
            for name in rules():
                for n_neurons in N_VALUES:
                    moved, home, reference = [], [], []
                    for seed in TRANSFER_SEEDS:
                        here = transfer_path(out, f"{case}|{level:g}|{name}|{n_neurons}|{seed}")
                        main = run_path(out, f"{name}|{n_neurons}|{seed}")
                        exact = transfer_path(out, f"{case}|{level:g}|exact|{n_neurons}|{seed}")
                        if here.exists():
                            moved.append(final_loss(here))
                            home.append(final_loss(main) if main.exists() else np.nan)
                            reference.append(final_loss(exact) if exact.exists() else np.nan)
                    if moved:
                        rows.append(dict(case=case, level=level, rule=name, N=n_neurons, n_seeds=len(moved),
                                         transfer=np.mean(moved), transfer_sd=np.std(moved), main=np.nanmean(home),
                                         over_main=np.nanmean(np.array(moved) / np.array(home)),
                                         over_exact=np.nanmean(np.array(moved) / np.array(reference))))
    if not rows:
        print("no finished transfer runs")
        return
    keys = list(rows[0])
    with open(Path(out) / "transfer_table.csv", "w") as handle:
        handle.write(",".join(keys) + "\n")
        for row in rows:
            handle.write(",".join(str(row[key]) for key in keys) + "\n")
    print(f"{len(rows)} cells -> {Path(out) / 'transfer_table.csv'}")
    for case, levels in TRANSFER.items():
        for level in levels:
            print(f"\n{case} {level:g}   cells: final loss under transfer (x the same rule's main run, x exact here)")
            print(f"{'rule':28s} " + " ".join(f"{f'N={n}':>20s}" for n in N_VALUES))
            for name in rules():
                cells = {row["N"]: row for row in rows
                         if row["case"] == case and row["level"] == level and row["rule"] == name}
                line = [f"{cells[n]['transfer']:.3f} ({cells[n]['over_main']:.2f}, {cells[n]['over_exact']:.2f})"
                        if n in cells else "-" for n in N_VALUES]
                print(f"{name:28s} " + " ".join(f"{cell:>20s}" for cell in line))
