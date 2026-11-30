"""Transfer (brittleness) test of the ratio bench, run after ratio_bench.py has finished. Under each condition - the
input replaced by one jittered copy of it, or the initial recurrent weights perturbed by (level / sqrt(N)) xi - at the
paper's levels 0.25 ... 2.0, every rule trains again on its main run's network and seed. The supervised rules (teacher
B, H1) get the supervision of their finished main run frozen and replayed with no teacher (Tester.frozen); exact,
reservoir and random B train as usual under the same condition, as references.


Run files: ratio_results/transfer/<case>_<level>/runs/<rule>__r<ratio>__s<seed>.npz (the layout of the main runs).
ratio_bench.py itself is not changed (its runs were still going when this was written).
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "True")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import time  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

from spikegd.QIF_test_bench.training import ExactGradientAt, RuleGradient, Weights  # noqa: E402
from experiments.QIF_test_bench.ratio_bench import (BACKGROUND_RATE, BACKGROUND_WEIGHT, CHECKPOINT_EVERY, FREE_SIGNS, N_CYCLES,  # noqa: E402
                         N_NEURONS, N_TEST, RATIOS, TEST_JITTERS, TRAIN_JITTER, W_OUT0, build, rules,
                         run_path)
from spikegd.QIF_test_bench.tester import TRANSFER_CASES, TRANSFER_LEVELS, Tester  # noqa: E402
from spikegd.QIF_test_bench.training import Trainer, TrainerConfig  # noqa: E402

TRANSFER = {case: TRANSFER_LEVELS for case in TRANSFER_CASES}   # the paper's levels 0.25 ... 2.0, both cases
TRANSFER_SEEDS = (0, 1, 2)                                         # local_rules/config.py: N_SEEDS = 3


def supervised(name):
    """Rules whose supervision comes from a teacher (frozen and replayed in the transfer test)."""
    return "teachB" in name or name == "H1"


def jobs():
    names = list(rules())
    order = [name for name in names if supervised(name)] + [name for name in names if not supervised(name)]
    return [f"{case}|{level:g}|{name}|{ratio:g}|{seed}" for case, levels in TRANSFER.items() for level in levels
            for name in order for ratio in RATIOS for seed in TRANSFER_SEEDS]


def transfer_path(out, job):
    case, level, name, ratio, seed = job.split("|")
    return run_path(Path(out) / "transfer" / f"{case}_{level}", f"{name}|{ratio}|{seed}")


def run_job(job, out, n_trials):
    case, level, name, ratio, seed = job.split("|")
    level, ratio, seed = float(level), float(ratio), int(seed)
    path = transfer_path(out, job)
    if path.exists():
        print(f"{job}: done already")
        return
    net, params, task = build(ratio, seed)
    tester = Tester(train_jitter=TRAIN_JITTER, test_jitters=TEST_JITTERS, n_test=N_TEST, seed=seed)
    task = tester.wrap(task, net)
    params = tester.transfer(task, net, params, case, level)
    rule = rules()[name](seed)
    source = None
    if supervised(name):
        source = run_path(out, f"{name}|{ratio:g}|{seed}")
        if not source.exists():
            raise SystemExit(f"{job}: the main run {source} is missing; let ratio_bench finish first")
        rule = tester.frozen(rule, Tester.load_supervision(source))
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
                extra=dict(job=job, ratio=ratio, seed=seed, n_readout=int(task.k), seconds=seconds,
                           transfer=dict(case=case, level=level, mode=tester.transfer_mode,
                                         source=str(source) if source else None),
                           net=dict(N=N_NEURONS, background_rate=BACKGROUND_RATE,
                                    background_weight=BACKGROUND_WEIGHT, w_out0=W_OUT0, n_cycles=N_CYCLES,
                                    free_signs=FREE_SIGNS)))
    tail = max(1, n_trials // 40)
    sigma = f"{TEST_JITTERS[0]:g}"
    print(f"{job}: loss {record.losses[0]:.4f} (trial 0), {np.mean(record.losses[:tail]):.4f} -> "
          f"{np.mean(record.losses[-tail:]):.4f} (first / last {tail}), test (sigma {sigma}) "
          f"{np.mean(after[sigma]['loss']):.4f}, order {np.mean(after[sigma]['order_score']):.2f}  ({seconds:.0f}s)",
          flush=True)


def final_loss(path):
    losses = np.load(path)["losses"]
    return np.mean(losses[-max(1, len(losses) // 40):])


def summarize(out):
    """ratio_results/transfer_table.csv: per condition, rule and ratio, the mean over seeds of the final train loss
    under transfer, the same rule's main-run loss, their ratio (how much the rule degrades) and the ratio to exact
    under the same condition."""
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    rows = []
    for case, levels in TRANSFER.items():
        for level in levels:
            for name in rules():
                for ratio in RATIOS:
                    moved, home, reference = [], [], []
                    for seed in TRANSFER_SEEDS:
                        here = transfer_path(out, f"{case}|{level:g}|{name}|{ratio:g}|{seed}")
                        main = run_path(out, f"{name}|{ratio:g}|{seed}")
                        exact = transfer_path(out, f"{case}|{level:g}|exact|{ratio:g}|{seed}")
                        if here.exists():
                            moved.append(final_loss(here))
                            home.append(final_loss(main) if main.exists() else np.nan)
                            reference.append(final_loss(exact) if exact.exists() else np.nan)
                    if moved:
                        rows.append(dict(case=case, level=level, rule=name, ratio=ratio, n_seeds=len(moved),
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
            print(f"\n{case} {level:g}   cells: final loss under transfer / the same rule's main run")
            print(f"{'rule':28s} " + " ".join(f"{ratio:>7g}" for ratio in RATIOS))
            for name in rules():
                cells = {row["ratio"]: row for row in rows
                         if row["case"] == case and row["level"] == level and row["rule"] == name}
                line = [f"{cells[r]['over_main']:.2f}" if r in cells else "-" for r in RATIOS]
                print(f"{name:28s} " + " ".join(f"{cell:>7s}" for cell in line))
