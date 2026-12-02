"""Transfer (brittleness) test of the ratio bench, run after ratio_bench.py has finished. Under each condition - the
input replaced by one jittered copy of it, or the initial recurrent weights perturbed by (level / sqrt(N)) xi - at the
paper's levels 0.25 ... 2.0, every rule trains again on its main run's network and seed. The supervised rules (teacher
B, H1) get the supervision of their finished main run frozen and replayed with no teacher (Tester.frozen); exact,
reservoir and random B train as usual under the same condition, as references.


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
import numpy as np

from experiments.QIF_test_bench.ratio_bench import (
    BACKGROUND_RATE,
    BACKGROUND_WEIGHT,
    CHECKPOINT_EVERY,
    FREE_SIGNS,
    N_CYCLES,
    N_NEURONS,
    N_TEST,
    RATIOS,
    TEST_JITTERS,
    TRAIN_JITTER,
    W_OUT0,
    build,
    rules,
    run_path,
)
from spikegd.QIF_test_bench.results import RunResults, as_results, mean_and_sd
from spikegd.QIF_test_bench.tester import TRANSFER_CASES, TRANSFER_LEVELS, Tester
from spikegd.QIF_test_bench.training import (
    ExactGradientAt,
    RuleGradient,
    Trainer,
    TrainerConfig,
    Weights,
)

jax.config.update("jax_enable_x64", True)

TRANSFER = {
    case: TRANSFER_LEVELS for case in TRANSFER_CASES
}  # the paper's levels 0.25 ... 2.0, both cases
TRANSFER_SEEDS = (0, 1, 2)  # local_rules/config.py: N_SEEDS = 3


def supervised(name):
    """Rules whose supervision comes from a teacher (frozen and replayed in the transfer test)."""
    return "teachB" in name or name in ("H1", "H1+copy")


def jobs():
    names = list(rules())
    order = [name for name in names if supervised(name)] + [
        name for name in names if not supervised(name)
    ]
    return [
        f"{case}|{level:g}|{name}|{ratio:g}|{seed}"
        for case, levels in TRANSFER.items()
        for level in levels
        for name in order
        for ratio in RATIOS
        for seed in TRANSFER_SEEDS
    ]


def transfer_path(out, job):
    case, level, name, ratio, seed = job.split("|")
    return run_path(
        Path(out) / "transfer" / f"{case}_{level}", f"{name}|{ratio}|{seed}"
    )


def run_job(job, out, n_trials):
    results = RunResults(out)
    key = transfer_path("", job)
    if key in results:
        print(f"{job}: done already")
        return
    results.save(
        key, compute_job(job, n_trials, *transfer_inputs(results, run_path, job))
    )


def transfer_inputs(results, main_path, job):
    _, _, name, axis, seed = job.split("|")
    if not supervised(name):
        return None, None
    main_job = f"{name}|{axis}|{seed}"
    path = main_path("", main_job)
    source = main_job if results.directory is None else str(results.directory / path)
    return saved_supervision(results, path, source), source


def saved_supervision(results, path, source):
    data = results.get(
        path,
        (
            "teacher/B",
            "teacher/B_mean",
            "teacher/B_se",
            "teacher/fit_theta_A",
            "teacher/fit_theta_C",
            "rule_state/alpha",
            "rule_state/fit/theta_A",
            "rule_state/fit/theta_C",
        ),
    )
    if data is None:
        raise ValueError(f"Missing run {source}. Run the corresponding training job first.")
    return Tester.supervision(data, source)


def compute_job(job, n_trials, supervision, source):
    case, level, name, ratio, seed = job.split("|")
    level, ratio, seed = float(level), float(ratio), int(seed)
    net, params, task = build(ratio, seed)
    tester = Tester(
        train_jitter=TRAIN_JITTER, test_jitters=TEST_JITTERS, n_test=N_TEST, seed=seed
    )
    task = tester.wrap(task, net)
    params = tester.transfer(task, net, params, case, level)
    rule = rules()[name](seed)
    if supervision is not None:
        rule = tester.frozen(rule, supervision)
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
            transfer=dict(
                case=case, level=level, mode=tester.transfer_mode, source=source
            ),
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
    sigma = f"{TEST_JITTERS[0]:g}"
    print(
        f"{job}: loss {record.losses[0]:.4f} (trial 0), {np.mean(record.losses[:tail]):.4f} -> "
        f"{np.mean(record.losses[-tail:]):.4f} (first / last {tail}), test (sigma {sigma}) "
        f"{np.mean(after[sigma]['loss']):.4f}, order {np.mean(after[sigma]['order_score']):.2f}  ({seconds:.0f}s)",
        flush=True,
    )
    return data


def final_loss(data):
    if data is None:
        return np.nan
    losses = data["losses"]
    return np.mean(losses[-max(1, len(losses) // 40) :])


def summarize(out):
    """Per condition, rule and ratio, the mean over seeds of the final train loss
    under transfer, the same rule's main-run loss, their ratio (how much the rule degrades) and the ratio to exact
    under the same condition."""
    results = as_results(out)
    rows = []
    for case, levels in TRANSFER.items():
        for level in levels:
            for name in rules():
                for ratio in RATIOS:
                    moved, home, reference = [], [], []
                    for seed in TRANSFER_SEEDS:
                        here = results.get(
                            transfer_path(
                                "", f"{case}|{level:g}|{name}|{ratio:g}|{seed}"
                            ),
                            ("losses",),
                        )
                        if here is not None:
                            main = results.get(
                                run_path("", f"{name}|{ratio:g}|{seed}"), ("losses",)
                            )
                            exact = results.get(
                                transfer_path(
                                    "", f"{case}|{level:g}|exact|{ratio:g}|{seed}"
                                ),
                                ("losses",),
                            )
                            moved.append(final_loss(here))
                            home.append(final_loss(main))
                            reference.append(final_loss(exact))
                    if moved:
                        rows.append(
                            dict(
                                case=case,
                                level=level,
                                rule=name,
                                ratio=ratio,
                                n_seeds=len(moved),
                                transfer=np.mean(moved),
                                transfer_sd=np.std(moved),
                                main=mean_and_sd(home)[0],
                                over_main=mean_and_sd(np.array(moved) / np.array(home))[
                                    0
                                ],
                                over_exact=mean_and_sd(
                                    np.array(moved) / np.array(reference)
                                )[0],
                            )
                        )
    if not rows:
        print("no finished transfer runs")
        return rows
    results.write_table("transfer_table.csv", rows)
    print(f"{len(rows)} cells")
    for case, levels in TRANSFER.items():
        for level in levels:
            cells_at_level = [
                row for row in rows if row["case"] == case and row["level"] == level
            ]
            if not cells_at_level:
                continue
            print(
                f"\n{case} {level:g}   cells: final loss under transfer / the same rule's main run"
            )
            print(f"{'rule':28s} " + " ".join(f"{ratio:>7g}" for ratio in RATIOS))
            for name in rules():
                cells = {
                    row["ratio"]: row for row in cells_at_level if row["rule"] == name
                }
                line = [
                    f"{cells[r]['over_main']:.2f}" if r in cells else "-"
                    for r in RATIOS
                ]
                print(f"{name:28s} " + " ".join(f"{cell:>7s}" for cell in line))
    return rows
