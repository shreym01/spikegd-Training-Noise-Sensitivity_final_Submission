"""Sweep SGD learning rates and compare selected SGD runs with AdaBelief."""

from pathlib import Path

import numpy as np

from experiments.QIF_test_bench import fixed_k_bench, ratio_bench, ratio_transfer
from spikegd.QIF_test_bench.results import mean_and_sd

SWEEP_RATES = (0.3, 1.0, 3.0, 10.0, 30.0)
SWEEP_RULES = ("exact", "RFLO_randB@exact_form")
SWEEP_TRIALS = 2000
MAIN_RULES = (
    "RFLO_teachB@exact_form", "RFLO_teachB+copy@exact_form", "exact",
    "RFLO_randB@exact_form", "H1", "H1+copy", "eprop_symmetric",
)
MAIN_N = (20, 5)
SEEDS = (0, 1, 2)


def sweep_jobs():
    return [f"sweep|{rate:g}|{name}|20|0" for rate in SWEEP_RATES for name in SWEEP_RULES]


def main_jobs(rate):
    return [
        f"main|{rate:g}|{name}|{n}|{seed}"
        for name in MAIN_RULES for n in MAIN_N for seed in SEEDS
    ]


def run_path(out, job):
    stage, rate, name, n, seed = job.split("|")
    return fixed_k_bench.run_path(Path(out) / stage / f"sgd_{rate}", f"{name}|{n}|{seed}")


def compute_job(job, n_trials):
    _, rate, name, n, seed = job.split("|")
    n, seed = int(n), int(seed)
    net, params, task = fixed_k_bench.build(n, seed)
    tester = fixed_k_bench.make_tester(seed)
    task = tester.wrap(task, net)
    return fixed_k_bench.train_and_evaluate(
        job, net, params, task, tester, ratio_bench.rules()[name](seed), n, seed, n_trials,
        optimizer="sgd", learning_rate=float(rate),
    )


def pick_rate(results):
    """Choose the rate with the lowest finite final loss for the exact gradient."""
    losses = {}
    for rate in SWEEP_RATES:
        exact = results.get(run_path("", f"sweep|{rate:g}|exact|20|0"), ("losses",))
        if exact is None:
            continue
        random = results.get(
            run_path("", f"sweep|{rate:g}|RFLO_randB@exact_form|20|0"), ("losses",)
        )
        exact_loss, random_loss = map(ratio_transfer.final_loss, (exact, random))
        print(f"Rate {rate:g} | exact {exact_loss:.4g} | randB {random_loss:.4g}")
        if np.isfinite(exact_loss):
            losses[rate] = exact_loss
    if not losses:
        raise ValueError("Run the SGD sweep first or set optimizer_rate explicitly.")
    return min(losses, key=losses.get)


def summarize(results, fixed_k_results):
    """Compare each saved SGD rate and the matching AdaBelief main runs."""
    folders = (
        (results.directory / "main").glob("sgd_*")
        if results.directory is not None
        else {key.parent.parent for key in results.runs if key.parts[0] == "main"}
    )
    rates = sorted(float(path.name.removeprefix("sgd_")) for path in folders)
    fields = (
        "losses", "weights/weights_net", "rule_gradient/weights_net",
        "exact_gradient/weights_net",
    )
    metrics = ("train", "moved", "cos", "cos_hidden", "cos_readout")
    rows = []
    for n in MAIN_N:
        for name in MAIN_RULES:
            groups = [("adabelief 0.01", fixed_k_results, fixed_k_bench.run_path, "")]
            groups.extend((f"sgd {rate:g}", results, run_path, f"main|{rate:g}|") for rate in rates)
            for label, runs, path, prefix in groups:
                values = []
                for seed in SEEDS:
                    data = runs.get(path("", f"{prefix}{name}|{n}|{seed}"), fields)
                    if data is None:
                        continue
                    loss = ratio_transfer.final_loss(data)
                    weights, rule, exact = (data[field] for field in fields[1:])
                    hidden_weights = weights[:, :-fixed_k_bench.N_READOUT]
                    readout, hidden = ratio_bench.row_cosines(rule, exact, fixed_k_bench.N_READOUT)
                    alignments = ratio_bench.cosine(rule, exact)
                    finite = alignments[np.isfinite(alignments)]
                    values.append((
                        loss if np.isfinite(loss) else np.inf,
                        np.linalg.norm(hidden_weights[-1] - hidden_weights[0]),
                        np.median(finite) if finite.size else np.nan,
                        hidden,
                        readout,
                    ))
                if values:
                    measures = (mean_and_sd(column)[0] for column in zip(*values))
                    row = dict(N=n, rule=name, optimizer=label, n_seeds=len(values))
                    row.update(zip(metrics, measures))
                    rows.append(row)
    results.write_table("table.csv", rows)
    return rows
