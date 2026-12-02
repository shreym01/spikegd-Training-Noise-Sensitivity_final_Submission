"""Compare fixed-k training with zero jitter against the default training runs."""

import numpy as np

from experiments.QIF_test_bench import fixed_k_bench, ratio_bench, ratio_transfer
from spikegd.QIF_test_bench.results import mean_and_sd

N_VALUES = (20, 10, 5)
SEEDS = (0, 1, 2)
RULES = ("H1", "reservoir")
SUMMARY_RULES = ("H1", "H1+copy", "eprop_symmetric", "exact", "reservoir")
GRADIENT_FIELDS = ("rule_gradient/weights_net", "exact_gradient/weights_net")
run_path = fixed_k_bench.run_path


def jobs():
    return [f"{name}|{n}|{seed}" for name in RULES for n in N_VALUES for seed in SEEDS]


def compute_job(job, n_trials):
    name, n, seed = job.split("|")
    n, seed = int(n), int(seed)
    net, params, task = fixed_k_bench.build(n, seed)
    tester = fixed_k_bench.make_tester(seed, train_jitter=0)
    task = tester.wrap(task, net)
    return fixed_k_bench.train_and_evaluate(
        job, net, params, task, tester, ratio_bench.rules()[name](seed), n, seed, n_trials
    )


def summarize(results, fixed_k_results):
    rows = []
    for n in N_VALUES:
        measures = {}
        for setting, runs in (("jitter 0", results), ("jitter 0.05", fixed_k_results)):
            for name in SUMMARY_RULES:
                values = []
                for seed in SEEDS:
                    data = runs.get(
                        run_path("", f"{name}|{n}|{seed}"), ("losses", *GRADIENT_FIELDS)
                    )
                    if data is None:
                        continue
                    loss = ratio_transfer.final_loss(data)
                    readout, hidden = ratio_bench.row_cosines(
                        *(data[field] for field in GRADIENT_FIELDS), fixed_k_bench.N_READOUT
                    )
                    values.append((loss if np.isfinite(loss) else np.inf, readout, hidden))
                loss, readout, hidden = (
                    [mean_and_sd(column)[0] for column in zip(*values)]
                    if values else (np.nan, np.nan, np.nan)
                )
                measures[setting, name] = loss, len(values), readout, hidden

        for name in SUMMARY_RULES:
            if name in ("H1", "H1+copy") and not measures["jitter 0", name][1]:
                continue
            row = dict(N=n, rule=name)
            for setting in ("jitter 0", "jitter 0.05"):
                loss, count, readout, hidden = measures[setting, name]

                def reference(rule):
                    value = measures[setting, rule][0]
                    return value if np.isfinite(value) else measures["jitter 0.05", rule][0]

                local = reference("eprop_symmetric")
                reservoir, exact = reference("reservoir"), reference("exact")
                with np.errstate(divide="ignore", invalid="ignore"):
                    row.update({
                        f"{setting}: loss": loss,
                        f"{setting}: seeds": count,
                        f"{setting}: / local": np.divide(loss, local),
                        f"{setting}: gap": np.divide(reservoir - loss, reservoir - exact),
                        f"{setting}: cos read-out": readout,
                        f"{setting}: cos hidden": hidden,
                    })
            rows.append(row)
    results.write_table("table.csv", rows)
    return rows
