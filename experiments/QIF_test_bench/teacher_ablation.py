"""Train and transfer variations of the perturbation and fitting teachers."""

from pathlib import Path

import numpy as np

from experiments.QIF_test_bench import fixed_k_bench, ratio_bench, ratio_transfer
from spikegd.QIF_test_bench.results import mean_and_sd
from spikegd.QIF_test_bench.rules import h1, rflo
from spikegd.QIF_test_bench.teachers import PerturbationTeacher
from spikegd.QIF_test_bench.tester import TRANSFER_CASES, TRANSFER_LEVELS

PERTURBATION_RULES = {"RFLO_teachB@exact_form": False, "RFLO_teachB+copy@exact_form": True}
H1_COPY = "H1+copy"
RULES = (*PERTURBATION_RULES, H1_COPY)
DEFAULTS = {**dict.fromkeys(PERTURBATION_RULES, "P5_R3_M16"), H1_COPY: "P5_E10"}
PERTURBATION_VARIANTS = (
    "P1_R3_M16", "P100_R3_M16", "P10000_R1_M16", "P5_R1_M16",
    "P5_R10_M16", "P5_R3_M4", "P5_R3_M64",
)
SINGLES = {
    **dict.fromkeys(PERTURBATION_RULES, PERTURBATION_VARIANTS),
    H1_COPY: ("P2_E10", "P20_E10", "P5_E2", "P5_E50"),
}
GRID = tuple(
    f"P{phases}_R{branches}_M{copies}"
    for phases in (1, 5, 100, 10_000)
    for branches in ((1,) if phases == 10_000 else (1, 3, 10))
    for copies in (4, 16, 64)
)
NETWORKS = (
    ("fixed_k", "20"), ("ratio", "0.1"), ("ratio", "0.2"),
    ("ratio", "0.5"), ("fixed_k", "5"), ("fixed_k", "2"),
)
SEEDS = (0, 1, 2)
BENCHES = {"fixed_k": fixed_k_bench, "ratio": ratio_bench}
TRANSFER_PATHS = {"fixed_k": fixed_k_bench.transfer_path, "ratio": ratio_transfer.transfer_path}


def variants(name, grid=False):
    candidates = GRID if grid and name in PERTURBATION_RULES else SINGLES[name]
    default = DEFAULTS[name]
    return (default, *(candidate for candidate in candidates if candidate != default))


def settings(variant):
    return {part[0]: int(part[1:]) for part in variant.split("_")}


def cost(variant):
    knobs = settings(variant)
    if "E" in knobs:
        return 1.0 + 1.0 / knobs["E"]
    branch_trials = min(knobs["R"], ratio_bench.N_TRIALS // knobs["P"])
    return 0.4 + 0.6 * branch_trials * knobs["M"] / 48


def jobs(grid=False):
    pairs = [(name, variant) for name in RULES for variant in variants(name, grid)[1:]]
    pairs.sort(key=lambda pair: -cost(pair[1]))
    return [
        f"{name}|{bench}|{size}|{variant}|{seed}"
        for name, variant in pairs for bench, size in NETWORKS for seed in SEEDS
    ]


def transfer_jobs():
    return [
        f"{case}|{level:g}|{name}|{bench}|{size}|{variant}|{seed}"
        for bench, size in NETWORKS for case in TRANSFER_CASES for level in TRANSFER_LEVELS
        for name in RULES for variant in SINGLES[name] for seed in SEEDS
    ]


def run_path(out, job):
    name, bench, size, variant, seed = job.split("|")
    safe = name.replace("@", "_at_").replace("+", "_plus_")
    return Path(out) / "runs" / f"{safe}__{bench}{size}__{variant}__s{seed}.npz"


def transfer_path(out, job):
    case, level, main_job = job.split("|", 2)
    return run_path(Path(out) / "transfer" / f"{case}_{level}", main_job)


def transfer_inputs(results, job):
    _, _, main_job = job.split("|", 2)
    path = run_path("", main_job)
    source = main_job if results.directory is None else str(results.directory / path)
    return ratio_transfer.saved_supervision(results, path, source), source


def make_rule(name, knobs, seed, *, branch_chunk=PerturbationTeacher.chunk):
    if name == H1_COPY:
        return h1(record_every=knobs["E"], seed=seed, P=knobs["P"], copy=True)
    return rflo(
        "exact_own", "teacher", knobs["P"], copy=PERTURBATION_RULES[name], seed=seed,
        branch_trials=knobs["R"], copies=knobs["M"], chunk=branch_chunk,
    )


def compute_job(job, n_trials, branch_chunk=PerturbationTeacher.chunk):
    return train(job, job, n_trials, branch_chunk=branch_chunk)


def compute_transfer(job, n_trials, supervision, source):
    case, level, main_job = job.split("|", 2)
    return train(job, main_job, n_trials, (case, float(level), supervision, source))


def train(job, main_job, n_trials, transfer=None, *, branch_chunk=PerturbationTeacher.chunk):
    name, bench, size, variant, seed = main_job.split("|")
    seed = int(seed)
    size_value = int(size) if bench == "fixed_k" else float(size)
    net, params, task = BENCHES[bench].build(size_value, seed)
    tester = fixed_k_bench.make_tester(seed)
    task = tester.wrap(task, net)
    knobs = settings(variant)
    rule = make_rule(name, knobs, seed, branch_chunk=branch_chunk)
    extra = dict(rule_name=name, bench=bench, size=size, variant=variant, **knobs)
    if transfer is None and name in PERTURBATION_RULES:
        extra["teacher_branch_chunk"] = branch_chunk
    if transfer is not None:
        case, level, supervision, source = transfer
        params = tester.transfer(task, net, params, case, level)
        rule = tester.frozen(rule, supervision)
        extra["transfer"] = dict(case=case, level=level, mode=tester.transfer_mode, source=source)
    n_neurons = ratio_bench.N_NEURONS if bench == "ratio" else size_value
    return fixed_k_bench.train_and_evaluate(
        job, net, params, task, tester, rule, n_neurons, seed, n_trials, extra=extra
    )


def summarize(results, fixed_k_results, ratio_results, grid=False):
    main = {"fixed_k": fixed_k_results, "ratio": ratio_results}
    rows = []
    sigmas = (f"{ratio_bench.TEST_JITTERS[0]:g}", f"{ratio_bench.TEST_JITTERS[-1]:g}")
    fields = (
        "losses", "rule_gradient/weights_net", "exact_gradient/weights_net",
        *(f"test/after/{sigma}/loss" for sigma in sigmas),
    )

    def measures(data):
        cosines = ratio_bench.cosine(data[fields[1]], data[fields[2]])
        finite = cosines[np.isfinite(cosines)]
        return {
            "train": ratio_transfer.final_loss(data),
            **{f"test_{sigma}": np.mean(data[f"test/after/{sigma}/loss"]) for sigma in sigmas},
            "cos_rec": np.median(finite) if finite.size else np.nan,
        }

    for name in RULES:
        for bench, size in NETWORKS:
            defaults = {
                seed: main[bench].get(BENCHES[bench].run_path("", f"{name}|{size}|{seed}"), fields)
                for seed in SEEDS
            }
            defaults = {seed: measures(data) for seed, data in defaults.items() if data is not None}
            for variant in variants(name, grid):
                if variant == DEFAULTS[name]:
                    values = defaults
                else:
                    values = {}
                    for seed in SEEDS:
                        job = f"{name}|{bench}|{size}|{variant}|{seed}"
                        data = results.get(run_path("", job), fields)
                        if data is not None:
                            values[seed] = measures(data)
                if not values:
                    continue
                row = dict(rule=name, bench=bench, size=size, variant=variant, n_seeds=len(values))
                for key in next(iter(values.values())):
                    row[key], row[f"{key}_sd"] = mean_and_sd(
                        [entry[key] for entry in values.values()]
                    )
                    if key != "cos_rec":
                        ratios = [
                            entry[key] / defaults[seed][key]
                            for seed, entry in values.items()
                            if seed in defaults and defaults[seed][key] != 0
                        ]
                        row[f"{key}_vs_default"] = mean_and_sd(ratios)[0]
                rows.append(row)
    results.write_table("table.csv", rows)
    return rows


def summarize_transfer(results, fixed_k_results, ratio_results):
    main = {"fixed_k": fixed_k_results, "ratio": ratio_results}
    rows = []
    for case in TRANSFER_CASES:
        for level in TRANSFER_LEVELS:
            for bench, size in NETWORKS:
                main_path = TRANSFER_PATHS[bench]
                prefix = f"{case}|{level:g}|"
                exact, _ = mean_and_sd([
                    ratio_transfer.final_loss(main[bench].get(
                        main_path("", f"{prefix}exact|{size}|{seed}"), ("losses",)
                    ))
                    for seed in SEEDS
                ])
                for name in RULES:
                    for variant in variants(name):
                        losses = []
                        for seed in SEEDS:
                            if variant == DEFAULTS[name]:
                                data = main[bench].get(
                                    main_path("", f"{prefix}{name}|{size}|{seed}"), ("losses",)
                                )
                            else:
                                job = f"{prefix}{name}|{bench}|{size}|{variant}|{seed}"
                                data = results.get(transfer_path("", job), ("losses",))
                            if data is not None:
                                losses.append(ratio_transfer.final_loss(data))
                        if losses:
                            loss, sd = mean_and_sd(losses)
                            rows.append(dict(
                                rule=name, bench=bench, size=size, variant=variant, case=case,
                                level=level, n_seeds=len(losses), loss=loss, loss_sd=sd,
                                over_exact=loss / exact if exact else np.nan,
                            ))
    results.write_table("transfer_table.csv", rows)
    return rows


def transfer_comparison(rows):
    """Aggregate transfer loss relative to exact over perturbation levels."""
    fields = ("case", "rule", "variant", "bench", "size")
    groups = {}
    for row in rows:
        ratio = row["over_exact"]
        if not np.isnan(ratio):
            key = tuple(row[field] for field in fields)
            groups.setdefault(key, []).append(ratio)
    return [
        dict(zip(fields, key), median_over_exact=float(np.median(ratios)), n_levels=len(ratios))
        for key, ratios in groups.items()
    ]
