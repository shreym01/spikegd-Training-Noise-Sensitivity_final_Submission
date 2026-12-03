"""Extract feedback, spike order, and gradient statistics from saved benchmark runs."""

import csv
import glob
import os
import re
from pathlib import Path

import numpy as np


UPDATE_SIZE_RULES = (
    "exact",
    "RFLO_teachB_at_exact_form",
    "RFLO_teachB_plus_copy_at_exact_form",
    "RFLO_randB_at_exact_form",
    "H1",
    "H1_plus_copy",
    "eprop_symmetric",
    "reservoir",
)


def order(data, sigma):
    return float(np.mean(data[f"test/after/{sigma}/order_score"]))


def row_cos(data):
    rule, exact = data["rule_gradient/weights_net"], data["exact_gradient/weights_net"]   # (C, N, N)
    dot = np.sum(rule * exact, 2)
    norm = np.linalg.norm(rule, axis=2) * np.linalg.norm(exact, axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 0, dot / norm, np.nan)                                       # (C, N)


def extract(runs_dir, output_dir):
    """Extract transfer spike order and feedback statistics.

    order_transfer.csv pairs each fixed-k transfer score with its unperturbed
    training run. b_and_cos.npz holds phase-wise teacher feedback, final
    feedback, and checkpoint-wise cosines for the recurrent gradient rows.
    """
    RUNS = Path(runs_dir).resolve()
    OUT = Path(output_dir)
    # ---- 1. spike order in the transfer runs ----
    rows = []
    for path in sorted(glob.glob(os.path.join(RUNS, "fixed_k_results/transfer/*/runs/*.npz"))):
        case_level = path.split("/transfer/")[1].split("/")[0]
        case, level = case_level.split("_")
        name = os.path.basename(path)
        match = re.match(r"(.+)__N(\d+)__s(\d+)\.npz", name)
        safe, n_neurons, seed = match.groups()
        main = os.path.join(RUNS, "fixed_k_results/runs", name)
        if not os.path.exists(main):
            continue
        with np.load(path) as transfer, np.load(main) as training:
            rows.append((case, level, safe, n_neurons, seed,
                         order(transfer, 0), order(transfer, 0.05), order(training, 0), order(training, 0.05),
                         os.path.relpath(path, RUNS), os.path.relpath(main, RUNS)))


    # ---- 2. B and row cosines ----
    store = {}
    for bench, pattern, axis in (("fixed_k", "fixed_k_results/runs/*.npz", "N"), ("ratio", "ratio_results/runs/*.npz", "r")):
        for path in sorted(glob.glob(os.path.join(RUNS, pattern))):
            name = os.path.basename(path)
            match = re.match(r"(.+)__" + axis + r"([0-9.]+)__s(\d+)\.npz", name)
            if not match:
                continue
            safe, size, seed = match.groups()
            if not any(key in safe for key in ("teachB", "randB", "H1", "eprop")):
                continue
            with np.load(path) as data:
                key = f"{bench}|{safe}|{size}|{seed}"
                store[key + "|cos"] = row_cos(data).astype(np.float32)
                store[key + "|trials"] = data["trials"] if "trials" in data.files else np.arange(len(store[key + "|cos"]))
                if "rule_state/B" in data.files:
                    store[key + "|B_final"] = data["rule_state/B"][:, 0]
                for part in ("B", "B_mean", "B_se"):
                    if f"teacher/{part}" in data.files:
                        value = data[f"teacher/{part}"]
                        store[key + f"|teacher_{part}"] = value[..., 0] if part == "B" else value
                store[key + "|path"] = np.array(os.path.relpath(path, RUNS))
    if not rows or not store:
        raise FileNotFoundError(f"Run the fixed-k, ratio and fixed-k transfer benchmarks first. Expected archives under {RUNS}")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "order_transfer.csv", "w") as handle:
        handle.write("case,level,rule,N,seed,order_transfer_s0,order_transfer_s005,order_main_s0,order_main_s005,"
                     "transfer_run,main_run\n")
        for row in rows:
            handle.write(",".join(str(value) for value in row) + "\n")
    print(len(rows), "transfer runs")
    np.savez_compressed(os.path.join(OUT, "b_and_cos.npz"), **store)
    print(len([k for k in store if k.endswith("|cos")]), "runs with cosines")


def extract_update_sizes(runs_dir, output_dir):
    """Write gradient norms, relative update sizes, and weight displacement to update_sizes.csv.

    The gradient statistics use the median over checkpoints for the hidden and
    read-out rows. Displacement is the Frobenius norm of the change from the
    initial to the final weights.
    """
    runs_dir = Path(runs_dir).resolve()
    output_dir = Path(output_dir)
    rows = []
    for n in (20, 10, 7, 5, 4, 3):
        for rule in UPDATE_SIZE_RULES:
            for seed in range(5):
                path = runs_dir / "fixed_k_results" / "runs" / f"{rule}__N{n}__s{seed}.npz"
                if not path.exists():
                    continue
                with np.load(path) as data:
                    gradient = data["rule_gradient/weights_net"]
                    exact = data["exact_gradient/weights_net"]
                    weights = data["weights/weights_net"]
                    row = dict(rule=rule, N=n, seed=seed, run=str(path.relative_to(runs_dir)))
                    for part, selection in (
                        ("hidden", slice(0, n - 2)),
                        ("readout", slice(n - 2, n)),
                    ):
                        gradient_rows = gradient[:, selection].reshape(len(gradient), -1)
                        exact_rows = exact[:, selection].reshape(len(exact), -1)
                        gradient_norm = np.linalg.norm(gradient_rows, axis=1)
                        exact_norm = np.linalg.norm(exact_rows, axis=1)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            ratio = np.where(exact_norm > 0, gradient_norm / exact_norm, np.nan)
                            row[f"grad_ratio_{part}"] = float(np.nanmedian(ratio))
                        row[f"grad_{part}"] = float(np.median(gradient_norm))
                        displacement = weights[-1, selection] - weights[0, selection]
                        row[f"moved_{part}"] = float(np.linalg.norm(displacement))
                rows.append(row)
    if not rows:
        raise FileNotFoundError("Run the fixed-k benchmark first to produce the saved training runs.")

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "update_sizes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "runs")
