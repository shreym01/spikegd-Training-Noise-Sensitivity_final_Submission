"""Curvature of the trained networks: the Hessian of the loss at each run's final weights, to test whether the local
rules end in sharper minima than the exact gradient (Liu et al. 2022, "Beyond accuracy: generalization properties of
bio-plausible temporal credit assignment rules": sharper minima, measured by the largest Hessian eigenvalue, go with
worse generalization).


Per run (curvature/<run file name>): the run's last saved weights (trial 9999, one optimizer step before the end)
and its network, task and input rebuilt from the seed. The loss is the task's continuous loss, averaged over
N_INPUTS inputs: the run's base input jittered with sigma = 0.05, the Tester's test inputs at that level (never trained
on; the same inputs for every rule at a given ratio and seed). The Hessian is taken over the trained parameters
theta = (the recurrent weights that exist, W_out), by autodiff through the event simulation.

What is saved:
  eigenvalues        of the input-averaged Hessian, all of them (theta has at most N (N - 1) + k entries)
  eigenvalues_rec    of its recurrent block only (W_out enters the loss quadratically and can dominate the top)
  lambda_max, trace, n_negative (eigenvalues < -1e-8 lambda_max): for the full and the recurrent Hessian
  lambda_max_each    lambda_max of each input's Hessian, and the loss on each input
  finite             whether every Hessian was finite (a second derivative through a spike at the edge of a branch
                     can be inf / nan; those inputs are left out of the average)

Matched-loss control: a rule that ends at a higher loss is not at the same kind of point as exact (often not at a
minimum at all), so its lambda_max is also compared with exact's at the checkpoint of the same seed's exact run whose
training loss (mean over the 100 trials around it) is closest to the rule's final training loss. Saved as
lambda_max_matched (and _rec), matched_trial, matched_loss.

The loss is piecewise smooth: a weight change that adds or removes a spike moves it off the current piece. The
Hessian here is the curvature of the piece the trained network sits on (the set of spikes fixed).
"""

import importlib
import json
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

from spikegd.QIF_test_bench.results import RunResults, as_results, mean_and_sd
from spikegd.QIF_test_bench.tester import Tester
from spikegd.QIF_test_bench.training import LOSSES

jax.config.update("jax_enable_x64", True)

N_INPUTS = 10  # the Tester's test inputs at sigma = SIGMA
SIGMA = 0.05


def bench_module(name):
    module = {"ratio": "ratio_bench", "fixed_k": "fixed_k_bench"}[name]
    return importlib.import_module(f"experiments.QIF_test_bench.{module}")


def jobs(bench, out):
    """Every finished main run of the bench."""
    results = as_results(out)
    return [job for job in bench.jobs() if bench.run_path("", job) in results]


def curvature_path(bench, out, job):
    run = bench.run_path(out, job)
    return Path(out) / "curvature" / run.name


def rebuild(bench, job, data, checkpoint=-1):
    """The run's network, its saved weights at a checkpoint (default the last), and the test inputs at SIGMA, rebuilt
    from the seed."""
    name, axis, seed = job.split("|")
    seed = int(seed)
    net, params, task = bench.build(
        float(axis) if bench.__name__.endswith(".ratio_bench") else int(axis), seed
    )
    tester = Tester(
        train_jitter=bench.TRAIN_JITTER,
        test_jitters=bench.TEST_JITTERS,
        n_test=bench.N_TEST,
        seed=seed,
    )
    task = tester.wrap(task, net)
    params = dict(
        params,
        weights_net=jnp.asarray(data["weights/weights_net"][checkpoint]),
        weights_in=jnp.asarray(data["weights/weights_in"][checkpoint]),
        w_out=jnp.asarray(data["weights/w_out"][checkpoint]),
    )
    level = [0.0, *tester.test_jitters].index(
        SIGMA
    )  # the stream Tester.evaluate uses for this sigma
    samples = [task.jittered(SIGMA, 1 + level, index) for index in range(N_INPUTS)]
    return net, params, task, samples


def flat_parameters(net, params):
    """theta = (the existing recurrent weights, W_out) and the map back to params."""
    mask = np.asarray(net.connection_mask)
    rows, columns = np.nonzero(mask)
    n_recurrent = len(rows)
    w_out_shape = params["w_out"].shape
    theta = jnp.concatenate(
        [params["weights_net"][rows, columns], params["w_out"].ravel()]
    )

    def unflatten(theta):
        weights_net = (
            jnp.zeros_like(params["weights_net"])
            .at[rows, columns]
            .set(theta[:n_recurrent])
        )
        return dict(
            params,
            weights_net=weights_net,
            w_out=theta[n_recurrent:].reshape(w_out_shape),
        )

    return theta, unflatten, n_recurrent


def spectrum(matrix):
    values = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
    top = values[-1]
    return dict(
        eigenvalues=values,
        lambda_max=float(top),
        trace=float(values.sum()),
        n_negative=int(np.sum(values < -1e-8 * max(abs(top), 1e-300))),
    )


def hessians(net, params, task, samples, K):
    """The Hessian of the loss in theta on every input, and the losses. Returns (each, losses, finite, n_recurrent,
    theta)."""
    theta, unflatten, n_recurrent = flat_parameters(net, params)
    loss_fn = LOSSES[task.loss]
    T, read_at, y_star = samples[0].T, samples[0].read_at, samples[0].y_star

    def loss(theta, merged):
        y, _ = net.forward(
            unflatten(theta), merged, T, K, read_at, add_background=False
        )
        return loss_fn(y, y_star, **task.loss_kwargs)

    hessian, value = jax.jit(jax.hessian(loss)), jax.jit(loss)
    each, losses, finite = [], [], []
    for sample in samples:
        matrix = np.asarray(hessian(theta, sample.merged))
        ok = bool(np.all(np.isfinite(matrix)))
        finite.append(ok)
        losses.append(float(value(theta, sample.merged)))
        each.append(matrix)
    return np.stack(each), np.array(losses), np.array(finite), n_recurrent, theta


def summary(each, finite, n_recurrent):
    """Spectra of the input-averaged Hessian (full and recurrent block), or None if no input gave a finite one."""
    if not finite.any():
        return None
    mean = each[finite].mean(0)
    full, recurrent = spectrum(mean), spectrum(mean[:n_recurrent, :n_recurrent])
    return dict(
        hessian=mean,
        eigenvalues=full["eigenvalues"],
        eigenvalues_rec=recurrent["eigenvalues"],
        lambda_max=full["lambda_max"],
        trace=full["trace"],
        n_negative=full["n_negative"],
        lambda_max_rec=recurrent["lambda_max"],
        trace_rec=recurrent["trace"],
        n_negative_rec=recurrent["n_negative"],
        lambda_max_each=np.array(
            [spectrum(m)["lambda_max"] if ok else np.nan for m, ok in zip(each, finite)]
        ),
    )


def final_loss(losses):
    return float(np.mean(losses[-max(1, len(losses) // 40) :]))


def matched_checkpoint(exact_data, target):
    """The checkpoint of an exact run whose training loss (mean over the 100 trials around it) is closest to target."""
    losses, trials = exact_data["losses"], exact_data["trials"]
    smoothed = np.array(
        [np.mean(losses[max(0, trial - 50) : trial + 50]) for trial in trials]
    )
    index = int(np.argmin(np.abs(smoothed - target)))
    return index, int(trials[index]), float(smoothed[index])


def run_job(job, out, bench_name="ratio"):
    bench = bench_module(bench_name)
    results = RunResults(out)
    key = curvature_path(bench, "", job)
    if key in results:
        print(f"{job}: done already")
        return
    results.save(key, compute_job(job, bench_name, *job_inputs(bench, results, job)))


def job_inputs(bench, results, job):
    """Read just the weights, losses and settings needed by a curvature job."""
    fields = (
        "settings",
        "losses",
        "trials",
        "weights/weights_net",
        "weights/weights_in",
        "weights/w_out",
    )
    data = results.get(bench.run_path("", job), fields)
    if data is None:
        raise ValueError(
            f"Missing main run {job}. Run the corresponding training job first."
        )
    name, axis, seed = job.split("|")
    exact_data = (
        None
        if name == "exact"
        else results.get(bench.run_path("", f"exact|{axis}|{seed}"), fields)
    )
    return data, exact_data


def compute_job(job, bench_name, data, exact_data):
    bench = bench_module(bench_name)
    start = time.time()
    K = int(json.loads(str(data["settings"]))["K"])
    net, params, task, samples = rebuild(bench, job, data)
    each, losses, finite, n_recurrent, theta = hessians(net, params, task, samples, K)
    arrays = dict(
        losses=losses,
        finite=finite,
        hessian_each=each,
        n_recurrent=n_recurrent,
        theta=np.asarray(theta),
        final_train_loss=final_loss(data["losses"]),
    )
    stats = summary(each, finite, n_recurrent)
    if stats:
        arrays.update(stats)
    if exact_data is not None:
        _, axis, seed = job.split("|")
        index, trial, matched_loss = matched_checkpoint(
            exact_data, arrays["final_train_loss"]
        )
        net, params, task, samples = rebuild(
            bench, f"exact|{axis}|{seed}", exact_data, checkpoint=index
        )
        each, losses_matched, finite_matched, n_recurrent, theta_matched = hessians(
            net, params, task, samples, K
        )
        matched = summary(each, finite_matched, n_recurrent)
        arrays.update(
            matched_trial=trial,
            matched_loss=matched_loss,
            hessian_each_matched=each,
            losses_matched=losses_matched,
            finite_matched=finite_matched,
            theta_matched=np.asarray(theta_matched),
        )
        if matched:
            arrays.update(
                lambda_max_matched=matched["lambda_max"],
                lambda_max_rec_matched=matched["lambda_max_rec"],
                trace_matched=matched["trace"],
                n_negative_matched=matched["n_negative"],
            )
    arrays["settings"] = np.array(
        json.dumps(dict(job=job, sigma=SIGMA, n_inputs=N_INPUTS))
    )
    line = f"{job}: "
    if stats:
        line += (
            f"lambda_max {arrays['lambda_max']:.4g} (recurrent {arrays['lambda_max_rec']:.4g}), trace "
            f"{arrays['trace']:.4g}, negative {arrays['n_negative']}/{len(theta)}, finite "
            f"{finite.sum()}/{len(finite)}, loss {arrays['final_train_loss']:.4f}"
        )
    else:
        line += "no finite Hessian on any input"
    if "lambda_max_matched" in arrays:
        line += (
            f" | exact at trial {arrays['matched_trial']} (loss {arrays['matched_loss']:.4f}): lambda_max "
            f"{arrays['lambda_max_matched']:.4g}"
        )
    print(line + f"  ({time.time() - start:.0f}s)", flush=True)
    return arrays


def summarize(bench, out):
    """curvature_table.csv: per rule and axis value, mean over seeds of lambda_max (full and recurrent), the ratio
    to exact's lambda_max at the same axis value and seed, the generalization measures from the main run's tests,
    and (printed) the rank correlation over all runs between sharpness and test loss."""
    results = as_results(out)
    axis_values = (
        bench.RATIOS if bench.__name__.endswith(".ratio_bench") else bench.N_VALUES
    )
    rows, points = [], []
    for name in bench.rules():
        for axis in axis_values:
            entries = []
            for seed in bench.SEEDS:
                job = f"{name}|{axis:g}|{seed}"
                curve = results.get(
                    curvature_path(bench, "", job),
                    (
                        "lambda_max",
                        "lambda_max_rec",
                        "trace",
                        "n_negative",
                        "lambda_max_matched",
                    ),
                )
                if curve is None or "lambda_max" not in curve:
                    continue
                main = results.get(
                    bench.run_path("", job),
                    (
                        "losses",
                        "test/after/0.05/loss",
                        "test/after/0.25/loss",
                        "test/after/1/loss",
                    ),
                )
                if main is None:
                    continue
                losses = main["losses"]
                train = float(np.mean(losses[-max(1, len(losses) // 40) :]))
                entry = dict(
                    lambda_max=float(curve["lambda_max"]),
                    lambda_max_rec=float(curve["lambda_max_rec"]),
                    trace=float(curve["trace"]),
                    n_negative=int(curve["n_negative"]),
                    train=train,
                    test_005=float(np.mean(main["test/after/0.05/loss"])),
                    test_025=float(np.mean(main["test/after/0.25/loss"])),
                    test_1=float(np.mean(main["test/after/1/loss"])),
                )
                entry["over_exact"] = np.nan
                entry["over_matched"] = (
                    entry["lambda_max"] / float(curve["lambda_max_matched"])
                    if "lambda_max_matched" in curve
                    else np.nan
                )
                reference = curvature_path(bench, "", f"exact|{axis:g}|{seed}")
                exact = results.get(reference, ("lambda_max", "lambda_max_rec"))
                if exact is not None and "lambda_max" in exact:
                    entry["over_exact"] = entry["lambda_max"] / float(
                        exact["lambda_max"]
                    )
                    entry["over_exact_rec"] = entry["lambda_max_rec"] / float(
                        exact["lambda_max_rec"]
                    )
                entries.append(entry)
                points.append((name, axis, entry))
            if entries:
                row = dict(rule=name, axis=axis, n_seeds=len(entries))
                for key in entries[0]:
                    row[key], row[key + "_sd"] = mean_and_sd(
                        [entry.get(key, np.nan) for entry in entries]
                    )
                rows.append(row)
    if not rows:
        print("no finished curvature runs")
        return rows
    results.write_table("curvature_table.csv", rows)
    print(f"{len(rows)} (rule, axis) cells")
    for key, title in (
        (
            "over_exact",
            "lambda_max / exact's final lambda_max (same axis value and seed)",
        ),
        (
            "over_matched",
            "lambda_max / exact's lambda_max at the same training loss (same seed)",
        ),
    ):
        print(f"\n{title}, mean over seeds")
        print(f"{'rule':28s} " + " ".join(f"{axis:>7g}" for axis in axis_values))
        for name in bench.rules():
            cells = {row["axis"]: row for row in rows if row["rule"] == name}
            print(
                f"{name:28s} "
                + " ".join(
                    f"{cells[a][key]:7.2f}" if a in cells else f"{'-':>7s}"
                    for a in axis_values
                )
            )
    sharp = np.array([entry["over_exact"] for _, _, entry in points])
    for key in ("train", "test_005", "test_025", "test_1"):
        relative = []
        for name, axis, entry in points:
            exact = [e for n, a, e in points if n == "exact" and a == axis]
            relative.append(
                entry[key] / np.mean([e[key] for e in exact]) if exact else np.nan
            )
        relative = np.array(relative)
        ok = np.isfinite(sharp) & np.isfinite(relative)
        if ok.sum() > 3:
            print(
                f"Spearman rank correlation over {ok.sum()} runs: lambda_max / exact vs {key} / exact = "
                f"{spearman(sharp[ok], relative[ok]):+.2f}"
            )
    return rows


def spearman(first, second):
    ranks = [np.argsort(np.argsort(values)) for values in (first, second)]
    return float(np.corrcoef(*ranks)[0, 1])
