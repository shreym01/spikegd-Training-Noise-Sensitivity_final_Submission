"""The silent read-out floors of the cyclic task: the loss when only a subset S of the k read-outs fires (each at
exactly its own target times, with W_out = W*) and the others stay silent, minimised over subsets of each size; the
smallest number of read-out weights whose subset sums give every distinct value of W*; and the loss at trial 0 of
every main-run network (seeds 0-4)."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from spikegd.QIF_test_bench.rules import ExactGradient
from spikegd.QIF_test_bench.training import LOSSES, Trainer, TrainerConfig


def compute(output_path, fixed_k_bench, ratio_bench):
    """Compute silent read-out floors and save the results as JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    cases = [("fixed_k", n, fixed_k_bench.build) for n in fixed_k_bench.N_VALUES] + \
            [("ratio", r, ratio_bench.build) for r in ratio_bench.RATIOS]
    for bench, size, build in cases:
        entry = dict(trial0=[])
        for seed in range(5):
            net, params, task = build(size, seed)
            tester = fixed_k_bench.make_tester(seed)
            wrapped = tester.wrap(task, net)
            trainer = Trainer(net, wrapped, ExactGradient(), TrainerConfig(n_trials=1, seed=seed), params=params)
            sample = wrapped.sample(0)
            y, _ = trainer.oracle.forward(trainer.params, sample)
            entry["trial0"].append(float(LOSSES[wrapped.loss](y, sample.y_star, **wrapped.loss_kwargs)))
            if seed == 0:
                ws, k = np.asarray(task.w_star)[0], task.k
                traces = [np.asarray(task.kernel_readout(np.eye(k)[[o]], task.t_star))[0] for o in range(k)]
                ystar = np.asarray(task.y_star)
                loss = lambda y_: float(LOSSES["continuous"](y_[None], ystar, **task.loss_kwargs))
                entry["floor"] = [min(loss(sum((ws[o] * traces[o] for o in S), np.zeros_like(ystar[0])))
                                      for S in itertools.combinations(range(k), m)) for m in range(k + 1)]
                values = sorted(set(ws.tolist()))
                need = None
                for m in range(1, len(values) + 1):
                    for weights in itertools.combinations_with_replacement(np.arange(1, max(values) + 1), m):
                        sums = {sum(c) for r in range(1, m + 1) for c in itertools.combinations(weights, r)}
                        if set(values) <= sums:
                            need = m
                            break
                    if need:
                        break
                entry.update(k=k, w_star=ws.astype(int).tolist(), distinct=len(values), cover=need)
        out[f"{bench}|{size}"] = entry
        print(bench, size, entry["k"], np.round(entry["trial0"], 3).tolist(), file=sys.stderr, flush=True)
    output_path.write_text(json.dumps(out, indent=1))
    return output_path
