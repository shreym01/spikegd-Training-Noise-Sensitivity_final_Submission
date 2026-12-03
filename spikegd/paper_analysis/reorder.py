"""How much each transfer perturbation reorders the network's spikes at the starting weights: the normalised edit
distance between the sequence of firing neurons (all neurons, in time order, in [0, T]) under the base input and
start, and under the perturbed input or start. Fixed-k networks, seeds 0-2 (the transfer seeds)."""
import sys
from pathlib import Path

import numpy as np
from spikegd.QIF_test_bench.rules import ExactGradient
from spikegd.QIF_test_bench.tasks import Sample
from spikegd.QIF_test_bench.tester import TRANSFER_LEVELS, edit_distance, jitter_spikes
from spikegd.QIF_test_bench.training import Trainer, TrainerConfig

def sequence(trainer, params, merged, base):
    sample = Sample(spikes_in=base.spikes_in, y_star=base.y_star, read_at=base.read_at, T=base.T, merged=merged)
    _, events = trainer.oracle.forward(params, sample)
    times, is_input, neuron, _ = (np.asarray(part) for part in events)
    keep = (neuron >= 0) & ~is_input & (times <= base.T)
    return neuron[keep].tolist()


def compute(output_path, fixed_k_bench):
    """Save the effect of transfer perturbations on spike order."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for n_neurons in fixed_k_bench.N_VALUES:
        for seed in fixed_k_bench.TRANSFER_SEEDS:
            net, params, task = fixed_k_bench.build(n_neurons, seed)
            tester = fixed_k_bench.make_tester(seed)
            wrapped = tester.wrap(task, net)
            trainer = Trainer(net, wrapped, ExactGradient(), TrainerConfig(n_trials=1, seed=seed), params=params)
            base, base_input = wrapped.base, wrapped.base_input
            reference = sequence(trainer, trainer.params, base_input, base)
            def distance(other):
                return edit_distance(reference, other) / max(len(reference), len(other), 1)
            # the training jitter (sigma = 0.05), as a scale: three draws
            train = np.mean([distance(sequence(trainer, trainer.params,
                                               jitter_spikes(base_input, tester.train_jitter, np.random.default_rng([seed, 0, i])),
                                               base)) for i in range(3)])
            rows.append(("train_jitter", 0.05, n_neurons, seed, train, len(reference)))
            for case in ("input", "init"):
                for level in TRANSFER_LEVELS:
                    key = [seed, 1000 + ("input", "init").index(case), int(round(1000 * level))]   # Tester.transfer's draw
                    if case == "input":
                        merged, p = jitter_spikes(base_input, level, np.random.default_rng(key)), trainer.params
                    else:
                        noise = np.random.default_rng(key).normal(size=np.shape(params["weights_net"]))
                        p = dict(trainer.params, weights_net=trainer.params["weights_net"]
                                 + level / np.sqrt(net.n_neurons) * noise * np.asarray(net.connection_mask))
                        merged = base_input
                    rows.append((case, level, n_neurons, seed, distance(sequence(trainer, p, merged, base)), len(reference)))
            print(n_neurons, seed, file=sys.stderr, flush=True)
    with open(output_path, "w") as handle:
        handle.write("case,level,N,seed,reordered,n_spikes\n")
        for row in rows:
            handle.write(",".join(str(value) for value in row) + "\n")
    return output_path
