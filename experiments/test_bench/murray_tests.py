"""Compare short cyclic-task runs for the Murray rule and its teacher variants."""

import time

import numpy as np

from spikegd.test_bench.network import Background, InputChannels, NetConfig, WeightInit, build_net
from spikegd.test_bench.rules import ExactGradient, rflo
from spikegd.test_bench.tasks import CyclicTask
from spikegd.test_bench.training import Trainer, TrainerConfig


def flat(grads):
    return np.concatenate([np.asarray(grads[key]).ravel() for key in ("weights_net", "weights_in")])


def cosines(trainer, n_samples=10):
    """cos(rule gradient, exact gradient) of the recurrent and input weights, at the final params."""
    values = []
    for index in range(n_samples):
        sample = trainer.sample(index)
        y, events = trainer.oracle.forward(trainer.params, sample)
        _, dloss_dy = trainer.oracle.loss_and_dloss_dy(y, sample)
        grads, _, _ = trainer.rule.gradient(trainer.net, trainer.params, sample, y, events, dloss_dy,
                                            trainer.rule_state)
        exact = flat(trainer.oracle.value_grad(trainer.params, sample)[1])
        estimate = flat(grads)
        values.append(exact @ estimate / max(np.linalg.norm(exact) * np.linalg.norm(estimate), 1e-30))
    return float(np.median(values))


def run(rule, n_trials):
    net = build_net(NetConfig(architecture="fc_rnn", neurons_per_layer=[3], n_input_neurons=0, n_readout_neurons=2,
                              input_channels=InputChannels(n_input_channels=0), background=Background(rate=1.0),
                              recurrent_init=WeightInit(scheme="gaussian", scale=1.0, seed=1)))
    task = CyclicTask()
    trainer = Trainer(net, task, rule, TrainerConfig(n_trials=n_trials, checkpoints_across_trials=10))
    start = time.time()
    record = trainer.train()
    losses = record.metrics["loss"]
    return dict(name=rule.name, first=np.mean(losses[:2]), last=np.mean(losses[-2:]), cos=cosines(trainer),
                seconds=time.time() - start, record=record)


def compare(n_trials=300):
    """Compare the six Murray variants and return their records."""
    rules = [ExactGradient(),
             rflo("murray"),
             rflo("murray", "teacher", 3, branch_trials=2, copies=8),
             rflo("murray", "teacher", 3, copy=True, branch_trials=2, copies=8),
             rflo("murray", "fit", 3),
             rflo("murray", "fit", 3, copy=True)]
    results = []
    for rule in rules:
        result = run(rule, n_trials)
        results.append(result)
        print(f"{result['name']:28s} loss {result['first']:.4f} -> {result['last']:.4f}   "
              f"cos(exact) {result['cos']:+.3f}   {result['seconds']:.0f}s", flush=True)
        for info in result["record"].teacher:
            keys = {key: value for key, value in info.items() if key in ("phase", "teacher_loss", "n_branches")}
            if "cos_fit" in info:
                keys["cos_local"] = {i: round(v, 3) for i, v in info["cos_local"].items()}
                keys["cos_fit"] = {i: round(v, 3) for i, v in info["cos_fit"].items()}
            if "B" in info:
                keys["B"] = np.round(info["B"][:, 0], 3).tolist()
            print("    ", keys, flush=True)
    return results
