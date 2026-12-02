"""The tester: training with slightly jittered input, testing on jittered input, the order-of-firing test, the
transfer test of a rule's supervision, and saving a run.

    tester = Tester(train_jitter=0.05, test_jitters=(0.05, 0.1, 0.25, 0.5, 1.0), n_test=10, seed=seed)
    task = tester.wrap(CyclicTask(), net)          # training trial n: the base input with a fresh jitter
    trainer = Trainer(net, task, rule, config)
    before = tester.evaluate(trainer, trainer.params)
    record = trainer.train()
    after = tester.evaluate(trainer, trainer.params)
    tester.save(path, trainer, record, dict(before=before, after=after))

Input jitter (as local_rules/inputs.py): every input spike time (task and background, merged) moves by
N(0, sigma^2), clipped at 0 and re-sorted. The base input is the task input plus the background drawn with the
network's background seed. Trial n of the training split uses jitter key (seed, 0, n), test sample n at level l uses
(seed, 1 + l, n), so the teacher and the student see the same trials and the test inputs are never trained on.

Order test (cyclic task): the read-outs should fire in turn, A B ... A B ... (slot q belongs to read-out q mod k).
The produced sequence is the read-out labels of the network's read-out spikes in time order; the target sequence is
the labels of the target spikes. order_score = 1 - edit distance / max(length of the two); first_order = whether
the first spikes of the k read-outs come in the order 0, 1, ..., k-1 (and every read-out fires).

Transfer test (is a rule's supervision robust?): the supervision a rule got in a finished run - the perturbation
teacher's B of every phase (with the N(mean, se^2) it was drawn from) or H1's fit - is frozen and replayed, with no
teacher, to a new student trained under a condition the supervision never saw (local_rules/inputs.py):
    "input"   the base input is replaced by one jittered copy of it (sigma = level), kept for the whole run
    "init"    the initial recurrent weights get (level / sqrt(N)) xi on every synapse, xi ~ N(0, 1)

    supervision = Tester.load_supervision("runs/RFLO_teachB_at_murray__N5__s0.npz")
    params = tester.transfer(task, net, params, "input", 1.0)        # after tester.wrap
    rule = tester.frozen(rflo("murray", "teacher", 5, seed=0), supervision)
    trainer = Trainer(net, task, rule, config, params=params) ...

transfer_mode "replay" uses the saved B of every phase; "redraw" draws B again from the saved N(mean, se^2) (a
neuron whose mean is missing keeps the saved B).
"""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import jax.numpy as jnp
import numpy as np

from .checks import check_choice, check_int, check_number
from .rules import Teacher
from .tasks import CustomAnalysisTask, NetRequirements, Sample
from .training import LOSSES

TRANSFER_CASES = ("input", "init")
TRANSFER_LEVELS = (
    0.25,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
)  # local_rules/config.py: LEVELS, for both cases


def jitter_spikes(spikes, sigma, rng):
    """Gaussian jitter on every input time, clipped at 0 and re-sorted (local_rules/inputs.py)."""
    times, channels = (np.asarray(part) for part in spikes)
    if sigma == 0 or len(times) == 0:
        return jnp.asarray(times), jnp.asarray(channels)
    moved = np.maximum(times + sigma * rng.normal(size=times.shape), 0.0)
    order = np.argsort(moved)
    return jnp.asarray(moved[order]), jnp.asarray(channels[order])


class JitteredTask:
    """A task whose training samples are the base input with a fresh jitter per trial (sigma = train_jitter).
    It takes the task's interface (loss, loss_kwargs, splits, n_samples, sample); n_samples of the training split
    is effectively unbounded, so the trainer's trial n uses sample n."""

    def __init__(self, task, net, sigma, seed):
        if (
            isinstance(task, CustomAnalysisTask)
            and getattr(task, "requirements", None) is None
        ):
            task.bind(NetRequirements.from_net(net))
        self.task, self.net, self.sigma, self.seed = task, net, float(sigma), int(seed)
        base = task.sample(0, "train")
        self.base = base
        self.base_input = net.merge_inputs(base.spikes_in, base.T)
        self.loss, self.loss_kwargs, self.splits = (
            task.loss,
            task.loss_kwargs,
            ("train",),
        )

    def __getattr__(
        self, name
    ):  # everything else (k, t_star, describe, ...) from the base task
        return getattr(self.task, name)

    def n_samples(self, split="train"):
        return 2**31 - 1

    def jittered(self, sigma, stream, index):
        rng = np.random.default_rng([self.seed, stream, index])
        base = self.base
        return Sample(
            spikes_in=base.spikes_in,
            y_star=base.y_star,
            read_at=base.read_at,
            T=base.T,
            merged=jitter_spikes(self.base_input, sigma, rng),
        )

    def sample(self, index=0, split="train"):
        return self.jittered(self.sigma, 0, index)

    def shift_base(self, sigma, key):
        """Replace the base input by one jittered copy of it, kept for the whole run (the transfer test's input)."""
        self.base_input = jitter_spikes(
            self.base_input, sigma, np.random.default_rng(key)
        )


@dataclass
class ReplayTeacher(Teacher):
    """A frozen teacher: replays a finished run's supervision phase by phase, with no teacher network.
    supervision     dict from Tester.load_supervision with teacher B or a fit per phase
    mode            "replay" (the saved B) or "redraw" (B ~ N(B_mean, B_se^2) again)"""

    supervision: dict = None
    mode: str = "replay"
    n_corrections: int = 1
    label = "replay"

    def init_state(self, trainer):
        return dict(phase=0)

    def run_phase(self, trainer, trial_indices, rule_state, teacher_state, rng):
        phase, saved, new = teacher_state["phase"], self.supervision, dict(rule_state)
        if saved.get("alpha") is not None:
            new["alpha"] = jnp.asarray(saved["alpha"])
        if saved.get("B") is not None:
            B = np.asarray(saved["B"][phase], float).copy()
            if self.mode == "redraw" and saved.get("B_mean") is not None:
                mean, spread = (
                    np.asarray(saved["B_mean"][phase]),
                    np.asarray(saved["B_se"][phase]),
                )
                known = np.isfinite(mean) & np.isfinite(spread)
                B[known, 0] = rng.normal(mean[known], spread[known])
            new["B"] = jnp.asarray(B)
        fits = saved.get("fits")
        fit = saved.get("fit") if fits is None else fits[phase]
        if fit is not None:
            new["fit"] = {name: jnp.asarray(theta) for name, theta in fit.items()}
        info = dict(mode=self.mode)
        if fit is not None:
            info.update(fit_theta_A=fit["theta_A"], fit_theta_C=fit["theta_C"])
        if "B" in new:
            info["B"] = np.asarray(new["B"])  # saved as teacher/B, as in the main run
        return new, dict(teacher_state, phase=phase + 1), info


@dataclass
class Tester:
    """
    train_jitter    sigma of the input jitter of every training trial (0 = the same input every trial)
    test_jitters    the sigmas of the test inputs
    n_test          test samples per sigma
    seed            seed of the jitters (training and test streams are separate)
    transfer_mode   transfer test: "replay" the saved B of every phase, or "redraw" it from N(B_mean, B_se^2)
    """

    train_jitter: float = 0.05
    test_jitters: tuple = (0.05, 0.1, 0.25, 0.5, 1.0)
    n_test: int = 10
    seed: int = 0
    transfer_mode: str = "replay"

    def __post_init__(self):
        check_number("train_jitter", self.train_jitter, low=0.0)
        for sigma in self.test_jitters:
            check_number("test_jitters", sigma, low=0.0)
        check_int("n_test", self.n_test, low=1)
        check_choice("transfer_mode", self.transfer_mode, ("replay", "redraw"))

    def wrap(self, task, net):
        self.task = JitteredTask(task, net, self.train_jitter, self.seed)
        return self.task

    ### Transfer test

    @staticmethod
    def load_supervision(path):
        """The supervision a finished run's rule got: teacher B per phase (and its distribution), the rates alpha,
        H1's fit. None for what the run does not have."""
        with np.load(path, allow_pickle=False) as data:
            return Tester.supervision(data, path)

    @staticmethod
    def supervision(data, source="Run"):
        """Extract the supervision needed for replay from a completed run."""
        fit = None
        if "rule_state/fit/theta_A" in data:
            fit = dict(
                theta_A=data["rule_state/fit/theta_A"],
                theta_C=data["rule_state/fit/theta_C"],
            )
        fits = None
        if "teacher/fit_theta_A" in data:
            fits = [
                dict(theta_A=theta_A, theta_C=theta_C)
                for theta_A, theta_C in zip(
                    data["teacher/fit_theta_A"], data["teacher/fit_theta_C"], strict=True
                )
            ]
        out = dict(
            B=data.get("teacher/B"),
            B_mean=data.get("teacher/B_mean"),
            B_se=data.get("teacher/B_se"),
            alpha=data.get("rule_state/alpha"),
            fit=fit,
            fits=fits,
        )
        if out["B"] is None and fit is None and fits is None:
            raise ValueError(f"{source}: no teacher B and no fit to transfer")
        out["n_phases"] = len(out["B"]) if out["B"] is not None else len(fits or [fit])
        return out

    def frozen(self, rule, supervision):
        """The same rule with its teacher replaced by the replay of `supervision`."""
        teacher = ReplayTeacher(
            supervision=supervision,
            mode=self.transfer_mode,
            n_corrections=supervision["n_phases"],
        )
        return replace(rule, teacher=teacher)

    def transfer(self, task, net, params, case, level):
        """Apply the transfer condition: "input" shifts the wrapped task's base input (call wrap first), "init"
        perturbs the initial recurrent weights. Returns the (possibly new) initial params."""
        check_choice("case", case, ("input", "init"))
        key = [
            self.seed,
            1000 + ("input", "init").index(case),
            int(round(1000 * level)),
        ]
        if case == "input":
            task.shift_base(level, key)
            return params
        noise = np.random.default_rng(key).normal(size=np.shape(params["weights_net"]))
        scale = level / np.sqrt(net.n_neurons)
        return dict(
            params,
            weights_net=params["weights_net"]
            + scale * noise * np.asarray(net.connection_mask),
        )

    ### Tests

    def evaluate(self, trainer, params, *, raw=False):
        """Per test sigma: the loss of every test sample, order_score and first_order; and the same on the base
        input (sigma 0). Optionally record the inputs, readouts and spike events."""
        task = self.task
        loss_fn = LOSSES[task.loss]
        target = target_sequence(task)
        out = {}
        levels = [0.0] + list(self.test_jitters)
        for level, sigma in enumerate(levels):
            losses, scores, first = [], [], []
            readouts, event_times, event_is_input, event_neurons = [], [], [], []
            input_times, input_channels = [], []
            for index in range(1 if sigma == 0 else self.n_test):
                sample = task.jittered(sigma, 1 + level, index)
                y, events = trainer.oracle.forward(params, sample)
                losses.append(float(loss_fn(y, sample.y_star, **task.loss_kwargs)))
                produced = produced_sequence(trainer.net, events, sample.T)
                scores.append(order_score(produced, target))
                first.append(first_order(produced, task.k))
                if raw:
                    readouts.append(np.asarray(y))
                    times, is_input, neurons = map(np.asarray, events[:3])
                    event_times.append(times)
                    event_is_input.append(is_input)
                    event_neurons.append(neurons)
                    times_in, channels_in = map(np.asarray, sample.merged)
                    input_times.append(times_in)
                    input_channels.append(channels_in)
            result = dict(loss=losses, order_score=scores, first_order=first)
            if raw:
                result.update(
                    readout=np.stack(readouts),
                    event_times=np.stack(event_times),
                    event_is_input=np.stack(event_is_input),
                    event_neurons=np.stack(event_neurons),
                    input_times=np.concatenate(input_times),
                    input_channels=np.concatenate(input_channels),
                    input_offsets=np.cumsum(
                        [0] + [len(times) for times in input_times]
                    ),
                )
            out[f"{sigma:g}"] = result
        return out

    ### Saving

    def save(self, path, trainer, record, tests, extra=None):
        """Save the run data to an NPZ archive."""
        save_run_archive(path, **self.run_data(trainer, record, tests, extra))

    def run_data(self, trainer, record, tests, extra=None):
        """Pack losses, checkpoints, task inputs and target, run parameters, supervision and test results."""
        arrays = dict(
            losses=np.asarray(record.losses),
            trials=np.asarray(record.trials),
            skipped=np.asarray(record.skipped, int),
        )
        for label, params in (
            ("initial_params", trainer.initial_params),
            ("final_params", record.params),
        ):
            if params is not None:
                arrays.update(
                    {
                        f"{label}/{name}": np.asarray(value)
                        for name, value in params.items()
                    }
                )
        base = self.task.base
        times, channels = self.task.base_input
        arrays.update(
            {
                "task/T": np.asarray(base.T),
                "task/read_at": np.asarray(base.read_at),
                "task/target": np.asarray(base.y_star),
                "task/input_times": np.asarray(times),
                "task/input_channels": np.asarray(channels),
            }
        )
        for metric in ("weights", "rule_gradient", "exact_gradient"):
            for key in ("weights_net", "weights_in", "w_out"):
                values = [entry[key] for entry in record.metrics.get(metric, [])]
                if values:
                    arrays[f"{metric}/{key}"] = np.stack(values)
        phases = record.teacher
        for key in (
            "B",
            "B_mean",
            "B_se",
            "n_branches",
            "n_recordings",
            "teacher_loss",
            "first_trial",
            "fit_theta_A",
            "fit_theta_C",
        ):
            if phases and key in phases[0]:
                arrays[f"teacher/{key}"] = np.stack(
                    [np.asarray(phase[key]) for phase in phases]
                )
        for key in ("cos_local", "cos_fit"):
            if phases and key in phases[0]:
                arrays[f"teacher/{key}"] = np.array(
                    [[phase[key][i] for i in sorted(phase[key])] for phase in phases]
                )
        for key, value in trainer.rule_state.items():
            if key == "fit":
                for name, theta in value.items():
                    arrays[f"rule_state/fit/{name}"] = np.asarray(theta)
            else:
                arrays[f"rule_state/{key}"] = np.asarray(value)
        for when, result in tests.items():
            for sigma, values in result.items():
                for name, entries in values.items():
                    arrays[f"test/{when}/{sigma}/{name}"] = np.asarray(entries)
        settings = dict(
            rule=trainer.rule.name,
            trainer=asdict(trainer.config),
            tester=asdict(self),
            K=trainer.K,
            **(extra or {}),
        )
        arrays["settings"] = np.array(json.dumps(settings, default=str))
        return arrays


def save_run_archive(path, **arrays):
    """Publish a complete archive so an interrupted job can be restarted."""
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as staging_dir:
        staged = Path(staging_dir) / path.name
        np.savez_compressed(staged, **arrays)
        staged.replace(path)


# %%
############################
### The order test
############################


def target_sequence(task):
    """Read-out labels of the target spikes in time order."""
    times = np.concatenate([np.asarray(t) for t in task.t_star])
    labels = np.concatenate(
        [np.full(len(t), readout) for readout, t in enumerate(task.t_star)]
    )
    return labels[np.argsort(times, kind="stable")].tolist()


def produced_sequence(net, events, T):
    """Read-out labels (columns of W_out) of the network's read-out spikes in [0, T], in time order."""
    times, is_input, neuron, _ = (np.asarray(part) for part in events)
    column = np.asarray(net.readout_column)
    spike = (neuron >= 0) & ~is_input & (times <= T)
    readout = spike & (column[np.maximum(neuron, 0)] >= 0)
    return column[neuron[readout]].tolist()


def edit_distance(first, second):
    row = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        previous, row[0] = row[0], i
        for j, b in enumerate(second, 1):
            previous, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, previous + (a != b)),
            )
    return row[-1]


def order_score(produced, target):
    """1 - edit distance / max(len): 1 = the read-outs fire exactly in the target order and number."""
    longest = max(len(produced), len(target), 1)
    return 1.0 - edit_distance(produced, target) / longest


def first_order(produced, k):
    """Every read-out fires, and their first spikes come in the order 0, 1, ..., k-1."""
    firsts = []
    for label in produced:
        if label not in firsts:
            firsts.append(label)
    return firsts == list(range(k))
