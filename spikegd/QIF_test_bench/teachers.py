"""The two teachers. A rule's teacher is off (rule.teacher = None) or one of these objects; either way the trainer
runs the phased algorithm (Trainer._train_with_teacher): n_corrections phases, in each the teacher runs the phase's
trials with the exact gradient and corrects the rule's state, then the student runs the same trials.

  PerturbationTeacher   the bench's teacher (qif_bench.py): at R trials of each phase its clean run branches into
                        M copies that take a perturbed trial (noise sigma on b at every arrival) and keep training
                        with the exact gradient. At the end of the phase B is drawn per neuron from the branches:
                        read-out o from their W_out,o, hidden X from their exact spike credits C_k / l(t_k), as
                        B_i ~ N(mean_i, se_i^2). It corrects c (B).
  FittingTeacher        H1 (local_rules/fitting.py): it records its exact-gradient trials and fits the non-local
                        part of the gradient by ridge least squares, per row i of the weights:
                          read-out row:  G_i ~ local_i + sum_d w_id (theta_A[i, d] s_id)            (A: trace mixing)
                                                   + sum_d sum_{m != i, c} theta_C[i, d, m, c] DL_mc s_id   (C)
                          hidden row:    G_i ~ local_i + sum_d sum_{m, c} theta_C[i, d, m, c] DL_mc s_id  (C_off)
                        s_id = the student's time row at neuron i's d-th spike, w_id its local learning signal,
                        DL_mc = dL/dt of read-out m's c-th spike (direct), d, c < n_max_spikes, G = exact gradient.
                        It sets rule_state["fit"], which SpatiallyLocalRule.gradient adds to the local update.

Hyper-parameters are fields; a teacher is a new object, e.g. PerturbationTeacher(n_corrections=5, copies=16).
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .checks import check_int
from .oracle import simulate_kicked
from .rules import Teacher


def _in_chunks(function, batched, shared, chunk):
    """Apply a vmapped function to branch slices and concatenate its outputs."""
    n_branches = jax.tree_util.tree_leaves(batched)[0].shape[0]
    if n_branches <= chunk:
        return function(*batched, *shared)

    parts = []
    for start in range(0, n_branches, chunk):
        sliced = jax.tree_util.tree_map(
            lambda leaf: leaf[start : start + chunk], batched
        )
        parts.append(function(*sliced, *shared))
    return jax.tree_util.tree_map(lambda *leaves: jnp.concatenate(leaves), *parts)


def phase_start(teacher, trainer, teacher_state):
    """On a student copy: the teacher starts the phase from the student's params and optimizer state."""
    if teacher.on_student_copy:
        return dict(
            teacher_state,
            params=trainer.params,
            optimizer_state=trainer.optimizer_state,
        )
    return teacher_state


# %%
############################
### Perturbation teacher
############################


@dataclass
class PerturbationTeacher(Teacher):
    """
    n_corrections     P, phases (B is redrawn once per phase)
    branch_trials     R, trials per phase at which the clean run branches (branch_fraction > 0: that fraction)
    copies            M, perturbed copies per branch point
    sigma             noise on b at every arrival of a network spike, in the perturbed trial
    pick              "draw": B_i ~ N(mean_i, se_i^2); "mean": B_i = mean_i
    average, trim     "mean", "median" or "trimmed" (with trim): the location of the samples and its standard error
    rescale           rescale the drawn B to |B(0)|
    hidden            hidden rows: "credit" (samples C_k / l(t_k) of the branches) or "random" (keep B)
    ell_min           spikes with |l| < ell_min max|l| are left out of the credit samples
    on_student_copy   start every phase from the student's weights ("+copy")
    channel           the output channel (column of B) the teacher sets
    chunk             maximum number of branches evaluated together
    """

    n_corrections: int = 5
    branch_trials: int = 3
    branch_fraction: float = 0.0
    copies: int = 16
    sigma: float = 0.05
    pick: str = "draw"
    average: str = "trimmed"
    trim: float = 0.1
    rescale: bool = False
    hidden: str = "credit"
    ell_min: float = 0.05
    on_student_copy: bool = False
    channel: int = 0
    chunk: int = 48

    def __post_init__(self):
        check_int("chunk", self.chunk, low=1)

    @property
    def label(self):
        return "teachB" + ("+copy" if self.on_student_copy else "")

    def init_state(self, trainer):
        state = super().init_state(trainer)
        state["b_norm"] = float(jnp.linalg.norm(trainer.rule_state["B"]))
        state["branch_steps"] = {}
        state["credit_fns"] = {}
        return state

    def branch_count(self, phase_length):
        if self.branch_fraction > 0:
            return min(
                phase_length, max(1, int(round(self.branch_fraction * phase_length)))
            )
        return min(phase_length, self.branch_trials)

    def _branch_step(self, trainer, teacher_state, sample):
        """One trial for every branch (vmapped): the exact gradient on its own (perturbed or clean) trial."""
        key = float(sample.T)
        if key not in teacher_state["branch_steps"]:
            noisy = jax.value_and_grad(
                lambda params, spikes, read_at, y_star, xi: trainer.oracle._loss(
                    trainer.net.output(
                        params,
                        _simulate(trainer, params, spikes, sample.T, xi),
                        read_at,
                    ),
                    y_star,
                )
            )

            def one(params, optimizer_state, xi, spikes, read_at, y_star):
                loss, grads = noisy(params, spikes, read_at, y_star, xi)
                params, optimizer_state = trainer.update_unjitted(
                    params, optimizer_state, grads
                )
                return params, optimizer_state, loss

            teacher_state["branch_steps"][key] = jax.jit(
                jax.vmap(one, in_axes=(0, 0, 0, None, None, None))
            )
        return teacher_state["branch_steps"][key]

    def run_phase(self, trainer, trial_indices, rule_state, teacher_state, rng):
        teacher_state = phase_start(self, trainer, teacher_state)
        params, optimizer_state = (
            teacher_state["params"],
            teacher_state["optimizer_state"],
        )
        n_trials = len(trial_indices)
        chosen = set(
            rng.choice(
                n_trials, size=self.branch_count(n_trials), replace=False
            ).tolist()
        )
        branches, n_branches, teacher_losses = None, 0, []
        for position, index in enumerate(trial_indices):
            sample = trainer.sample(index)
            if position in chosen:
                copies = jax.tree_util.tree_map(
                    lambda leaf: jnp.broadcast_to(leaf, (self.copies,) + leaf.shape),
                    (params, optimizer_state),
                )
                branches = (
                    copies
                    if branches is None
                    else jax.tree_util.tree_map(
                        lambda old, new: jnp.concatenate([old, new]), branches, copies
                    )
                )
                n_branches += self.copies
            if branches is not None:
                # as in qif_bench: a chosen trial is perturbed for every branch (new and old), the others are clean
                shape = (n_branches, trainer.K, trainer.net.n_neurons)
                xi = (
                    self.sigma * rng.normal(size=shape)
                    if position in chosen
                    else np.zeros(shape)
                )
                step = self._branch_step(trainer, teacher_state, sample)
                branch_params, branch_optimizer, _ = _in_chunks(
                    step,
                    (*branches, jnp.asarray(xi)),
                    (
                        trainer.oracle.merged(sample),
                        jnp.asarray(sample.read_at),
                        sample.y_star,
                    ),
                    self.chunk,
                )
                branches = (branch_params, branch_optimizer)
            params, optimizer_state, loss = trainer.exact_step(
                params, optimizer_state, sample
            )
            teacher_losses.append(loss)
        teacher_state = dict(
            teacher_state, params=params, optimizer_state=optimizer_state
        )

        samples = self.samples(
            trainer, branches, n_branches, trainer.sample(trial_indices[-1]),
            teacher_state=teacher_state,
        )
        B, (mean, spread) = self.draw_B(
            samples, rule_state["B"], teacher_state["b_norm"], rng
        )
        info = dict(
            teacher_loss=float(np.mean(teacher_losses[-max(1, n_trials // 10) :])),
            n_branches=n_branches,
            B=np.asarray(B),
            B_mean=mean,
            B_se=spread,
        )
        return dict(rule_state, B=B), teacher_state, info

    def _credit_fn(self, trainer, T, cache):
        """Cache batched spike credits and learning signals for a trial duration."""
        key = float(T)
        if key not in cache:
            oracle, net, rule = trainer.oracle, trainer.net, trainer.rule
            credit_fn, forward = oracle._spike_credit(key), oracle._forward(key)

            def one(params, merged, read_at, y_star):
                credit, ok = credit_fn(params, merged, read_at, y_star)
                y, events = forward(params, merged, read_at)
                dloss_dy = jax.grad(oracle._loss)(y, y_star)
                ell = rule.learning_signals(net, events, read_at, dloss_dy)
                return credit, ok, events[2], ell[:, self.channel], jnp.isnan(events[0]).any()

            cache[key] = jax.jit(jax.vmap(one, in_axes=(0, None, None, None)))
        return cache[key]

    def samples(self, trainer, branches, n_branches, sample, *, teacher_state=None):
        """neuron -> samples: read-outs the branches' W_out (channel), hidden neurons their credit ratios."""
        net, out = trainer.net, {}
        if branches is None:
            return out
        w_out = np.asarray(branches[0]["w_out"])  # (n_branches, n_out, k)
        for column, neuron in enumerate(net.readout_neurons):
            out[int(neuron)] = w_out[:, self.channel, column]
        if (
            self.hidden != "credit"
            or len(net.hidden_neurons) + len(net.input_neurons) == 0
        ):
            return out
        others = [
            int(n)
            for n in range(net.n_neurons)
            if n not in set(net.readout_neurons.tolist())
        ]
        ratios = {neuron: [] for neuron in others}
        cache = {} if teacher_state is None else teacher_state.setdefault("credit_fns", {})
        credit_all, ok_all, neuron_all, ell_all, incomplete = map(
            np.asarray,
            _in_chunks(
                self._credit_fn(trainer, sample.T, cache),
                (branches[0],),
                (trainer.oracle.merged(sample), jnp.asarray(sample.read_at), sample.y_star),
                self.chunk,
            ),
        )
        if incomplete.any():
            raise ValueError(
                f"forward: the simulation did not reach T = {sample.T} within K = {trainer.K} events; raise K"
            )
        for branch in range(n_branches):
            credit, ok = credit_all[branch], ok_all[branch]
            neuron, ell = neuron_all[branch], ell_all[branch]
            largest = np.max(np.abs(ell[ok])) if ok.any() else 0.0
            for hidden in others:
                keep = ok & (neuron == hidden) & (np.abs(ell) > self.ell_min * largest)
                ratios[hidden].append(credit[keep] / ell[keep])
        for hidden in others:
            out[hidden] = (
                np.concatenate(ratios[hidden]) if ratios[hidden] else np.zeros(0)
            )
        return out

    def location_spread(self, values):
        """Mean (or median, or trimmed mean) of 1-d samples and its standard error."""
        values = np.asarray(values, float)
        if self.average == "mean":
            return values.mean(), values.std() / np.sqrt(len(values))
        if self.average == "median":
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            return median, 1.2533 * (q3 - q1) / 1.349 / np.sqrt(len(values))
        low, high = np.quantile(values, [self.trim, 1 - self.trim])
        kept = values[(values >= low) & (values <= high)]
        kept = values if len(kept) == 0 else kept
        return kept.mean(), kept.std() / np.sqrt(len(kept))

    def draw_B(self, samples, B_old, b_norm, rng):
        """Per neuron with at least 2 samples: B_i ~ N(mean_i, se_i^2) ("draw") or mean_i; column `channel`."""
        B_new = np.asarray(B_old, float).copy()
        mean, spread = np.full(len(B_new), np.nan), np.full(len(B_new), np.nan)
        for neuron, values in samples.items():
            if len(values) >= 2:
                mean[neuron], spread[neuron] = self.location_spread(values)
                B_new[neuron, self.channel] = (
                    rng.normal(mean[neuron], spread[neuron])
                    if self.pick == "draw"
                    else mean[neuron]
                )
        if self.rescale:
            B_new = B_new / max(np.linalg.norm(B_new), 1e-30) * b_norm
        return jnp.asarray(B_new), (mean, spread)


def _simulate(trainer, params, spikes, T, xi_b):
    return simulate_kicked(trainer.net, params, spikes, T, trainer.K, xi_b=xi_b)


# %%
############################
### Fitting teacher (H1)
############################


@dataclass
class FittingTeacher(Teacher):
    """
    n_corrections     P, phases (the fit is redone at the end of every phase)
    record_every      record every record_every-th of the teacher's trials
    n_max_spikes      the first n_max spikes of each neuron get fitted coefficients (H1: 8)
    use_A, use_C, use_C_off     the three parts of H1 (trace mixing; cross-target and off-target credit)
    ridge_A, ridge_C, ridge_C_off   ridges, each times the mean diagonal of its block (H1: 1, 1e-3, 1)
    weight_trials     "target_norm": weight q = 1 / |G of the read-out rows|^2 per trial (H1); "none"
    accumulate        keep the recordings of earlier phases (True) or fit on the current phase only
    held_out_block    recordings come in alternating blocks of this many: even blocks fitted, odd ones held out for
                      the reported cosines (fitting.py: BLOCK = 50)
    on_student_copy   start every phase from the student's weights
    """

    n_corrections: int = 5
    record_every: int = 1
    n_max_spikes: int = 8
    use_A: bool = True
    use_C: bool = True
    use_C_off: bool = True
    ridge_A: float = 1.0
    ridge_C: float = 1e-3
    ridge_C_off: float = 1.0
    weight_trials: str = "target_norm"
    accumulate: bool = True
    held_out_block: int = 50
    on_student_copy: bool = False

    @property
    def label(self):
        return "fitH1" + ("+copy" if self.on_student_copy else "")

    def init_state(self, trainer):
        state = super().init_state(trainer)
        state["recordings"] = []
        return state

    def run_phase(self, trainer, trial_indices, rule_state, teacher_state, rng):
        teacher_state = phase_start(self, trainer, teacher_state)
        params, optimizer_state = (
            teacher_state["params"],
            teacher_state["optimizer_state"],
        )
        recordings = teacher_state["recordings"] if self.accumulate else []
        local_state = {key: value for key, value in rule_state.items() if key != "fit"}
        teacher_losses = []
        for position, index in enumerate(trial_indices):
            sample = trainer.sample(index)
            if position % self.record_every == 0:
                recording = self.record(trainer, params, sample, local_state)
                if all(np.all(np.isfinite(value)) for value in recording.values()):
                    recordings.append(recording)
            params, optimizer_state, loss = trainer.exact_step(
                params, optimizer_state, sample
            )
            teacher_losses.append(loss)
        fit, report = self.fit(trainer, recordings)
        teacher_state = dict(
            teacher_state,
            params=params,
            optimizer_state=optimizer_state,
            recordings=recordings,
        )
        info = dict(
            teacher_loss=float(
                np.mean(teacher_losses[-max(1, len(trial_indices) // 10) :])
            ),
            n_recordings=len(recordings),
            fit_theta_A=np.asarray(fit["theta_A"]),
            fit_theta_C=np.asarray(fit["theta_C"]),
            **report,
        )
        return dict(rule_state, fit=fit), teacher_state, info

    def record(self, trainer, params, sample, local_state):
        """One recording at the teacher's params: per neuron its first n_max spikes' time rows s and local signals
        w, the read-outs' direct credits DL, the student's local gradient rows and the exact gradient rows."""
        net, rule, n_max = trainer.net, trainer.rule, self.n_max_spikes
        y, events = trainer.oracle.forward(params, sample)
        _, dloss_dy = trainer.oracle.loss_and_dloss_dy(y, sample)
        grads_local, pieces = rule._core(net)(
            params, events, jnp.asarray(sample.read_at), dloss_dy, local_state
        )
        _, grads_exact = trainer.oracle.value_grad(params, sample)
        pieces = {key: np.asarray(value) for key, value in pieces.items()}
        n_sources = pieces["s"].shape[1]
        s = np.zeros((net.n_neurons, n_max, n_sources))
        w = np.zeros((net.n_neurons, n_max))
        DL = np.zeros((len(net.readout_neurons), n_max))
        readout_column = np.asarray(net.readout_column)
        for k in np.where(pieces["spike"] & (pieces["order"] < n_max))[0]:
            neuron, d = pieces["firing"][k], pieces["order"][k]
            s[neuron, d], w[neuron, d] = pieces["s"][k], pieces["weight"][k]
            if readout_column[neuron] >= 0:
                DL[readout_column[neuron], d] = pieces["direct"][k]

        def rows(grads):
            return np.concatenate(
                [np.asarray(grads["weights_net"]), np.asarray(grads["weights_in"])], 1
            )

        return dict(s=s, w=w, DL=DL, local=rows(grads_local), G=rows(grads_exact))

    def fit(self, trainer, recordings):
        """Ridge fit of theta_A (N, n_max, S, S) and theta_C (N, n_max, n_readout, n_max), row by row, as in
        local_rules/fitting.py: the recordings are cut into alternating blocks of held_out_block; the even blocks
        are fitted, the odd ones held out for the reported cosines."""
        net, n_max = trainer.net, self.n_max_spikes
        s = np.stack([r["s"] for r in recordings])  # (R, N, n_max, S)
        w = np.stack([r["w"] for r in recordings])  # (R, N, n_max)
        DL = np.stack([r["DL"] for r in recordings])  # (R, n_readout, n_max)
        local = np.stack([r["local"] for r in recordings])  # (R, N, S)
        G = np.stack([r["G"] for r in recordings])  # (R, N, S)
        n_recordings, n_neurons, _, n_sources = s.shape
        n_readout = DL.shape[1]
        readout_column = np.asarray(net.readout_column)
        blocks = (np.arange(n_recordings) // self.held_out_block) % 2
        train = blocks == 0
        test = blocks == 1 if np.any(blocks == 1) else train
        theta_A = np.zeros((n_neurons, n_max, n_sources, n_sources))
        theta_C = np.zeros((n_neurons, n_max, n_readout, n_max))
        if self.weight_trials == "target_norm":
            norms = np.linalg.norm(
                G[:, net.readout_neurons].reshape(n_recordings, -1), axis=1
            )
            q = 1.0 / np.maximum(norms, 1e-30) ** 2
        else:
            q = np.ones(n_recordings)
        cos_local, cos_fit = {}, {}
        for i in range(n_neurons):
            is_readout = readout_column[i] >= 0
            target = G[:, i] - local[:, i]  # (R, S)
            parts = []  # (kind, features, ridge)
            if is_readout and self.use_A:
                features = np.einsum(
                    "rd,rdq,jp->rjdpq", w[:, i], s[:, i], np.eye(n_sources)
                )
                parts.append(
                    ("A", features.reshape(n_recordings, n_sources, -1), self.ridge_A)
                )
            credited = [
                m
                for m in range(n_readout)
                if not (is_readout and m == readout_column[i])
            ]
            if credited and (self.use_C if is_readout else self.use_C_off):
                features = np.einsum(
                    "rmc,rdj->rjdmc", DL[:, credited], s[:, i]
                )  # (R, S, n_max, |m|, n_max)
                parts.append(
                    (
                        "C",
                        features.reshape(n_recordings, n_sources, -1),
                        self.ridge_C if is_readout else self.ridge_C_off,
                    )
                )
            prediction = local[:, i].copy()
            if parts:
                X = np.concatenate([features for _, features, _ in parts], 2)
                theta = ridge(
                    X[train],
                    target[train],
                    q[train],
                    [(f.shape[2], r) for _, f, r in parts],
                )
                prediction = prediction + X @ theta
                offset = 0
                for kind, features, _ in parts:
                    part = theta[offset : offset + features.shape[2]]
                    offset += features.shape[2]
                    if kind == "A":
                        theta_A[i] = part.reshape(n_max, n_sources, n_sources)
                    else:
                        theta_C[i][:, credited] = part.reshape(
                            n_max, len(credited), n_max
                        )
            cos_local[i] = median_cos(G[test, i], local[test, i])
            cos_fit[i] = median_cos(G[test, i], prediction[test])
        fit = dict(theta_A=jnp.asarray(theta_A), theta_C=jnp.asarray(theta_C))
        return fit, dict(cos_local=cos_local, cos_fit=cos_fit)


def ridge(X, Y, q, blocks):
    """argmin sum_r q_r |Y_r - X_r theta|^2 + sum over blocks of ridge * mean diag * |theta_block|^2.
    X (R, S, P), Y (R, S), blocks = [(size, ridge), ...] in the order of P. Columns that are zero in every
    recording (spikes that never happen) get theta = 0."""
    n_rows = X.shape[1]
    flat_X, flat_Y, flat_q = (
        X.reshape(-1, X.shape[2]),
        Y.reshape(-1),
        np.repeat(q, n_rows),
    )
    normal = flat_X.T @ (flat_q[:, None] * flat_X)
    diagonal = np.diag(normal)
    penalty, offset = [], 0
    for size, strength in blocks:
        used = diagonal[offset : offset + size]
        used = used[used > 0]
        penalty.append(np.full(size, strength * (used.mean() if len(used) else 0.0)))
        offset += size
    active = diagonal > 0
    theta = np.zeros(X.shape[2])
    if active.any():
        system = normal[np.ix_(active, active)] + np.diag(
            np.concatenate(penalty)[active]
        )
        theta[active] = np.linalg.lstsq(
            system, (flat_X.T @ (flat_q * flat_Y))[active], rcond=None
        )[0]
    return theta


def median_cos(exact, estimate):
    """Median over recordings of cos(exact row, estimated row) (rows with a zero norm left out)."""
    norm_exact, norm_estimate = (
        np.linalg.norm(exact, axis=1),
        np.linalg.norm(estimate, axis=1),
    )
    ok = (norm_exact > 0) & (norm_estimate > 0)
    if not ok.any():
        return float("nan")
    return float(
        np.median(
            np.sum(exact * estimate, 1)[ok] / (norm_exact[ok] * norm_estimate[ok])
        )
    )
