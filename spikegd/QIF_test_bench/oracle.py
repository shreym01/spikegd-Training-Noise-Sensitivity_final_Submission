"""Exact quantities of one trial, jitted: the forward pass, the loss and its exact gradient (autodiff through
spikegd's event simulation), the same with noise on b at every arrival of a network spike (the perturbation
teacher), and the exact credit of every network spike, C_k = dL/dt_k over all paths (its hidden samples).

    oracle = Oracle(net, task, K, loss_fn)
    y, events = oracle.forward(params, sample)
    loss, grads = oracle.value_grad(params, sample)
    loss, grads = oracle.noisy_value_grad(params, sample, xi_b)       # xi_b (K, N): noise on b at arrivals
    C, ok = oracle.spike_credit(params, sample)                       # (K,), which events have a credit

Inputs are merged with the background once per sample, outside jit (merge_inputs runs in numpy); every function is
compiled once per trial length T and input shape.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax


class Oracle:
    def __init__(self, net, task, K, loss_fn):
        self.net, self.task, self.K = net, task, K
        self.loss_fn = loss_fn
        self._merged, self._compiled = {}, {}

    ### Inputs

    def merged(self, sample):
        """Task and background spikes of a sample, merged and sorted (cached by the sample's spikes); a sample that
        carries its own merged input (sample.merged) is simulated with it."""
        if sample.merged is not None:
            return sample.merged
        times, channels = (np.asarray(part) for part in sample.spikes_in)
        key = (float(sample.T), times.tobytes(), channels.tobytes())
        if key not in self._merged:
            if len(self._merged) > 10000:
                self._merged.clear()
            self._merged[key] = self.net.merge_inputs(sample.spikes_in, sample.T)
        return self._merged[key]

    def _function(self, kind, T):
        key = (kind, float(T))
        if key not in self._compiled:
            self._compiled[key] = jax.jit(getattr(self, f"_{kind}")(float(T)))
        return self._compiled[key]

    ### Public

    def forward(self, params, sample):
        y, events = self._function("forward", sample.T)(
            params, self.merged(sample), sample.read_at
        )
        if np.isnan(np.asarray(events[0])).any():
            raise ValueError(
                f"forward: the simulation did not reach T = {sample.T} within K = {self.K} events; raise K"
            )
        return y, events

    def value_grad(self, params, sample):
        return self._function("value_grad", sample.T)(
            params, self.merged(sample), sample.read_at, sample.y_star
        )

    def loss_and_dloss_dy(self, y, sample):
        return jax.value_and_grad(self._loss)(y, sample.y_star)

    def noisy_value_grad(self, params, sample, xi_b):
        return self._function("noisy_value_grad", sample.T)(
            params, self.merged(sample), sample.read_at, sample.y_star, xi_b
        )

    def spike_credit(self, params, sample):
        return self._function("spike_credit", sample.T)(
            params, self.merged(sample), sample.read_at, sample.y_star
        )

    ### Builders (one per kind; T fixed)

    def _loss(self, y, y_star):
        return self.loss_fn(y, y_star, **self.task.loss_kwargs)

    def _forward(self, T):
        def forward(params, spikes, read_at):
            return self.net.forward(
                params, spikes, T, self.K, read_at, add_background=False
            )

        return forward

    def _value_grad(self, T):
        def loss(params, spikes, read_at, y_star):
            return self._loss(
                self.net.forward(
                    params, spikes, T, self.K, read_at, add_background=False
                )[0],
                y_star,
            )

        return jax.value_and_grad(loss)

    def _noisy_value_grad(self, T):
        def loss(params, spikes, read_at, y_star, xi_b):
            events = simulate_kicked(self.net, params, spikes, T, self.K, xi_b=xi_b)
            return self._loss(self.net.output(params, events, read_at), y_star)

        return jax.value_and_grad(loss)

    def _spike_credit(self, T):
        net, K = self.net, self.K

        def credit(params, spikes, read_at, y_star):
            # dL/dx after every event (a kick on the state of every neuron but the one that just spiked); the state
            # of the spiking neuron j after event k-1 reaches the loss only through t_k, so
            # dL/dV_j(after k-1) = C_k dt_sp/dV(x_j after k-1)  ->  C_k = dL/dV_j(after k-1) / (dt_sp/dV)
            def loss_kicked(xi):
                events = simulate_kicked(net, params, spikes, T, K, xi_state=xi)
                return self._loss(net.output(params, events, read_at), y_star)

            G = jax.grad(loss_kicked)(jnp.zeros((K, 2, net.n_neurons)))
            times, is_input, neuron, states = simulate_kicked(net, params, spikes, T, K)
            previous = jnp.concatenate([params["x0"][None], states[:-1]])
            j = jnp.maximum(neuron, 0)
            x_j = previous[jnp.arange(K), :, j]  # (K, 2)
            slope = jax.vmap(
                lambda x: jax.grad(lambda v: net.neuron.dt_spike(jnp.stack([v, x[1]])))(
                    x[0]
                )
            )(x_j)
            G_previous = jnp.concatenate([jnp.zeros((1, 2, net.n_neurons)), G[:-1]])
            dL_dV = G_previous[jnp.arange(K), 0, j]
            own_before = jnp.concatenate(
                [jnp.zeros(1, bool), (~is_input[:-1]) & (neuron[:-1] == neuron[1:])]
            )
            spike = (neuron >= 0) & ~is_input
            ok = (
                spike
                & (jnp.arange(K) > 0)
                & ~own_before
                & jnp.isfinite(slope)
                & (jnp.abs(slope) > 1e-12)
            )
            return jnp.where(ok, dL_dV / jnp.where(ok, slope, 1.0), 0.0), ok

        return credit


def simulate_kicked(net, params, spikes, T, K, xi_b=None, xi_state=None):
    """spikegd's event loop (QIF neuron.spike) with two optional perturbations after every event k:
    xi_b (K, N)        added to b of every neuron a network spike reaches (the perturbation teacher's noise)
    xi_state (K, 2, N) added to (V, b) of every neuron except the one that just spiked (for the spike credit)
    Next spike times are recomputed after the change. With neither, it is the plain simulation (spikes merged)."""
    n_neurons = net.n_neurons
    weights_net = params["weights_net"] * net.connection_mask
    weights_in = net.full_input_weights(params)
    if weights_in.shape[1] == 0:
        weights_in = jnp.zeros((n_neurons, 1))
    order = jnp.argsort(spikes[0])
    queue = (jnp.append(spikes[0][order], jnp.inf), jnp.append(spikes[1][order], 0))
    config = dict(N=n_neurons, T=T, K=K)
    connection = jnp.asarray(net.connection_mask)
    neuron_model = net.neuron

    def step(state, k):
        state, out = neuron_model.spike(state, weights_net, weights_in, queue, config)
        t, x, dt_next, counter = state
        _, spike_in, j, _ = out
        source = jnp.maximum(j, 0)
        own = (~spike_in) & (jnp.arange(n_neurons) == j)
        keep = (j >= 0) & ~own
        if xi_b is not None:
            reached = (~spike_in) & (j >= 0) & (connection[:, source] != 0) & ~own
            x = x.at[1].add(jnp.where(reached, xi_b[k], 0.0))
        if xi_state is not None:
            x = x + jnp.where(keep[None], xi_state[k], 0.0)
        if xi_b is not None or xi_state is not None:
            dt_next = jnp.where(keep, neuron_model.dt_spike(x), dt_next)
        return (t, x, dt_next, counter), (t, spike_in, j, x)

    start = (
        jnp.array(0.0),
        params["x0"],
        neuron_model.dt_spike(params["x0"]),
        jnp.array(0),
    )
    _, events = lax.scan(step, start, jnp.arange(K))
    return events


def readout_spike_order(neuron, is_input, n_neurons):
    """For every event, how many spikes its neuron fired before it (the spike's index d, 0 for the first)."""
    spike = (neuron >= 0) & ~is_input
    one_hot = (neuron[:, None] == jnp.arange(n_neurons)[None]) & spike[:, None]
    before = jnp.cumsum(one_hot, 0) - one_hot
    return jnp.where(spike, before[jnp.arange(len(neuron)), jnp.maximum(neuron, 0)], -1)


def as_numpy(tree):
    return jax.tree_util.tree_map(np.asarray, tree)
