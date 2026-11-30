# QIF capacity-bound components

The [experiment README](../../experiments/capacity_bound/README.md) covers figure generation and validation in the notebook.

| File | Contents |
| --- | --- |
| `simulation.py` | NumPy closed-form flow, complex-step event Jacobians, event simulation with eligibility traces, QR accumulation, and a values-only delayed-recurrence reference |
| `paper_forms.py` | Analytic voltage and spike-time formulas, event derivatives, capacity bounds, and RTRL for single, recurrent, and multi-neuron systems |
| `jax_reference.py` | Float64 wrappers around SpikeGD's QIF neuron for independent comparisons with JAX autodiff |
| `validation.py` | Simulator and weight-bound checks, the complete gradient validation, and Markdown report updates |

The NumPy simulator and the basic numerical checks can run without JAX. The full gradient validation uses SciPy, mpmath, and float64 JAX. Its records include the reference implementation, tolerance, and whether a mismatch is a known erratum.
