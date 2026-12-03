"""Render the QIF paper figures and their accompanying tables."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from math import erf, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure


class PaperFigures:
    """Render paper figures from prepared inputs and optional benchmark archives."""

    _STYLE = {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False}
    _TEACH = "RFLO_teachB_at_exact_form"
    _COPY = "RFLO_teachB_plus_copy_at_exact_form"
    _RAND = "RFLO_randB_at_exact_form"
    _JITTERS = (0, 0.05, 0.1, 0.25, 0.5, 1)
    _JITTER_CURVES = (
        ("jitter_check_results", "H1", "Lazy-Fit, train jitter 0", "C1"),
        ("fixed_k_results", "H1", "Lazy-Fit, train jitter 0.05", "C0"),
        ("fixed_k_results", "reservoir", "Reservoir", "C3"),
        ("fixed_k_results", "eprop_symmetric", "Symmetric e-prop", "C2"),
        ("fixed_k_results", "exact", "Exact gradient", "k"),
    )

    def __init__(
        self,
        data_dir: str | Path,
        output_dir: str | Path,
        *,
        feedback_data: str | Path | None = None,
        runs_dir: str | Path | None = None,
        floor_data: str | Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.feedback_data = Path(feedback_data) if feedback_data is not None else self.data_dir
        self.runs_dir = Path(runs_dir) if runs_dir is not None else None
        self.floor_data = Path(floor_data) if floor_data is not None else self.data_dir / "floors.json"

    def render(self, filename: str) -> Path:
        """Render one SVG and return its path."""
        renderer = self._RENDERERS.get(filename)
        if renderer is None:
            raise ValueError(f"Unknown figure {filename!r}.")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        style = {} if filename == "fig_jitter.svg" else self._STYLE
        with plt.rc_context(style):
            renderer(self)
        return self.output_dir / filename

    def _save(self, figure: Figure, filename: str) -> None:
        try:
            figure.savefig(self.output_dir / filename)
        finally:
            plt.close(figure)

    def _record_runs(self, figure: str, runs: list[str]) -> None:
        manifest = self.output_dir / "runs_used.json"
        used = json.loads(manifest.read_text()) if manifest.exists() else {}
        used[figure] = runs
        manifest.write_text(json.dumps(used, indent=1))

    @staticmethod
    def _run_path(data, key):
        return str(data[key + "|path"])

    def _feedback_phases(self) -> None:
        with np.load(self.feedback_data / "b_and_cos.npz") as d:
            # ---- (a) every hidden neuron's teacher B per phase against its random B, fixed k N = 5, seeds 0-4 ----
            fig, axes = plt.subplots(1, 2, figsize=(9, 2.6), sharey=True)
            runs = []
            for ax, rule, title in zip(axes, (self._TEACH, self._COPY), ("TeachB exact form", "TeachB+copy exact form")):
                x = 0
                for s in range(5):
                    M = d[f"fixed_k|{rule}|5|{s}|teacher_B_mean"]
                    rB = d[f"fixed_k|{self._RAND}|5|{s}|B_final"]
                    runs += [self._run_path(d, f"fixed_k|{rule}|5|{s}"), self._run_path(d, f"fixed_k|{self._RAND}|5|{s}")]
                    for i in range(3):
                        m = M[:, i]
                        same = np.sign(m) == np.sign(rB[i])
                        ax.scatter(np.full(5, x) + np.linspace(-0.25, 0.25, 5), m, s=12,
                                   c=np.where(same, "C2", "C3"), zorder=3)
                        ax.scatter([x], [rB[i]], marker="x", s=30, color="k", zorder=4)
                        x += 1
                    ax.axvline(x - 0.5, color="lightgrey", lw=0.5)
                ax.axhline(0, color="grey", lw=0.6)
                ax.set_yscale("symlog", linthresh=1)
                ax.set_xticks(range(15), [f"{i}" for s in range(5) for i in range(3)])
                ax.set_xlabel("hidden neuron (groups: seeds 0 to 4)")
                ax.set_title(title, fontsize=8)
            axes[0].set_ylabel("$B_X$")
            axes[0].scatter([], [], s=12, color="C2", label="teacher, phase 1-5: same sign as random")
            axes[0].scatter([], [], s=12, color="C3", label="teacher, phase 1-5: opposite sign")
            axes[0].scatter([], [], marker="x", color="k", label="random $B_X$ (randB, fixed)")
            axes[0].legend(fontsize=6, frameon=False, loc="lower left")
            fig.tight_layout()
            self._save(fig, "fig_B_phases.svg")
            self._record_runs("fig_B_phases", runs)

    def _readout_feedback(self) -> None:
        with np.load(self.feedback_data / "b_and_cos.npz") as d:
            # At N=2 both units are readouts. Use the same phase and sign convention.
            fig, ax = plt.subplots(figsize=(4, 2.2))
            runs = []
            for seed in range(5):
                teacher_key, random_key = (f"fixed_k|{rule}|2|{seed}" for rule in (self._TEACH, self._RAND))
                teacher = d[teacher_key + "|teacher_B_mean"]
                random = d[random_key + "|B_final"]
                runs.extend((self._run_path(d, teacher_key), self._run_path(d, random_key)))
                for neuron in range(2):
                    position = 2 * seed + neuron
                    values = teacher[:, neuron]
                    colors = np.where(np.sign(values) == np.sign(random[neuron]), "C2", "C3")
                    ax.scatter(position + np.linspace(-0.25, 0.25, len(values)), values, c=colors, s=12)
                    ax.scatter(position, random[neuron], marker="x", color="k", s=25)
                ax.axvline(2 * seed + 1.5, color="lightgrey", lw=0.5)
            ax.axhline(0, color="grey", lw=0.6)
            ax.set(xticks=range(10), xticklabels=["0", "1"] * 5, xlabel="Readout neuron (groups: seeds 0 to 4)",
                   ylabel=r"$\nu_X$", yscale="symlog")
            fig.tight_layout()
            self._save(fig, "fig_nu_small.svg")
            self._record_runs("fig_nu_small", runs)

    def _feedback_examples(self) -> None:
        with np.load(self.feedback_data / "b_and_cos.npz") as d:
            # ---- (b) two neurons: teacher B centred (sign flips over phases) and skewed (one sign in every phase) ----
            examples = [(3, 2, "centred: the teacher's sign changes between phases"),
                        (1, 1, "skewed: the teacher's sign is the same in every phase")]
            fig, axes = plt.subplots(3, 2, figsize=(8, 6.6), gridspec_kw=dict(height_ratios=[1.3, 1, 1]))
            runs = []
            for col, (s, i, title) in enumerate(examples):
                key = f"fixed_k|{self._TEACH}|7|{s}"
                m, se = d[key + "|teacher_B_mean"][:, i], d[key + "|teacher_B_se"][:, i]
                rB = d[f"fixed_k|{self._RAND}|7|{s}|B_final"][i]
                cos_rand = np.nanmean(d[f"fixed_k|{self._RAND}|7|{s}|cos"][:, i])
                runs += [self._run_path(d, key), self._run_path(d, f"fixed_k|{self._RAND}|7|{s}")]
                ax = axes[0, col]
                reach = max(4.0, float(np.max(np.abs(m) + 3 * se)))
                x = np.linspace(-reach, reach, 1500)
                dens = np.array([np.exp(-0.5 * ((x - mu) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd) for mu, sd in zip(m, se)])
                for p, curve in enumerate(dens):
                    ax.plot(x, curve / 5, lw=0.7, color="C0", alpha=0.6)
                mix = dens.mean(0)
                ax.fill_between(x, mix, color="C0", alpha=0.25, label="teacher: the five phases' $\\mathcal{N}(\\bar B,\\,\\mathrm{se}^2)$ and their mix")
                ax.plot(x, np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi), "k--", lw=1, label="random: $\\mathcal{N}(0,1)$")
                ax.axvline(rB, color="k", lw=1.2, label=f"this neuron's random $B_X={rB:.2f}$")
                ax.axvline(0, color="grey", lw=0.5)
                neg = np.trapezoid(mix[x < 0], x[x < 0])
                ax.set_title(f"{title}\n(seed {s}, hidden neuron {i}; teacher P$(B<0)$ = {neg:.2f})", fontsize=7)
                ax.set_xlabel("$B_X$")
                ax.set_ylim(0, min(ax.get_ylim()[1], 1.5))
                ax = axes[1, col]
                same = np.sign(m) == np.sign(rB)
                ax.errorbar(np.arange(1, 6), m, yerr=2 * se, fmt="none", ecolor="grey", lw=0.8)
                ax.scatter(np.arange(1, 6), m, c=np.where(same, "C2", "C3"), s=20, zorder=3)
                ax.axhline(rB, color="k", lw=1.2)
                ax.axhline(0, color="grey", lw=0.5)
                ax.set_xticks(range(1, 6))
                ax.set_xlabel("phase")
                ax.text(0.02, 0.95, f"random sign matches the teacher in {same.sum()} of 5 phases;\n"
                                    f"randB's update on this neuron: mean cosine {cos_rand:+.2f} with the exact gradient",
                        transform=ax.transAxes, va="top", fontsize=6)
                # the same neuron's row: cosine of each rule's update with the exact gradient over training
                ax = axes[2, col]
                for rule, label, color in ((self._RAND, "randB exact (this random $B_X$)", "C7"), (self._TEACH, "TeachB exact", "C0"),
                                           (self._COPY, "TeachB+copy exact", "C1")):
                    rk = f"fixed_k|{rule}|7|{s}"
                    c = d[rk + "|cos"][:, i]
                    trials = d[rk + "|trials"]
                    ax.plot(trials, c, color=color, lw=0.4, alpha=0.35)
                    ax.plot(trials, pd.Series(c).rolling(10, min_periods=1, center=True).mean().values, color=color, lw=1.3,
                            label=f"{label}: mean {np.nanmean(c):+.2f}")
                    if rule != self._RAND:
                        runs.append(self._run_path(d, rk))
                for boundary in range(2000, 10000, 2000):
                    ax.axvline(boundary, color="lightgrey", lw=0.6)
                ax.axhline(0, color="grey", lw=0.5)
                ax.set_ylim(-1.05, 1.05)
                ax.set_xlabel("trial (grey lines: phase boundaries)")
                handles, labels = ax.get_legend_handles_labels()
                ax.legend(handles, labels, fontsize=5.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
            axes[0, 0].legend(fontsize=6, frameon=False, loc="upper left")
            axes[1, 0].set_ylabel("teacher $\\bar B_X$ $\\pm$ 2 se")
            axes[2, 0].set_ylabel("this neuron's row: cosine\nwith the exact gradient")
            fig.tight_layout()
            self._save(fig, "fig_B_examples.svg")
            self._record_runs("fig_B_examples", runs)

    def _sign_agreement(self) -> None:
        with np.load(self.feedback_data / "b_and_cos.npz") as d:
            # ---- (c) all hidden neurons: phases in which the random sign matches the teacher's, against the cosine ----
            rows = []
            nets = [("fixed_k", str(n), 2, n) for n in (20, 10, 7, 5, 4, 3)] + \
                   [("ratio", r, int(round(float(r) * 10)), 10) for r in ("0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9")]
            runs = []
            for bench, sz, k, N in nets:
                for s in range(5):
                    tk, rk = f"{bench}|{self._TEACH}|{sz}|{s}", f"{bench}|{self._RAND}|{sz}|{s}"
                    if tk + "|teacher_B_mean" not in d.files:
                        continue
                    runs += [self._run_path(d, tk), self._run_path(d, rk)]
                    M, rB, cos = d[tk + "|teacher_B_mean"], d[rk + "|B_final"], d[rk + "|cos"]
                    for i in range(N - k):
                        if np.all(np.isfinite(M[:, i])) and np.any(np.isfinite(cos[:, i])):
                            rows.append(dict(bench=bench, size=sz, seed=s, neuron=i, agree=int(np.sum(np.sign(M[:, i]) == np.sign(rB[i]))),
                                             cos=float(np.nanmean(cos[:, i]))))
            t = pd.DataFrame(rows)
            t.to_csv(self.output_dir / "sign_agreement.csv", index=False)
            g = t.groupby("agree").cos.agg(["mean", "sem", "count"])
            g.to_csv(self.output_dir / "sign_agreement_summary.csv")
            fig, ax = plt.subplots(figsize=(4, 2.6))
            rng = np.random.default_rng(0)
            ax.scatter(t.agree + rng.uniform(-0.15, 0.15, len(t)), t.cos, s=4, color="grey", alpha=0.4)
            ax.errorbar(g.index, g["mean"], yerr=g["sem"], fmt="o-", color="C0", capsize=3)
            for a, row in g.iterrows():
                ax.text(a, 0.95, f"n={int(row['count'])}", ha="center", fontsize=6)
            ax.axhline(0, color="grey", lw=0.5)
            ax.set_xlabel("phases (of 5) in which the random $B_X$ has the teacher's sign")
            ax.set_ylabel("randB exact form: cosine of the\nhidden row with the exact gradient")
            ax.set_ylim(-1, 1.05)
            fig.tight_layout()
            self._save(fig, "fig_sign.svg")
            print(g.round(3))
            self._record_runs("fig_sign", runs)

    def _hidden_alignment(self) -> None:
        with np.load(self.feedback_data / "b_and_cos.npz") as d:
            # ---- (d) alignment of the hidden rows over training ----
            rules = [(self._TEACH, "TeachB exact", "C0", "-"), (self._COPY, "TeachB+copy exact", "C1", "-"), (self._RAND, "randB exact", "C7", ":"),
                     ("H1", "H1", "C3", "--"), ("H1_plus_copy", "H1+copy", "C2", "--")]
            fig, axes = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)
            runs = []
            for ax, sz in zip(axes, ("20", "10", "5")):
                N, k = int(sz), 2
                for rule, label, color, style in rules:
                    curves = []
                    for s in range(5):
                        key = f"fixed_k|{rule}|{sz}|{s}"
                        if key + "|cos" in d.files:
                            values = d[key + "|cos"][:, :N - k]
                            valid = np.isfinite(values).sum(axis=1)
                            mean = np.full(len(values), np.nan)
                            np.divide(np.nansum(values, axis=1), valid, out=mean, where=valid > 0)
                            curves.append(mean)
                            runs.append(self._run_path(d, key))
                    c = np.array(curves)
                    smooth = lambda v: pd.Series(v).rolling(10, min_periods=1, center=True).mean().values
                    mean, sd = smooth(np.nanmean(c, 0)), smooth(np.nanstd(c, 0))
                    trials = np.arange(c.shape[1]) * 100
                    ax.plot(trials, mean, style, color=color, lw=1.2, label=label)
                    ax.fill_between(trials, mean - sd, mean + sd, color=color, alpha=0.1)
                ax.axhline(0, color="grey", lw=0.5)
                ax.set_title(f"fixed $k$, $N={sz}$ ({N - k} hidden neurons)", fontsize=8)
                ax.set_xlabel("trial")
            axes[0].set_ylabel("cosine of hidden rows with the\nexact gradient (mean $\\pm$ sd over seeds)")
            axes[-1].legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
            fig.tight_layout()
            self._save(fig, "fig_hidden_alignment.svg")
            self._record_runs("fig_hidden_alignment", runs)

    def _feedback_distribution(self) -> None:
        with np.load(self.feedback_data / "b_and_cos.npz") as d:
            SIZES, SEEDS, K = (20, 10, 7, 5, 4, 3), range(5), 2
            RULES = {"NSR-RFLO": self._TEACH, "NSR-RFLO+copy": self._COPY}
            runs = []

            def hidden(rule, key):
                out = []
                for n in SIZES:
                    for s in SEEDS:
                        values = d[f"fixed_k|{rule}|{n}|{s}|{key}"]
                        out.append(values[..., :n - K].ravel())           # the read-outs are the last K neurons
                        runs.append(str(d[f"fixed_k|{rule}|{n}|{s}|path"]))
                return np.concatenate(out)

            teacher = {name: hidden(rule, "teacher_B") for name, rule in RULES.items()}
            random = hidden(self._RAND, "B_final")
            gauss = lambda x: np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)
            within = lambda v, a: float((np.abs(v) < a).mean())
            beyond = lambda v, a: float((np.abs(v) > a).mean())
            normal_within = lambda a: erf(a / sqrt(2))

            LIM = 4.0
            fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.9))
            x = np.linspace(-LIM, LIM, 400)
            bins = np.linspace(-LIM, LIM, 81)
            for ax, (name, v), color in zip(axes, teacher.items(), ("C0", "C1")):
                counts, _ = np.histogram(np.clip(v, -LIM, LIM), bins)      # values beyond the range are counted in the end bins
                ax.bar(bins[:-1], counts / v.size / np.diff(bins), width=np.diff(bins), align="edge", color=color, alpha=0.75,
                       label="teacher")
                ax.plot(x, gauss(x), "k--", lw=1, label=r"$\mathcal{N}(0,1)$")
                ax.set_xlim(-LIM, LIM)
                ax.set_xlabel(r"$\nu_X$ of a hidden neuron")
                ax.set_title(name, fontsize=8)
                ax.text(0.02, 0.97, f"$|\\nu_X|<0.1$: {within(v, 0.1):.0%}\n(Gaussian {normal_within(0.1):.0%})\n"
                                    f"$|\\nu_X|>1$: {beyond(v, 1):.0%}\n(Gaussian {1 - normal_within(1):.0%})\n"
                                    f"$|\\nu_X|>{LIM:g}$: {beyond(v, LIM):.1%}\n(end bins)",
                        transform=ax.transAxes, va="top", fontsize=6.5)
                ax.legend(fontsize=6.5, frameon=False, loc="upper right")
            axes[0].set_ylabel("density")
            ax = axes[2]
            grid = np.logspace(-4, 2, 400)
            for (name, v), color in zip(teacher.items(), ("C0", "C1")):
                ax.plot(np.sort(np.abs(v)), np.arange(1, v.size + 1) / v.size, color=color, label=name)
            ax.plot(np.sort(np.abs(random)), np.arange(1, random.size + 1) / random.size, color="grey", lw=1,
                    label=f"RFLO, drawn ({random.size} values)")
            ax.plot(grid, [normal_within(a) for a in grid], "k--", lw=1, label=r"$\mathcal{N}(0,1)$")
            ax.set_xscale("log")
            ax.set_xlim(1e-4, 1e2)
            ax.set_xlabel(r"$|\nu_X|$")
            ax.set_ylabel(r"fraction of values below")
            ax.set_title("size of the feedback", fontsize=8)
            ax.legend(fontsize=6.5, frameon=False, loc="upper left")
            fig.tight_layout()
            self._save(fig, "fig_nu_shift.svg")

            for name, v in teacher.items():
                print(f"{name}: n = {v.size}, median {np.median(v):+.3f}, median |nu| {np.median(np.abs(v)):.3f}, "
                      f"|nu| < 0.1: {within(v, 0.1):.3f}, > 1: {beyond(v, 1):.3f}, > {LIM:g}: {beyond(v, LIM):.3f}, "
                      f"positive {(v > 0).mean():.3f}, exactly zero {(v == 0).mean():.3f}")
            print(f"random: n = {random.size}, sd {random.std():.3f}; Gaussian |nu| < 0.1: {normal_within(0.1):.3f}, > 1: {1 - normal_within(1):.3f}")
            self._record_runs("fig_nu_shift", sorted(set(runs)))

    def _update_sizes(self) -> None:
        d = pd.read_csv(self.feedback_data / "update_sizes.csv")
        rules = [("exact", "exact", "k"), ("RFLO_teachB_at_exact_form", "TeachB exact", "C0"),
                 ("RFLO_teachB_plus_copy_at_exact_form", "TeachB+copy exact", "C1"), ("RFLO_randB_at_exact_form", "randB exact", "C7"),
                 ("H1", "H1", "C3"), ("H1_plus_copy", "H1+copy", "C2")]
        Ns = [3, 4, 5, 7, 10, 20]
        fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
        for rule, label, color in rules:
            s = d[d.rule == rule]
            for ax, key in zip(axes, ("grad_ratio_hidden", "moved_hidden")):
                med = [s[s.N == n][key].median() for n in Ns]
                lo = [s[s.N == n][key].quantile(0.25) for n in Ns]
                hi = [s[s.N == n][key].quantile(0.75) for n in Ns]
                ax.plot(Ns, med, "o-", color=color, ms=3, lw=1, label=label)
                ax.fill_between(Ns, lo, hi, color=color, alpha=0.1)
        axes[0].set_yscale("log")
        axes[0].axhline(1, color="grey", lw=0.5)
        axes[0].set_ylabel("|rule's gradient| / |exact gradient|\non the hidden rows (median over training)")
        axes[1].set_ylabel("|W(end) - W(start)|\non the hidden rows")
        for ax in axes:
            ax.set_xscale("log")
            ax.set_xticks(Ns, [str(n) for n in Ns])
            ax.minorticks_off()
            ax.set_xlabel("$N$ (fixed $k=2$)")
        axes[0].set_title("size of the update the rule computes", fontsize=8)
        axes[1].set_title("how far the hidden weights actually moved (after AdaBelief)", fontsize=8)
        axes[1].legend(fontsize=6, frameon=False, loc="upper left")
        fig.tight_layout()
        self._save(fig, "fig_update_sizes.svg")

        lines = ["\\begin{tabular}{@{}l" + "ccc" * 1 + "ccc" + "@{}}", "\\toprule",
                 " & \\multicolumn{3}{c}{$|g_{\\mathrm{rule}}|/|g_{\\mathrm{exact}}|$, hidden rows} & \\multicolumn{3}{c}{$|W_{\\mathrm{end}}-W_{\\mathrm{start}}|$, hidden rows}\\\\",
                 "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}", "rule & $N=20$ & $N=10$ & $N=5$ & $N=20$ & $N=10$ & $N=5$\\\\", "\\midrule"]
        for rule, label, _ in rules:
            s = d[d.rule == rule]
            cells = [f"{s[s.N == n].grad_ratio_hidden.median():.3f}" for n in (20, 10, 5)] + \
                    [f"{s[s.N == n].moved_hidden.median():.1f}" for n in (20, 10, 5)]
            lines.append(label + " & " + " & ".join(cells) + "\\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        table = "\n".join(lines) + "\n"
        (self.output_dir / "table_update_sizes.tex").write_text(table)
        runs = sorted(d[d.rule.isin([rule for rule, _, _ in rules])].run)
        self._record_runs("fig_update_sizes", runs)
        print(table)

    def _extract_jitter(self, runs: Path):
        """Read one mean per seed and test-jitter level from the benchmark archives."""
        rows = []
        for n in (20, 10, 5):
            for folder, rule, _, _ in self._JITTER_CURVES:
                # The paper omits zero-jitter seed 1 at N=20.
                seeds = (0, 2) if n == 20 and folder == "jitter_check_results" else (0, 1, 2)
                for seed in seeds:
                    path = runs / folder / "runs" / f"{rule}__N{n}__s{seed}.npz"
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing {path}. Run fixed-k training and the training jitter check.")
                    with np.load(path, allow_pickle=False) as data:
                        for sigma in self._JITTERS:
                            loss = float(data[f"test/after/{sigma:g}/loss"].mean())
                            rows.append((str(path.relative_to(runs)), n, folder, rule, seed, sigma, loss))
        return rows

    def _jitter(self) -> None:
        if self.runs_dir is not None:
            rows = self._extract_jitter(self.runs_dir)
            with (self.output_dir / "jitter_losses.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("run", "N", "benchmark", "rule", "seed", "test_jitter", "loss"))
                writer.writerows(rows)
        else:
            with (self.data_dir / "jitter_losses.csv").open(newline="") as handle:
                reader = csv.reader(handle)
                next(reader)
                rows = list(reader)

        by_condition = defaultdict(list)
        for _, n, folder, rule, _, sigma, loss in rows:
            by_condition[int(n), folder, rule, float(sigma)].append(float(loss))

        fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.1), layout="constrained")
        for n, ax in zip((20, 10, 5), axes):
            for folder, rule, label, color in self._JITTER_CURVES:
                losses = np.array([by_condition[n, folder, rule, sigma] for sigma in self._JITTERS])
                ax.plot(self._JITTERS, losses.mean(axis=1), "o-", color=color, ms=2, lw=1, label=label)
                ax.fill_between(self._JITTERS, losses.min(axis=1), losses.max(axis=1), color=color, alpha=0.15)
            ax.set(title=f"$N={n}$", xlabel="Test jitter", yscale="log")
        axes[0].set_ylabel("Test loss")
        axes[-1].legend(frameon=False, fontsize=5)
        self._save(fig, "fig_jitter.svg")

    def _silent_floors(self) -> None:
        F = json.loads(self.floor_data.read_text())

        if self.runs_dir is None:
            summaries = pd.read_csv(self.data_dir / "final_losses.csv")
        else:
            fk = pd.read_csv(self.runs_dir / "fixed_k_results/table.csv").rename(columns={"N": "size"})
            ra = pd.read_csv(self.runs_dir / "ratio_results/table.csv").rename(columns={"ratio": "size"})
            summaries = pd.concat((fk.assign(benchmark="fixed_k"), ra.assign(benchmark="ratio")))

        def finals(bench, size, rule):
            selection = (summaries.benchmark == bench) & (summaries.rule == rule)
            selection &= np.isclose(summaries["size"], float(size))
            return float(summaries.loc[selection, "train"].item())

        panels = [("ratio", "0.1", "$k=1$ (ratio 0.1)"), ("fixed_k", "20", "$k=2$ (fixed $k$, every $N$)"),
                  ("ratio", "0.5", "$k=5$ (ratio 0.5)"), ("ratio", "1.0", "$k=10$ (ratio 1.0)")]
        fig, axes = plt.subplots(1, 4, figsize=(10, 2.5))
        for ax, (bench, size, title) in zip(axes, panels):
            e = F[f"{bench}|{size}"]
            floor = np.array(e["floor"])
            k = e["k"]
            m = np.arange(k + 1)
            ax.bar(m[:-1], floor[:-1], color="C7", width=0.6, zorder=3, label="best loss with $m$ read-outs firing,\nthe rest silent")
            if bench == "fixed_k":
                t0 = [v for n in (20, 10, 7, 5, 4, 3, 2) for v in F[f"fixed_k|{n}"]["trial0"]]
                ex = [finals("fixed_k", n, "exact") for n in (20, 10, 7, 5, 4, 3, 2)]
                rs = [finals("fixed_k", n, "reservoir") for n in (20, 10, 7, 5, 4, 3, 2)]
            else:
                t0 = e["trial0"]
                ex = [finals(bench, size, "exact")]
                rs = [finals(bench, size, "reservoir")]
            ax.axhspan(min(t0), max(t0), color="C1", alpha=0.25, label="loss at trial 0 (range)")
            ax.axhspan(min(ex), max(ex) * 1.0001, color="C0", alpha=0.5, label="exact, final (range over $N$)")
            ax.axhspan(min(rs), max(rs) * 1.0001, color="C3", alpha=0.4, label="reservoir, final")
            ax.set_yscale("log")
            ax.set_xticks(m[:-1] if k < 6 else m[:-1:2])
            ax.set_xlabel("read-outs firing, $m$ (of $k$)")
            ax.set_title(title, fontsize=8)
        axes[0].set_ylabel("loss")
        axes[-1].legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        self._save(fig, "fig_silent_floors.svg")

        # table
        lines = ["\\begin{tabular}{@{}rlccccc@{}}", "\\toprule",
                 "$k$ & $W^\\star$ & distinct & fewest weights & loss, one read-out silent & loss at trial 0 & exact, final\\\\",
                 "\\midrule"]
        for size in ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"]:
            e = F[f"ratio|{size}"]
            lines.append(f"${e['k']}$ & $({', '.join(map(str, e['w_star']))})$ & ${e['distinct']}$ & ${e['cover']}$ & "
                         f"${e['floor'][-2]:.3g}$ & ${min(e['trial0']):.3g}$--${max(e['trial0']):.3g}$ & ${finals('ratio', size, 'exact'):.3g}$\\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        table = "\n".join(lines) + "\n"
        (self.output_dir / "table_silent_floors.tex").write_text(table)
        print(table)

    def render_supplementary(self, *, reorder_path: str | Path | None = None) -> None:
        """Render the supplementary feedback figures and transfer tables."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (
            plt.rc_context({**self._STYLE, "figure.dpi": 150}),
            np.load(self.data_dir / "b_and_cos.npz") as d,
        ):
            used = {}                                     # figure -> list of run files

            LABEL = {"RFLO_teachB_at_murray": "TeachB Murray", "RFLO_teachB_at_e-form": "TeachB $e$-form",
                     "RFLO_teachB_at_exact_form": "TeachB exact", "RFLO_teachB_plus_copy_at_murray": "TeachB+copy Murray",
                     "RFLO_teachB_plus_copy_at_e-form": "TeachB+copy $e$-form",
                     "RFLO_teachB_plus_copy_at_exact_form": "TeachB+copy exact", "RFLO_randB_at_murray": "randB Murray",
                     "RFLO_randB_at_e-form": "randB $e$-form", "RFLO_randB_at_exact_form": "randB exact", "H1": "H1",
                     "H1_plus_copy": "H1+copy", "eprop_random": "random e-prop", "eprop_symmetric": "symmetric e-prop",
                     "exact": "exact", "reservoir": "reservoir"}

            # ---------------- 1. spike order under the transfer perturbations ----------------
            r = pd.read_csv(self.data_dir / "reorder.csv" if reorder_path is None else reorder_path)
            tab = r[r.case != "train_jitter"].pivot_table(index=["case", "level"], columns="N", values="reordered", aggfunc="mean")
            train = r[r.case == "train_jitter"].groupby("N").reordered.mean()
            cols = [20, 10, 7, 5, 4, 3, 2]
            lines = ["\\begin{tabular}{@{}ll" + "c" * len(cols) + "@{}}", "\\toprule",
                     "perturbation & level & " + " & ".join(f"$N={n}$" for n in cols) + "\\\\", "\\midrule",
                     "training jitter & $0.05$ & " + " & ".join(f"{train[n]:.2f}" for n in cols) + "\\\\", "\\midrule"]
            for case, name in (("input", "input jitter $\\sigma$"), ("init", "start $w_\\sigma$")):
                for level in sorted(tab.loc[case].index):
                    lines.append((name if level == 0.25 else "") + f" & ${level:g}$ & " +
                                 " & ".join(f"{tab.loc[(case, level), n]:.2f}" for n in cols) + "\\\\")
                lines.append("\\midrule")
            lines[-1] = "\\bottomrule"
            lines.append("\\end{tabular}")
            open(self.output_dir / "table_reorder.tex", "w").write("\n".join(lines) + "\n")

            o = pd.read_csv(self.data_dir / "order_transfer.csv")
            o["delta"] = o.order_transfer_s0 - o.order_main_s0
            order_rules = ["exact", "reservoir", "H1", "H1_plus_copy", "eprop_symmetric", "eprop_random",
                           "RFLO_randB_at_murray", "RFLO_randB_at_e-form", "RFLO_randB_at_exact_form",
                           "RFLO_teachB_at_murray", "RFLO_teachB_at_e-form", "RFLO_teachB_at_exact_form",
                           "RFLO_teachB_plus_copy_at_murray", "RFLO_teachB_plus_copy_at_e-form", "RFLO_teachB_plus_copy_at_exact_form"]
            lv = sorted(o.level.unique())
            lines = ["\\begin{tabular}{@{}l" + "c" * (2 * len(lv)) + "@{}}", "\\toprule",
                     " & \\multicolumn{%d}{c}{input jitter $\\sigma$} & \\multicolumn{%d}{c}{start $w_\\sigma$}\\\\" % (len(lv), len(lv)),
                     "\\cmidrule(lr){2-%d}\\cmidrule(l){%d-%d}" % (1 + len(lv), 2 + len(lv), 1 + 2 * len(lv)),
                     "rule & " + " & ".join(f"${l:g}$" for l in lv) + " & " + " & ".join(f"${l:g}$" for l in lv) + "\\\\", "\\midrule"]
            for rule in order_rules:
                cells = []
                for case in ("input", "init"):
                    for l in lv:
                        s = o[(o.rule == rule) & (o.case == case) & (o.level == l)]
                        cells.append(f"{s.order_transfer_s0.mean():.2f}" if len(s) else "---")
                lines.append(LABEL[rule] + " & " + " & ".join(cells) + "\\\\")
            lines += ["\\midrule", "unperturbed runs & \\multicolumn{%d}{c}{%.2f to %.2f across rules}\\\\" %
                      (2 * len(lv), o.groupby("rule").order_main_s0.mean().min(), o.groupby("rule").order_main_s0.mean().max()),
                      "\\bottomrule", "\\end{tabular}"]
            open(self.output_dir / "table_order_transfer.tex", "w").write("\n".join(lines) + "\n")
            used["table_order_transfer"] = sorted(set(o.transfer_run))
            print("order delta |mean| max", o.groupby(["rule", "case", "level"]).delta.mean().abs().max())

            # ---------------- 2. B of the teacher rules against random B ----------------
            def hidden(bench, size):
                N = int(size) if bench == "fixed_k" else 10
                k = 2 if bench == "fixed_k" else int(round(float(size) * 10))
                return N, k

            teach = ["RFLO_teachB_at_exact_form", "RFLO_teachB_plus_copy_at_murray", "RFLO_teachB_plus_copy_at_e-form",
                     "RFLO_teachB_plus_copy_at_exact_form"]
            size = "20"
            N, k = hidden("fixed_k", size)
            fig, axes = plt.subplots(1, 4, figsize=(10, 2.3), sharey=True)
            bins = np.linspace(-6, 6, 61)
            rand = np.concatenate([d[f"fixed_k|RFLO_randB_at_exact_form|{size}|{s}|B_final"][:N - k] for s in range(5)])
            used["fig_B_hist"] = [str(d[f"fixed_k|{rule}|{size}|{s}|path"]) for rule in teach + ["RFLO_randB_at_exact_form"]
                                  for s in range(5)]
            for ax, rule in zip(axes, teach):
                B = np.concatenate([d[f"fixed_k|{rule}|{size}|{s}|teacher_B"][:, :N - k].ravel() for s in range(5)])
                B = B[np.isfinite(B)]
                z = np.arcsinh(B / np.median(np.abs(B)))           # the teacher's B on a scale-free axis (see caption)
                ax.hist(z, bins, density=True, alpha=0.6, color="C0", label="teacher $B_X$")
                ax.hist(np.arcsinh(rand / np.median(np.abs(rand))), bins, density=True, histtype="step", color="k", label="random $B_X$")
                ax.set_title(("TeachB (all forms)" if "plus" not in rule else LABEL[rule]), fontsize=8)
                ax.text(0.02, 0.95, f"$B>0$: {100 * (B > 0).mean():.0f}%", transform=ax.transAxes, va="top", fontsize=7)
                ax.set_xlabel(r"asinh$(B/\mathrm{median}|B|)$")
            axes[0].set_ylabel("density")
            axes[0].legend(fontsize=6, frameon=False, loc="upper right")
            fig.tight_layout()
            self._save(fig, "fig_B_hist.svg")

            # per hidden neuron: sign consistency of the teacher's B over the phases, and the random B's row cosine
            rows = []
            nets = [("fixed_k", str(n)) for n in (20, 10, 7, 5, 4, 3)] + [("ratio", r_) for r_ in
                                                                            ("0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9")]
            for bench, sz in nets:
                N, k = hidden(bench, sz)
                for s in range(5):
                    pre = f"{bench}|RFLO_teachB_at_exact_form|{sz}|{s}"
                    if pre + "|teacher_B_mean" not in d.files:
                        continue
                    M, SE = d[pre + "|teacher_B_mean"], d[pre + "|teacher_B_se"]
                    for form in ("exact_form", "e-form", "murray"):
                        rk = f"{bench}|RFLO_randB_at_{form}|{sz}|{s}"
                        rB, cos = d[rk + "|B_final"], d[rk + "|cos"]
                        for i in range(N - k):
                            m = M[:, i]
                            ok = np.isfinite(m)
                            if ok.sum() < 3:
                                continue
                            p = (m[ok] > 0).mean()
                            rows.append(dict(bench=bench, size=sz, seed=s, form=form, neuron=i,
                                             consistency=round(abs(2 * p - 1), 2), majority=np.sign(np.median(m[ok])),
                                             agree=bool(np.sign(rB[i]) == np.sign(np.median(m[ok]))), cos=float(np.nanmedian(cos[:, i])),
                                             teacher_run=str(d[pre + "|path"]), rand_run=str(d[rk + "|path"])))
            t = pd.DataFrame(rows)
            t.to_csv(self.output_dir / "sign_agreement.csv", index=False)
            used["fig_sign"] = sorted(set(t.teacher_run) | set(t.rand_run))
            fig, axes = plt.subplots(1, 3, figsize=(9, 2.4), sharey=True)
            for ax, form in zip(axes, ("exact_form", "e-form", "murray")):
                s = t[t.form == form]
                levels = sorted(s.consistency.unique())
                levels = [l for l in levels if (s.consistency == l).sum() >= 10]
                for j, agree in enumerate((True, False)):
                    vals = [s[(s.consistency == l) & (s.agree == agree)].cos.dropna().values for l in levels]
                    pos = np.arange(len(levels)) + (j - 0.5) * 0.35
                    ax.boxplot(vals, positions=pos, widths=0.3, showfliers=False, patch_artist=True,
                               boxprops=dict(facecolor="C2" if agree else "C3", alpha=0.5), medianprops=dict(color="k"))
                ax.axhline(0, color="grey", lw=0.5)
                ax.set_xticks(range(len(levels)), [f"{l:g}" for l in levels])
                ax.set_xlabel("sign consistency of teacher $B_X$ over phases")
                ax.set_title(f"randB {form.replace('_form', ' form').replace('e-form', '$e$-form')}", fontsize=8)
            axes[0].set_ylabel("median cosine of hidden row\nwith exact gradient")
            axes[0].plot([], [], "s", color="C2", alpha=0.5, label="random sign = teacher's")
            axes[0].plot([], [], "s", color="C3", alpha=0.5, label="random sign opposite")
            axes[0].legend(fontsize=6, frameon=False)
            fig.tight_layout()
            self._save(fig, "fig_sign.svg")
            summary = t.groupby(["form", "agree"]).cos.agg(["mean", "median", "count"])
            summary.to_csv(self.output_dir / "sign_agreement_summary.csv")
            print(summary.round(3))
            print(t.consistency.value_counts(normalize=True).round(2))

            # two example neurons: teacher B centred near zero, and skewed to one side (fixed-k N = 20, TeachB exact form)
            N, k = hidden("fixed_k", "20")
            cands = []
            for s in range(5):
                pre = f"fixed_k|RFLO_teachB_at_exact_form|20|{s}"
                M, SE = d[pre + "|teacher_B_mean"], d[pre + "|teacher_B_se"]
                for i in range(N - k):
                    m, se = M[:, i], SE[:, i]
                    if np.all(np.isfinite(m)) and np.all(np.isfinite(se)) and np.all(se > 0):
                        scale = np.sqrt(np.mean(se ** 2) + np.var(m))
                        # probability that the teacher's draw is negative, under the mixture of the phases' N(mean, se^2)
                        grid = np.linspace(np.min(m - 6 * se), np.max(m + 6 * se), 4000)
                        mix = np.mean([np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd) for mu, sd in zip(m, se)], 0)
                        negative = np.trapezoid(mix[grid < 0], grid[grid < 0]) / np.trapezoid(mix, grid)
                        spread = np.std(m) / scale                      # phases visibly apart, not one spike
                        cands.append((negative, s, i, m, se, spread))
            centred = min((c for c in cands if c[5] > 0.3), key=lambda c: abs(c[0] - 0.5))
            skewed = min((c for c in cands if c[5] > 0.3), key=lambda c: min(c[0], 1 - c[0]))
            fig, axes = plt.subplots(1, 2, figsize=(7, 2.4))
            for ax, (score, s, i, m, se, _), title in zip(axes, (centred, skewed), ("centred", "skewed")):
                scale = np.sqrt(np.mean(se ** 2) + np.var(m))
                reach = max(4.0, float(np.max(np.abs(m) + 3 * se) / scale))
                x = np.linspace(-reach, reach, 800)
                mix = np.mean([np.exp(-0.5 * ((x - mu / scale) / (sd / scale)) ** 2) / (np.sqrt(2 * np.pi) * sd / scale)
                               for mu, sd in zip(m, se)], 0)
                for mu, sd in zip(m, se):
                    ax.plot(x, np.exp(-0.5 * ((x - mu / scale) / (sd / scale)) ** 2) / (np.sqrt(2 * np.pi) * sd / scale) / len(m),
                            color="C0", lw=0.6, alpha=0.6)
                ax.plot(x, mix, color="C0", lw=1.5, label="teacher $B_X$ (phases and their mixture)")
                ax.plot(x, np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi), "k--", lw=1, label="random $B_X\\sim N(0,1)$")
                neg = np.trapezoid(mix[x < 0], x[x < 0])
                ax.axvline(0, color="grey", lw=0.5)
                ax.set_title(f"{title}: seed {s}, hidden neuron {i};  teacher P($B<0$) = {neg:.2f}", fontsize=7)
                ax.set_xlabel("$B_X$ / its spread over the run")
            axes[0].legend(fontsize=6, frameon=False)
            fig.tight_layout()
            self._save(fig, "fig_B_examples.svg")
            used["fig_B_examples"] = [str(d[f"fixed_k|RFLO_teachB_at_exact_form|20|{c[1]}|path"]) for c in (centred, skewed)]
            print("examples", centred[:3], skewed[:3])

            # ---------------- 3. alignment of the hidden rows over training ----------------
            rules = ["RFLO_teachB_at_exact_form", "RFLO_teachB_plus_copy_at_exact_form", "RFLO_teachB_at_e-form",
                     "RFLO_teachB_plus_copy_at_e-form", "RFLO_teachB_plus_copy_at_murray", "RFLO_randB_at_exact_form",
                     "eprop_random", "H1", "H1_plus_copy"]
            fig, axes = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)
            used["fig_hidden_alignment"] = []
            for ax, sz in zip(axes, ("20", "10", "5")):
                N, k = hidden("fixed_k", sz)
                for j, rule in enumerate(rules):
                    curves = []
                    for s in range(5):
                        key = f"fixed_k|{rule}|{sz}|{s}"
                        if key + "|cos" not in d.files:
                            continue
                        curves.append(np.nanmean(d[key + "|cos"][:, :N - k], 1))
                        used["fig_hidden_alignment"].append(str(d[key + "|path"]))
                    if not curves:
                        continue
                    c = np.array(curves)
                    trials = np.arange(c.shape[1]) * 100
                    mean = pd.Series(np.nanmean(c, 0)).rolling(10, min_periods=1, center=True).mean().values   # 1000 trials
                    style = "-" if "teachB" in rule else ("--" if rule.startswith("H1") else ":")
                    ax.plot(trials, mean, style, color=f"C{j}", lw=1, label=LABEL[rule])
                ax.axhline(0, color="grey", lw=0.5)
                ax.set_title(f"fixed $k$, $N={sz}$ ({N - k} hidden neurons)", fontsize=8)
                ax.set_xlabel("trial")
            axes[0].set_ylabel("cosine of hidden rows with exact\ngradient (mean, 1000-trial window)")
            axes[-1].legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
            fig.tight_layout()
            self._save(fig, "fig_hidden_alignment.svg")

            (self.output_dir / "runs_used.json").write_text(json.dumps(used, indent=1))

    _RENDERERS = {
        "fig_B_phases.svg": _feedback_phases,
        "fig_nu_small.svg": _readout_feedback,
        "fig_B_examples.svg": _feedback_examples,
        "fig_sign.svg": _sign_agreement,
        "fig_hidden_alignment.svg": _hidden_alignment,
        "fig_nu_shift.svg": _feedback_distribution,
        "fig_update_sizes.svg": _update_sizes,
        "fig_jitter.svg": _jitter,
        "fig_silent_floors.svg": _silent_floors,
    }
