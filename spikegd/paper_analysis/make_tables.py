"""Render the paper tables from the benchmark summaries and curvature archives."""
from pathlib import Path
import numpy as np
import pandas as pd


MAIN = {"exact": "exact", "reservoir": "reservoir", "eprop_symmetric": "symmetric e-prop",
        "eprop_random": "random e-prop", "RFLO_randB@exact_form": "RFLO", "RFLO_teachB@exact_form": "NSR-RFLO",
        "RFLO_teachB+copy@exact_form": "NSR-RFLO+copy", "H1": "Lazy-Fit", "H1+copy": "Lazy-Fit+copy"}
VARIANTS = {"RFLO_randB@murray": "RFLO, Murray", "RFLO_randB@e-form": "RFLO, $e$-form",
            "RFLO_teachB@murray": "NSR-RFLO, Murray", "RFLO_teachB@e-form": "NSR-RFLO, $e$-form",
            "RFLO_teachB+copy@murray": "NSR-RFLO+copy, Murray", "RFLO_teachB+copy@e-form": "NSR-RFLO+copy, $e$-form"}
NAMES = {**MAIN, **VARIANTS}
SIZES = (20, 10, 7, 5, 4, 3, 2)
RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
LEVELS = (0.25, 0.5, 0.75, 1, 1.5, 2)
RED, GREEN = r"\textcolor{red}{%s}", r"\textcolor{green!50!black}{%s}"

LOCAL_NOTE = (r" In each column the best local rule, among all rules other than the exact gradient and the reservoir, is in bold.")
CAPTIONS = {
    "fk-train": r"\textbf{Fixed $k$: final training loss.} Mean loss of the last $250$ of $10^4$ trials, mean $\pm$ sd over seeds "
                r"0--4, for $k=2$ read-outs and $N$ neurons (\texttt{fixed\_k\_results/runs}). The own-map variants are below the "
                r"line." + LOCAL_NOTE,
    "fk-cos": r"\textbf{Fixed $k$: alignment with the exact gradient.} Median over training of the cosine between the rule's "
              r"update of the recurrent weights and the exact gradient at the same weights, mean $\pm$ sd over seeds 0--4 "
              r"(\texttt{fixed\_k\_results/runs}). The reservoir does not update the recurrent weights." + LOCAL_NOTE,
    "fk-gap": r"\textbf{Fixed $k$: fraction of the gap closed.} $(L_{\mathrm{res}}-L)/(L_{\mathrm{res}}-L_{\mathrm{exact}})$ from "
              r"the final training losses of Table~\ref{tab:fk-train} (means over seeds 0--4), which is $0$ for the reservoir and "
              r"$1$ for the exact gradient, and negative below the reservoir." + LOCAL_NOTE,
    "ratio-train": r"\textbf{Read-out ratio: final training loss.} Mean loss of the last $250$ of $10^4$ trials, mean $\pm$ sd over "
                   r"seeds 0--4, for $N=10$ neurons of which $k$ are read out (\texttt{ratio\_results/runs}). The task grows with "
                   r"$k$, so the columns are compared through Table~\ref{tab:ratio-gap}. The own-map variants are below the line."
                   + LOCAL_NOTE,
    "ratio-cos": r"\textbf{Read-out ratio: alignment with the exact gradient.} Median over training of the cosine between the "
                 r"rule's update of the recurrent weights and the exact gradient at the same weights, mean $\pm$ sd over seeds "
                 r"0--4 (\texttt{ratio\_results/runs})." + LOCAL_NOTE,
    "ratio-gap": r"\textbf{Read-out ratio: fraction of the gap closed.} $(L_{\mathrm{res}}-L)/(L_{\mathrm{res}}-L_{\mathrm{exact}})$ "
                 r"from the final training losses of Table~\ref{tab:ratio-train} (means over seeds 0--4), which is $0$ for the "
                 r"reservoir and $1$ for the exact gradient, and negative below the reservoir." + LOCAL_NOTE,
    "gap-variants": r"\textbf{Fraction of the gap closed by the own-map variants.} As Table~\ref{tab:res-gap}, for the six rules "
                    r"in which the own event map is approximated: the median and range over the seven sizes of the fixed-$k$ bench "
                    r"and the ten values of $k$ of the read-out ratio bench, and the number of them at which the rule ends below "
                    r"the reservoir.",
    "fk-transfer-input": r"\textbf{Fixed $k$, transfer to a jittered input.} Each rule is trained again with the input replaced by "
                         r"one copy jittered by $\sigma$. Final loss relative to the exact gradient trained under the same "
                         r"perturbation, as the ratio of the means over seeds 0--2 at each $N$ and the median over the seven sizes "
                         r"(\texttt{fixed\_k\_results/transfer/input\_*}). NSR-RFLO and Lazy-Fit and their variants replay the "
                         r"feedback or the fit saved from their unperturbed run, without a teacher; the other rules train under "
                         r"the perturbation as references." + LOCAL_NOTE,
    "fk-transfer-init": r"\textbf{Fixed $k$, transfer to a perturbed start.} As Table~\ref{tab:fk-transfer-input}, with the initial "
                        r"recurrent weights perturbed by $(w_\sigma/\sqrt N)\,\xi$, $\xi\sim\mathcal N(0,1)$ "
                        r"(\texttt{fixed\_k\_results/transfer/init\_*})." + LOCAL_NOTE,
    "abl-train": r"\textbf{Teacher ablation of NSR-RFLO: final training loss.} Mean $\pm$ sd over seeds 0--2, with one of the "
                 r"number of phases $P$, branched trials per phase $R$ and branches $M$ changed from the standard setting "
                 r"($P=5$, $R=3$, $M=16$, first row of each block, taken from the main runs). At $P=10^4$ every phase is one "
                 r"trial, so $R=1$ (\texttt{teacher\_ablation\_results/runs}). In each column and block the best setting is in "
                 r"bold, unless all values lie within $0.02$ ($0.002$ at $k=1$).",
    "abl-cos": r"\textbf{Teacher ablation of NSR-RFLO: alignment.} Median over training of the cosine between the update of the "
               r"recurrent weights and the exact gradient, mean over seeds 0--2, for the settings of Table~\ref{tab:abl-train}. "
               r"In each column and block the best setting is in bold, unless all values lie within $0.02$.",
    "abl-lazy-train": r"\textbf{Teacher ablation of Lazy-Fit+copy: final training loss.} Mean $\pm$ sd over seeds 0--2, with the "
                      r"number of phases $P$ or the recording interval $E$ changed from the standard setting ($P=5$, $E=10$, first "
                      r"row, taken from the main runs) (\texttt{teacher\_ablation\_results/runs}). In each column the best setting "
                      r"is in bold, unless all values lie within $0.02$ ($0.002$ at $k=1$).",
    "abl-lazy-cos": r"\textbf{Teacher ablation of Lazy-Fit+copy: alignment.} Median over training of the cosine between the update "
                    r"of the recurrent weights and the exact gradient, mean over seeds 0--2, for the settings of "
                    r"Table~\ref{tab:abl-lazy-train}. In each column the best setting is in bold, unless all values lie within "
                    r"$0.02$.",
    "optimizer": r"\textbf{Optimizer control.} The rules of the main text trained with AdaBelief (learning rate $10^{-2}$, as in the "
                 r"benches) and with plain SGD (learning rate $0.3$) on the fixed-$k$ networks with $N=20$ and $5$, mean over "
                 r"seeds 0--2 (\texttt{optimizer\_check\_results}): the final training loss, how far the weights into the hidden "
                 r"neurons moved over training, and the median cosine of the update with the exact gradient on the hidden neurons "
                 r"and on the read-outs. Symmetric e-prop does not update the hidden neurons. In each block, the lowest loss and "
                 r"the highest cosines of a local rule are in bold.",
}


def generate_tables(runs_dir, output_dir):
    """Build the benchmark LaTeX tables and their source manifest."""
    RUNS, OUT = Path(runs_dir), Path(output_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    sources, written = {}, []

    def number(value, digits=2):
        if value is None or not np.isfinite(value):
            return "---"
        return f"{value:.{digits}f}"


    def cell(mean, sd=None):
        if mean is None or not np.isfinite(mean):
            return "---"
        digits = 3 if abs(mean) < 0.1 else 2
        return f"{mean:.{digits}f}" + (f"$\\pm${sd:.{digits}f}" if sd is not None and np.isfinite(sd) else "")


    def mark(cells, values, low_is_good=True, tolerance=0.0):
        """Bold the best finite value of a column (lowest or highest), unless all lie within the tolerance. Rows that are not
        local rules (the exact gradient and the reservoir) are passed as NaN and never marked."""
        finite = [i for i, v in enumerate(values) if v is not None and np.isfinite(v)]
        if len(finite) < 2 or max(values[i] for i in finite) - min(values[i] for i in finite) <= tolerance:
            return cells
        best = (min if low_is_good else max)(finite, key=lambda i: values[i])
        cells = list(cells)
        cells[best] = r"\textbf{%s}" % cells[best]
        return cells


    def table(name, caption, spec, header, rows, source, size=r"\footnotesize\setlength{\tabcolsep}{2.5pt}", wide=False,
              note=None):
        caption = CAPTIONS.get(name, caption)
        body = "\n".join(row if row.startswith(("\\midrule", "\\cmidrule")) else row + r"\\" for row in rows)
        tabular = f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}"
        if wide:
            tabular = "\\resizebox{\\linewidth}{!}{%\n" + tabular + "}"
        text = (f"\\begin{{table}}[!htbp]\n\\centering\n\\caption{{{caption}}}\n\\label{{tab:{name}}}\n{size}\n"
                f"{tabular}\n\\end{{table}}\n")
        (OUT / f"{name}.tex").write_text(text)
        sources[name] = (source, note)
        written.append(text)


    def by_rule(rows_main, rows_variants):
        return rows_main + [r"\midrule"] + rows_variants


    def columns_marked(matrix, values, **kwargs):
        """matrix[rule][column] of cells and values -> rows of cells with each column's extremes coloured."""
        matrix = [list(row) for row in matrix]
        for column in range(len(matrix[0])):
            marked = mark([row[column] for row in matrix], [row[column] for row in values], **kwargs)
            for i, row in enumerate(matrix):
                row[column] = marked[i]
        return matrix


    def rule_rows(rules, matrix):
        return [" & ".join([NAMES[rule]] + row) for rule, row in zip(rules, matrix)]


    # ---------------------------------------------------------------------------------------------------------------------
    fk = pd.read_csv(RUNS / "fixed_k_results/table.csv")
    ra = pd.read_csv(RUNS / "ratio_results/table.csv")
    fk_get = lambda rule, n, key: fk[(fk.rule == rule) & (fk.N == n)][key].squeeze() if len(fk[(fk.rule == rule) & (fk.N == n)]) else np.nan
    ra_get = lambda rule, r, key: ra[(ra.rule == rule) & np.isclose(ra.ratio, r)][key].squeeze() if len(ra[(ra.rule == rule) & np.isclose(ra.ratio, r)]) else np.nan


    def gap(get, rule, axis):
        reservoir, exact = get("reservoir", axis, "train"), get("exact", axis, "train")
        return (reservoir - get(rule, axis, "train")) / (reservoir - exact)


    def per_axis(name, caption, get, axes, heads, key, sd_key, rules_main, rules_variants, low_is_good, source, wide=False,
                 skip=("exact", "reservoir")):
        rules = [r for r in list(rules_main) + list(rules_variants)]
        values = [[float(get(rule, a, key)) for a in axes] for rule in rules]
        cells = [[cell(v, None if sd_key is None else float(get(rule, a, sd_key))) for v, a in zip(row, axes)]
                 for rule, row in zip(rules, values)]
        cells = columns_marked(cells, [[np.nan if rule in skip else v for v in row] for rule, row in zip(rules, values)],
                               low_is_good=low_is_good)
        rows = rule_rows(rules, cells)
        rows = by_rule(rows[:len(rules_main)], rows[len(rules_main):])
        table(name, caption, "@{}l" + "c" * len(axes) + "@{}", "rule & " + " & ".join(heads) + r"\\", rows, source,
              wide=wide)


    N_HEADS = [f"$N={n}$" for n in SIZES]
    K_HEADS = [f"$k={round(10 * r)}$" for r in RATIOS]
    per_axis("fk-train", r"\textbf{Fixed $k$: final training loss.} Mean $\pm$ sd over five seeds of the mean loss of the last "
             r"$250$ trials. The six own-map variants are below the line. In each column the largest mean is in red and the "
             r"smallest in green.", fk_get, SIZES, N_HEADS, "train", "train_sd", MAIN, VARIANTS, True,
             "fixed_k_results/table.csv", wide=True)
    per_axis("fk-cos", r"\textbf{Fixed $k$: alignment with the exact gradient.} Median over training of the cosine of the "
             r"recurrent update with the exact gradient at the same weights, mean $\pm$ sd over five seeds. The reservoir does "
             r"not update the recurrent weights. In each column the largest mean is in green and the smallest in red.",
             fk_get, SIZES, N_HEADS, "cos_rec", "cos_rec_sd", MAIN, VARIANTS, False, "fixed_k_results/table.csv", wide=True)
    per_axis("ratio-train", r"\textbf{Read-out ratio: final training loss.} $N=10$ with $k$ read-outs, mean $\pm$ sd over five "
             r"seeds of the mean loss of the last $250$ trials. The task grows with $k$, so columns are comparable only through "
             r"Table~\ref{tab:ratio-gap}. In each column the largest mean is in red and the smallest in green.",
             ra_get, RATIOS, K_HEADS, "train", "train_sd", MAIN, VARIANTS, True, "ratio_results/table.csv", wide=True)
    per_axis("ratio-cos", r"\textbf{Read-out ratio: alignment with the exact gradient.} Median over training of the cosine of "
             r"the recurrent update with the exact gradient at the same weights, mean $\pm$ sd over five seeds. In each column "
             r"the largest mean is in green and the smallest in red.", ra_get, RATIOS, K_HEADS, "cos_rec", "cos_rec_sd", MAIN,
             VARIANTS, False, "ratio_results/table.csv", wide=True)

    # fraction of the reservoir-exact gap closed, per ratio and summarised over both benches
    learned = [r for r in MAIN if r not in ("exact", "reservoir")]
    gaps_ratio = {rule: [gap(ra_get, rule, r) for r in RATIOS] for rule in list(learned) + list(VARIANTS)}
    gaps_fixed = {rule: [gap(fk_get, rule, n) for n in SIZES] for rule in list(learned) + list(VARIANTS)}
    values = [gaps_ratio[rule] for rule in list(learned) + list(VARIANTS)]
    cells = columns_marked([[number(v) for v in row] for row in values], values, low_is_good=False)
    rows = rule_rows(list(learned) + list(VARIANTS), cells)
    table("ratio-gap", r"\textbf{Read-out ratio: fraction of the gap closed.} $(L_{\mathrm{res}}-L)/(L_{\mathrm{res}}-L_{\mathrm{exact}})$ "
          r"from the final training losses (means over five seeds), $0$ for the reservoir and $1$ for the exact gradient. In each "
          r"column the largest value is in green and the smallest in red.", "@{}l" + "r" * len(RATIOS) + "@{}",
          "rule & " + " & ".join(K_HEADS) + r"\\", by_rule(rows[:len(learned)], rows[len(learned):]),
          "ratio_results/table.csv")
    fixed_gap_rows = rule_rows(list(learned) + list(VARIANTS),
                               columns_marked([[number(v) for v in gaps_fixed[rule]] for rule in list(learned) + list(VARIANTS)],
                                              [gaps_fixed[rule] for rule in list(learned) + list(VARIANTS)], low_is_good=False))
    table("fk-gap", r"\textbf{Fixed $k$: fraction of the gap closed.} $(L_{\mathrm{res}}-L)/(L_{\mathrm{res}}-L_{\mathrm{exact}})$ "
          r"from the final training losses (means over five seeds). In each column the largest value is in green and the "
          r"smallest in red.", "@{}l" + "r" * len(SIZES) + "@{}", "rule & " + " & ".join(N_HEADS) + r"\\",
          by_rule(fixed_gap_rows[:len(learned)], fixed_gap_rows[len(learned):]), "fixed_k_results/table.csv")


    def gap_summary(name, caption, rules):
        rows = []
        for rule in rules:
            f, r = np.array(gaps_fixed[rule]), np.array(gaps_ratio[rule])
            rows.append(f"{NAMES[rule]} & ${np.median(f):.2f}$ & ${f.min():.2f}$ to ${f.max():.2f}$ & ${int((f < 0).sum())}$ & "
                        f"${np.median(r):.2f}$ & ${r.min():.2f}$ to ${r.max():.2f}$ & ${int((r < 0).sum())}$")
        header = (r" & \multicolumn{3}{c}{fixed $k$ ($7$ sizes)} & \multicolumn{3}{c}{read-out ratio ($10$ values of $k$)}\\" "\n"
                  r"\cmidrule(lr){2-4}\cmidrule(l){5-7}" "\n" r"rule & median & range & below res. & median & range & below res.\\")
        table(name, caption, "@{}lcccccc@{}", header, rows, "fixed_k_results/table.csv, ratio_results/table.csv",
              size=r"\footnotesize\setlength{\tabcolsep}{3pt}")


    gap_summary("res-gap", r"\textbf{Fraction of the gap between the reservoir and the exact gradient closed by each rule.} "
                r"$(L_{\mathrm{res}}-L)/(L_{\mathrm{res}}-L_{\mathrm{exact}})$ from the final training loss (mean over five seeds) "
                r"at each network size of the fixed-$k$ bench and each $k$ of the read-out ratio bench, shown as the median and "
                r"the range over sizes or $k$, and the number of sizes or $k$ at which the rule ends below the reservoir.",
                learned)
    gap_summary("gap-variants", r"\textbf{Fraction of the gap closed by the own-map variants.} As Table~\ref{tab:res-gap}, for the "
                r"six rules in which the own event map is approximated.", VARIANTS)

    # ---- transfer (fixed k): loss relative to the exact gradient under the same perturbation, median over the sizes ----
    tr = pd.read_csv(RUNS / "fixed_k_results/transfer_table.csv")
    incomplete = []
    for case, name, what in (("input", "fk-transfer-input", r"the input replaced by one copy jittered by $\sigma$"),
                             ("init", "fk-transfer-init", r"the initial recurrent weights perturbed by $(w_\sigma/\sqrt N)\,\xi$")):
        rules = list(MAIN) + list(VARIANTS)
        values = []
        for rule in rules:
            row = []
            for level in LEVELS:
                part = tr[(tr.case == case) & np.isclose(tr.level, level) & (tr.rule == rule)]
                if len(part) < len(SIZES) or (part.n_seeds < 3).any():
                    incomplete.append(f"{case} {level:g} {NAMES[rule]}: {len(part)} of {len(SIZES)} sizes, "
                                      f"min seeds {int(part.n_seeds.min()) if len(part) else 0}")
                row.append(float(part.over_exact.median()) if len(part) else np.nan)
            values.append(row)
        cells = columns_marked([[number(v) for v in row] for row in values],
                               [[np.nan if rule in ("exact", "reservoir") else v for v in row] for rule, row in zip(rules, values)])
        rows = rule_rows(rules, cells)
        symbol = r"$\sigma$" if case == "input" else r"$w_\sigma$"
        table(name, rf"\textbf{{Fixed $k$, transfer: {what}.}} Final loss relative to the exact gradient trained under the same "
              rf"perturbation ({symbol} in the columns), taken per network size as the ratio of the means over three seeds and "
              r"shown as the median over the seven sizes. NSR-RFLO and Lazy-Fit and their variants replay the feedback or the fit "
              r"saved from their unperturbed run. In each column the largest value is in red and the smallest in green.",
              "@{}lcccccc@{}", "rule & " + " & ".join(f"${level:g}$" for level in LEVELS) + r"\\",
              by_rule(rows[:len(MAIN)], rows[len(MAIN):]), "fixed_k_results/transfer_table.csv",
              note="; ".join(i for i in incomplete if i.startswith(case)) or None)

    # ---- curvature: lambda_max over that of the exact gradient at the checkpoint with the same training loss ----
    def curvature(folder):
        out = {}
        for path in sorted((RUNS / folder / "curvature").glob("*.npz")):
            rule = Path(path).name.split("__")[0].replace("_at_", "@").replace("_plus_", "+")
            with np.load(path, allow_pickle=True) as data:
                if "lambda_max_matched" in data and np.isfinite(data["lambda_max_matched"]) and data["lambda_max_matched"] > 0:
                    out.setdefault(rule, []).append(float(data["lambda_max"]) / float(data["lambda_max_matched"]))
        return out


    cf, cr = curvature("fixed_k_results"), curvature("ratio_results")
    rules = [r for r in list(MAIN) + list(VARIANTS) if r != "exact"]
    medians = [[np.median(c[rule]) if rule in c else np.nan for c in (cf, cr)] for rule in rules]
    cells = columns_marked([[number(v) for v in row] for row in medians], medians)
    rows = []
    for rule, marked in zip(rules, cells):
        parts = [NAMES[rule]]
        for c, m in zip((cf, cr), marked):
            parts += [m, f"{100 * np.mean(np.array(c[rule]) > 1):.0f}" if rule in c else "---",
                      str(len(c[rule])) if rule in c else "0"]
        rows.append(" & ".join(parts))
    missing_curvature = [NAMES[r] for r in rules if r not in cf or r not in cr]
    table("curvature", r"\textbf{Curvature at the final weights.} Largest eigenvalue of the Hessian of the loss over the recurrent "
          r"and read-out weights at the final weights, divided by that of the exact gradient at the checkpoint where it had the "
          r"same training loss (same seed and network): the median over the runs of a rule, the percentage of runs with a ratio "
          r"above $1$, and the number of runs. In each column of medians the largest is in red and the smallest in green.",
          "@{}lcccccc@{}", r" & \multicolumn{3}{c}{fixed $k$} & \multicolumn{3}{c}{read-out ratio}\\" "\n"
          r"\cmidrule(lr){2-4}\cmidrule(l){5-7}" "\n" r"rule & median & sharper (\%) & runs & median & sharper (\%) & runs\\",
          by_rule(rows[:len(MAIN) - 1], rows[len(MAIN) - 1:]), "fixed_k_results/curvature/*.npz, ratio_results/curvature/*.npz",
          note=("no curvature runs yet for: " + ", ".join(missing_curvature)) if missing_curvature else None)

    # ---- teacher ablation ----
    ab = pd.read_csv(RUNS / "teacher_ablation_results/table.csv")
    NETWORKS = (("fixed_k", 2), ("fixed_k", 5), ("fixed_k", 20), ("ratio", 0.1), ("ratio", 0.2), ("ratio", 0.5))
    NET_HEADS = ["$N=2$", "$N=5$", "$N=20$", "$k=1$", "$k=2$", "$k=5$"]
    knob = lambda variant: {part[0]: int(part[1:]) for part in variant.split("_")}
    show = lambda v: "$10^4$" if v == 10000 else f"${v}$"


    def ablation(name, caption, key, sd_key, blocks, knobs, low_is_good):
        rows = []
        for index, (rule, variants) in enumerate(blocks):
            if index:
                rows.append(r"\midrule")
            rows.append(rf"\multicolumn{{{len(knobs) + len(NETWORKS)}}}{{@{{}}l}}{{\textit{{{NAMES[rule]}}}}}")
            values, cells = [], []
            for variant in variants:
                row_v, row_c = [], []
                for bench, size in NETWORKS:
                    part = ab[(ab.rule == rule) & (ab.bench == bench) & np.isclose(ab["size"], size) & (ab.variant == variant)]
                    row_v.append(float(part[key].squeeze()) if len(part) else np.nan)
                    row_c.append(cell(row_v[-1], float(part[sd_key].squeeze()) if len(part) and sd_key else None))
                values.append(row_v); cells.append(row_c)
            for column, (bench, size) in enumerate(NETWORKS):
                tolerance = 0.002 if (bench, size) == ("ratio", 0.1) and key == "train" else 0.02
                marked = mark([row[column] for row in cells], [row[column] for row in values], low_is_good=low_is_good,
                              tolerance=tolerance)
                for i, row in enumerate(cells):
                    row[column] = marked[i]
            for variant, row in zip(variants, cells):
                rows.append(" & ".join([show(knob(variant)[k]) for k in knobs] + row))
        table(name, caption, "@{}" + "l" * len(knobs) + "c" * len(NETWORKS) + "@{}",
              " & ".join([f"${k}$" for k in knobs] + NET_HEADS) + r"\\", rows, "teacher_ablation_results/table.csv")


    TEACH = ["P5_R3_M16", "P1_R3_M16", "P100_R3_M16", "P10000_R1_M16", "P5_R1_M16", "P5_R10_M16", "P5_R3_M4", "P5_R3_M64"]
    LAZY = ["P5_E10", "P2_E10", "P20_E10", "P5_E2", "P5_E50"]
    nsr_blocks = [("RFLO_teachB@exact_form", TEACH), ("RFLO_teachB+copy@exact_form", TEACH)]
    ablation("abl-train", r"\textbf{Teacher ablation of NSR-RFLO: final training loss.} Mean $\pm$ sd over three seeds, with one of "
             r"$P$, $R$ and $M$ changed from the standard setting ($P=5$, $R=3$, $M=16$, first row of each block). At $P=10^4$ "
             r"every phase is one trial, so $R=1$. In each column and block the largest mean is in red and the smallest in green, "
             r"unless all values lie within $0.02$ ($0.002$ at $k=1$).", "train", "train_sd", nsr_blocks, "PRM", True)
    ablation("abl-cos", r"\textbf{Teacher ablation of NSR-RFLO: alignment.} Median over training of the cosine of the recurrent "
             r"update with the exact gradient, mean over three seeds, for the settings of Table~\ref{tab:abl-train}. In each "
             r"column and block the largest mean is in green and the smallest in red, unless all values lie within $0.02$.",
             "cos_rec", None, nsr_blocks, "PRM", False)
    ablation("abl-lazy-train", r"\textbf{Teacher ablation of Lazy-Fit+copy: final training loss.} Mean $\pm$ sd over three seeds, "
             r"with the number of phases $P$ or the recording interval $E$ changed from the standard setting ($P=5$, $E=10$, first "
             r"row). The largest mean of each column is in red and the smallest in green, unless all values lie within $0.02$ "
             r"($0.002$ at $k=1$).", "train", "train_sd", [("H1+copy", LAZY)], "PE", True)
    ablation("abl-lazy-cos", r"\textbf{Teacher ablation of Lazy-Fit+copy: alignment.} Median over training of the cosine of the "
             r"recurrent update with the exact gradient, mean over three seeds, for the settings of "
             r"Table~\ref{tab:abl-lazy-train}.", "cos_rec", None, [("H1+copy", LAZY)], "PE", False)

    # ---- optimizer control ----
    op = pd.read_csv(RUNS / "optimizer_check_results/table.csv")
    rows = []
    for index, n in enumerate((20, 5)):
        if index:
            rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{$N={n}$}}}}")
        block_rules, block_cells, block_values = [], [], []
        for rule in MAIN:
            part = op[(op.N == n) & (op.rule == rule)]
            if not len(part):
                continue
            cells, values = [], []
            for key in ("train", "moved", "cos_hidden", "cos_readout"):
                for optimizer in ("adabelief", "sgd"):
                    value = part[part.optimizer.str.startswith(optimizer)][key]
                    v = float(value.squeeze()) if len(value) else np.nan
                    cells.append(number(v, 1 if key == "moved" else 2) if len(value) else "---")
                    values.append(np.nan if rule == "exact" else v)
            block_rules.append(rule); block_cells.append(cells); block_values.append(values)
        for column in range(8):
            if column in (2, 3):          # distance moved: not a measure of quality, not marked
                continue
            marked = mark([row[column] for row in block_cells], [row[column] for row in block_values],
                          low_is_good=column < 2)
            for i, row in enumerate(block_cells):
                row[column] = marked[i]
        rows += [" & ".join([NAMES[rule]] + cells) for rule, cells in zip(block_rules, block_cells)]
    table("optimizer", r"\textbf{Optimizer control.} The same rules trained with AdaBelief (learning rate $10^{-2}$, as in the "
          r"benches) and with plain SGD (learning rate $0.3$) on the fixed-$k$ networks, mean over seeds 0--2: the final "
          r"training loss, how far the weights into the hidden neurons moved over training, and the median cosine of the update "
          r"with the exact gradient on the hidden neurons and on the read-outs. Symmetric e-prop does not update the hidden "
          r"neurons.", "@{}lcccccccc@{}",
          r" & \multicolumn{2}{c}{loss} & \multicolumn{2}{c}{$|W_{\mathrm{end}}-W_{\mathrm{start}}|$, hidden} & "
          r"\multicolumn{2}{c}{cosine, hidden} & \multicolumn{2}{c}{cosine, read-out}\\" "\n"
          r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}" "\n"
          r"rule & AdaB. & SGD & AdaB. & SGD & AdaB. & SGD & AdaB. & SGD\\", rows, "optimizer_check_results/table.csv")

    (OUT / "all_tables.tex").write_text("% made by spikegd/paper_analysis/make_tables.py\n" + "\n".join(written))
    lines = ["# tables", "", "Made by `spikegd/paper_analysis/make_tables.py`; `all_tables.tex` holds all of them in this order.", "",
             "| table (label `tab:<name>`) | made from | missing |", "|---|---|---|"]
    lines += [f"| `{name}.tex` | `{source}` | {note or ''} |" for name, (source, note) in sources.items()]
    lines += ["", "Not made yet: transfer on the read-out ratio bench and transfer of the teacher ablation (runs unfinished)."]
    (OUT / "SOURCES.md").write_text("\n".join(lines) + "\n")
    print("\n".join(f"{name}: {note}" for name, (source, note) in sources.items() if note) or "all tables complete")
    print(f"wrote {len(sources)} tables to {OUT}")
    return OUT / "all_tables.tex"
