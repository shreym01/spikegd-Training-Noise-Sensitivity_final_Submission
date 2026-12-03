"""Generate the QIF paper figures and regenerate benchmark analyses."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from spikegd.paper_analysis import extract, make_tables
from spikegd.paper_analysis.figures import PaperFigures

EXPERIMENT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = EXPERIMENT_DIR / "outputs"
DATA_DIR = OUTPUT_DIR / "data"
RUNS_DIR = EXPERIMENT_DIR.parent / "QIF_test_bench" / "outputs"

FIGURE_GROUPS = {
    "feedback": (
        "fig_B_phases.svg",
        "fig_B_examples.svg",
        "fig_nu_small.svg",
        "fig_sign.svg",
        "fig_nu_shift.svg",
        "fig_hidden_alignment.svg",
        "fig_update_sizes.svg",
    ),
    "jitter": ("fig_jitter.svg",),
    "floors": ("fig_silent_floors.svg",),
}


def prepare_feedback_data(runs_dir: str | Path, data_dir: str | Path) -> Path:
    """Extract the data shared by the feedback and gradient figures."""
    data_dir = Path(data_dir)
    extract.extract(runs_dir, data_dir)
    extract.extract_update_sizes(runs_dir, data_dir)
    return data_dir


def generate_figure(
    filename: str,
    output_dir: str | Path = OUTPUT_DIR,
    *,
    runs_dir: str | Path | None = None,
    feedback_data: str | Path | None = None,
) -> Path:
    """Generate one SVG, optionally using previously extracted feedback data."""
    output_dir = Path(output_dir)
    if filename in FIGURE_GROUPS["feedback"] and feedback_data is None and runs_dir is not None:
        feedback_data = output_dir / "data"
        extractor = extract.extract_update_sizes if filename == "fig_update_sizes.svg" else extract.extract
        extractor(runs_dir, feedback_data)

    floor_data = None
    if filename == "fig_silent_floors.svg" and runs_dir is not None:
        from experiments.QIF_test_bench import fixed_k_bench, ratio_bench
        from spikegd.paper_analysis import floors

        floor_data = floors.compute(output_dir / "floors.json", fixed_k_bench, ratio_bench)

    return PaperFigures(
        DATA_DIR, output_dir, feedback_data=feedback_data, runs_dir=runs_dir, floor_data=floor_data
    ).render(filename)


def generate_figures(
    groups: Sequence[str] | None = None,
    output_dir: str | Path = OUTPUT_DIR,
    *,
    runs_dir: str | Path | None = None,
) -> list[Path]:
    """Generate the selected SVGs from bundled inputs or saved benchmark runs."""
    selected = tuple(FIGURE_GROUPS) if groups is None else tuple(groups)
    unknown = [group for group in selected if group not in FIGURE_GROUPS]
    if unknown:
        raise ValueError(f"Unknown figure group {unknown[0]!r}. Choose from {', '.join(FIGURE_GROUPS)}.")

    feedback_data = None
    if runs_dir is not None and "feedback" in selected:
        feedback_data = prepare_feedback_data(runs_dir, Path(output_dir) / "data")
    return [
        generate_figure(name, output_dir, runs_dir=runs_dir, feedback_data=feedback_data)
        for group in selected
        for name in FIGURE_GROUPS[group]
    ]


def generate_benchmark_tables(
    runs_dir: str | Path = RUNS_DIR,
    output_dir: str | Path = OUTPUT_DIR / "from_runs" / "tables",
) -> Path:
    """Build the benchmark LaTeX tables from summaries and curvature archives."""
    return make_tables.generate_tables(runs_dir, output_dir)


def regenerate_spike_order(output_dir: str | Path = OUTPUT_DIR) -> Path:
    """Recompute spike reordering under transfer perturbations."""
    from experiments.QIF_test_bench import fixed_k_bench
    from spikegd.paper_analysis import reorder

    return reorder.compute(Path(output_dir) / "reorder.csv", fixed_k_bench)


def generate_supplementary_figures(
    output_dir: str | Path = OUTPUT_DIR / "supplementary",
    *,
    reorder_path: str | Path | None = None,
) -> None:
    """Generate the transfer tables and supplementary feedback plots."""
    PaperFigures(DATA_DIR, output_dir).render_supplementary(reorder_path=reorder_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--groups", nargs="+", choices=tuple(FIGURE_GROUPS),
        help="Figure groups to generate. Defaults to all groups.",
    )
    parser.add_argument("--output", type=Path, help="Destination for figures and analysis files.")
    parser.add_argument("--runs", type=Path, default=RUNS_DIR, help="Benchmark output directory.")
    parser.add_argument("--from-runs", action="store_true", help="Regenerate the figure inputs.")
    parser.add_argument("--benchmark-tables", action="store_true", help="Generate benchmark LaTeX tables.")
    parser.add_argument("--spike-reordering", action="store_true", help="Recompute spike reordering.")
    parser.add_argument("--supplementary", action="store_true", help="Generate supplementary plots and tables.")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    output_dir = args.output or (OUTPUT_DIR / "from_runs" if args.from_runs else OUTPUT_DIR)
    runs_dir = args.runs if args.from_runs else None
    generate_figures(args.groups, output_dir, runs_dir=runs_dir)
    if args.benchmark_tables:
        generate_benchmark_tables(args.runs, output_dir / "tables")
    reorder_path = regenerate_spike_order(output_dir) if args.spike_reordering else None
    if args.supplementary:
        generate_supplementary_figures(output_dir / "supplementary", reorder_path=reorder_path)


if __name__ == "__main__":
    main()
