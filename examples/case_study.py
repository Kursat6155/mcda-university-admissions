#!/usr/bin/env python3
"""Illustrative case study: SAW vs TOPSIS and weight sensitivity.

ALL DATA IN ``examples/data/programmes_illustrative.csv`` IS SYNTHETIC.
The eight programmes (Programme A–H at "University 1–4") are fictional and
exist only to demonstrate the methods; nothing here is real admissions,
tuition, or university data.

Run from anywhere with ``python examples/case_study.py``. Figures are written
to ``docs/img/ranking_comparison.png`` and ``docs/img/sensitivity_heatmap.png``.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from tercih import one_at_a_time, ranks, saw_scores, topsis

ACCENT_ORANGE = "#E8803F"
ACCENT_BLUE = "#3FA7E8"

CRITERIA = [
    "success_rank_threshold",
    "tuition",
    "city_living_cost_index",
    "employability_score",
    "student_satisfaction",
    "distance_from_home_km",
]
COST_CRITERIA = {
    "success_rank_threshold",
    "tuition",
    "city_living_cost_index",
    "distance_from_home_km",
}
# Illustrative weights chosen only for this synthetic demonstration.
WEIGHTS = {
    "success_rank_threshold": 0.25,
    "tuition": 0.20,
    "city_living_cost_index": 0.10,
    "employability_score": 0.25,
    "student_satisfaction": 0.10,
    "distance_from_home_km": 0.10,
}


def load_case_data(data_path: Path) -> tuple[list[str], np.ndarray]:
    """Load the synthetic programme matrix, ignoring ``#`` comment lines."""
    with data_path.open("r", encoding="utf-8-sig", newline="") as handle:
        lines = [
            line for line in handle if line.strip() and not line.lstrip().startswith("#")
        ]
    reader = csv.DictReader(io.StringIO("".join(lines)))
    rows = list(reader)
    if not rows:
        raise ValueError(f"no data rows in {data_path}")
    labels = [row["programme"].strip() for row in rows]
    matrix = np.array([[float(row[name]) for name in CRITERIA] for row in rows])
    return labels, matrix


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_path = repo_root / "examples" / "data" / "programmes_illustrative.csv"
    image_dir = repo_root / "docs" / "img"
    image_dir.mkdir(parents=True, exist_ok=True)

    labels, matrix = load_case_data(data_path)
    weights = np.array([WEIGHTS[name] for name in CRITERIA], dtype=float)
    benefit_mask = np.array([name not in COST_CRITERIA for name in CRITERIA], dtype=bool)

    saw = saw_scores(matrix, weights, benefit_mask, normalization="minmax")
    topsis_result = topsis(matrix, weights, benefit_mask)
    closeness = topsis_result.closeness
    saw_ranks = ranks(saw)
    topsis_ranks = ranks(closeness)

    print("SYNTHETIC ILLUSTRATIVE DATA ONLY — all programmes and values are fictional.")
    print(f"{'Programme':<13} {'SAW':>8} {'SAW rank':>9} {'TOPSIS':>8} {'TOPSIS rank':>12}")
    for index, label in enumerate(labels):
        print(
            f"{label:<13} {saw[index]:>8.4f} {int(saw_ranks[index]):>9d} "
            f"{closeness[index]:>8.4f} {int(topsis_ranks[index]):>12d}"
        )

    # Figure 1: ranking bar chart comparing SAW vs TOPSIS.
    positions = np.arange(len(labels))
    width = 0.38
    figure, axis = plt.subplots(figsize=(10.5, 5.6))
    axis.bar(
        positions - width / 2, saw, width, label="SAW (min-max)", color=ACCENT_ORANGE
    )
    axis.bar(
        positions + width / 2,
        closeness,
        width,
        label="TOPSIS closeness coefficient",
        color=ACCENT_BLUE,
    )
    axis.set_xticks(positions, labels, rotation=20, ha="right")
    axis.set_ylabel("Normalised score (0–1)")
    axis.set_ylim(0.0, 1.0)
    axis.set_title(
        "Illustrative synthetic data: SAW vs TOPSIS scores for 8 fictional programmes"
    )
    axis.legend(frameon=False, loc="upper right")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    figure.tight_layout()
    ranking_path = image_dir / "ranking_comparison.png"
    figure.savefig(ranking_path, dpi=160)
    plt.close(figure)

    # Figure 2: sensitivity heat map of TOPSIS ranks under ±0.10 weight changes.
    deltas = (-0.10, 0.10)
    analysis = one_at_a_time(
        matrix,
        weights,
        benefit_mask,
        method="topsis",
        deltas=deltas,
        criteria_names=CRITERIA,
    )
    columns: list[tuple[str, np.ndarray]] = [("Baseline", analysis.base_ranks)]
    for criterion in CRITERIA:
        for delta in deltas:
            match = next(
                item
                for item in analysis.perturbations
                if item.criterion == criterion and np.isclose(item.delta, delta)
            )
            columns.append((f"{criterion}\n{delta:+.2f}", match.ranks))

    rank_matrix = np.column_stack([column_ranks for _, column_ranks in columns])
    figure, axis = plt.subplots(figsize=(15.5, 5.8))
    colour_map = LinearSegmentedColormap.from_list(
        "tercih_rank", [ACCENT_ORANGE, "#F6E3D6", ACCENT_BLUE]
    )
    image = axis.imshow(
        rank_matrix,
        cmap=colour_map,
        vmin=1,
        vmax=len(labels),
        aspect="auto",
    )
    axis.set_yticks(np.arange(len(labels)), labels)
    axis.set_xticks(
        np.arange(len(columns)),
        [column_label for column_label, _ in columns],
        rotation=60,
        ha="right",
        fontsize=8,
    )
    for row_index in range(len(labels)):
        for column_index in range(len(columns)):
            rank_value = int(rank_matrix[row_index, column_index])
            axis.text(
                column_index,
                row_index,
                str(rank_value),
                ha="center",
                va="center",
                fontsize=7.5,
                color="black",
            )
    axis.set_title(
        "TOPSIS rank sensitivity to one-at-a-time weight changes (±0.10)\n"
        "Illustrative synthetic data — 1 = best rank"
    )
    colour_bar = figure.colorbar(image, ax=axis, fraction=0.02, pad=0.015)
    colour_bar.set_label("Rank (1 = best)")
    colour_bar.set_ticks(range(1, len(labels) + 1))
    figure.tight_layout()
    heatmap_path = image_dir / "sensitivity_heatmap.png"
    figure.savefig(heatmap_path, dpi=160)
    plt.close(figure)

    total_reversals = sum(len(item.reversals) for item in analysis.perturbations)
    print(f"Saved {ranking_path}")
    print(f"Saved {heatmap_path}")
    print(
        f"One-at-a-time perturbations checked: {len(analysis.perturbations)}; "
        f"total pairwise rank reversals: {total_reversals}"
    )


if __name__ == "__main__":
    main()
