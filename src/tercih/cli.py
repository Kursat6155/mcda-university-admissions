"""Command-line interface for the ``tercih`` toolkit."""

from __future__ import annotations

import argparse
import csv
import io
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .topsis import topsis
from .weighted_sum import rank_order, ranks, saw_scores


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV file, ignoring blank lines and ``#`` comment lines."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        lines = [
            line for line in handle if line.strip() and not line.lstrip().startswith("#")
        ]
    if not lines:
        raise ValueError("CSV file is empty")
    table = list(csv.reader(io.StringIO("".join(lines))))
    if not table:
        raise ValueError("CSV file has no header")
    header = [cell.strip() for cell in table[0]]
    rows: list[dict[str, str]] = []
    for line_number, raw in enumerate(table[1:], start=2):
        if not raw or all(not cell.strip() for cell in raw):
            continue
        if len(raw) != len(header):
            raise ValueError(
                f"CSV row {line_number} has {len(raw)} fields, expected {len(header)}"
            )
        rows.append(dict(zip(header, (cell.strip() for cell in raw))))
    if not rows:
        raise ValueError("CSV file has no data rows")
    return header, rows


def _numeric_columns(header: list[str], rows: list[dict[str, str]], id_col: str) -> list[str]:
    columns: list[str] = []
    for name in header:
        if name == id_col:
            continue
        try:
            for row in rows:
                float(row[name])
        except ValueError:
            continue
        columns.append(name)
    return columns


def _split_csv_arg(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _rank_command(args: argparse.Namespace) -> int:
    path = Path(args.data)
    header, rows = _read_csv(path)
    if not header:
        raise ValueError("CSV header is missing")
    id_col = args.id_col or header[0]
    if id_col not in header:
        raise ValueError(f"identifier column {id_col!r} not found in CSV")
    labels = [row[id_col] for row in rows]
    criteria = _numeric_columns(header, rows, id_col)
    if not criteria:
        raise ValueError("no numeric criterion columns found in CSV")

    weight_parts = _split_csv_arg(args.weights)
    try:
        weights = [float(part) for part in weight_parts]
    except ValueError as exc:
        raise ValueError("weights must be comma-separated numbers") from exc
    if len(weights) != len(criteria):
        raise ValueError(
            f"expected {len(criteria)} weights for criteria {criteria}, got {len(weights)}"
        )

    cost_names = set(_split_csv_arg(args.cost)) if args.cost else set()
    unknown_costs = sorted(cost_names - set(criteria))
    if unknown_costs:
        raise ValueError(f"unknown cost criteria: {', '.join(unknown_costs)}")
    benefit_mask = [name not in cost_names for name in criteria]

    matrix = np.array(
        [[float(row[name]) for name in criteria] for row in rows], dtype=float
    )
    if args.method == "saw":
        scores = saw_scores(matrix, weights, benefit_mask, normalization="minmax")
    else:
        scores = topsis(matrix, weights, benefit_mask).closeness

    order = rank_order(scores)
    rank_values = ranks(scores)
    name_width = max(12, max(len(label) for label in labels))
    print(f"Method: {args.method.upper()}  |  Criteria: {', '.join(criteria)}")
    print(f"{'Rank':<6} {'Alternative':<{name_width}} {'Score':>10}")
    for index in order:
        print(f"{int(rank_values[index]):<6} {labels[index]:<{name_width}} {scores[index]:>10.4f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the ``tercih`` CLI."""
    parser = argparse.ArgumentParser(
        prog="tercih",
        description="Transparent MCDA ranking: weighted sum (SAW) and TOPSIS.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    rank_parser = subparsers.add_parser(
        "rank", help="rank alternatives from a CSV file"
    )
    rank_parser.add_argument("data", help="path to a CSV file with an id column and numeric criteria")
    rank_parser.add_argument(
        "--weights",
        required=True,
        help="comma-separated criterion weights (rescaled to sum to 1)",
    )
    rank_parser.add_argument(
        "--method",
        choices=("saw", "topsis"),
        default="topsis",
        help="ranking method (default: topsis)",
    )
    rank_parser.add_argument(
        "--cost",
        default="",
        help="comma-separated names of cost criteria; all other criteria are benefits",
    )
    rank_parser.add_argument(
        "--id-col",
        default="",
        help="label column name (default: first column)",
    )
    rank_parser.set_defaults(func=_rank_command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``tercih`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, IndexError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
