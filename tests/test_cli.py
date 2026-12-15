"""Smoke tests for the ``tercih`` command-line interface."""

from __future__ import annotations

import subprocess
import sys

from tercih.cli import main


def test_cli_rank_topsis_smoke_test(tmp_path):
    csv_path = tmp_path / "alternatives.csv"
    csv_path.write_text(
        "# SYNTHETIC test data\n"
        "name,benefit,cost\n"
        "Alpha,10,5\n"
        "Beta,8,9\n"
        "Gamma,6,8\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "tercih.cli",
            "rank",
            str(csv_path),
            "--weights",
            "0.6,0.4",
            "--method",
            "topsis",
            "--cost",
            "cost",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    assert any("TOPSIS" in line for line in lines)
    alpha_line = next(line for line in lines if "Alpha" in line)
    assert alpha_line.split()[0] == "1"
    assert alpha_line.split()[-1] == "1.0000"


def test_cli_rejects_wrong_number_of_weights(tmp_path, capsys):
    csv_path = tmp_path / "alternatives.csv"
    csv_path.write_text("name,c1,c2\nA,1,2\nB,2,1\n", encoding="utf-8")
    code = main(["rank", str(csv_path), "--weights", "0.5", "--method", "saw"])
    captured = capsys.readouterr()
    assert code == 2
    assert "expected 2 weights" in captured.err
