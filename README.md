# University Choice with MCDA: Weighted Sum, AHP and TOPSIS in Python

An open multi-criteria decision-support toolkit with weighted sum, AHP and TOPSIS methods, sensitivity analysis and an illustrative application to choosing university programmes.
The Python package is called `tercih`, the Turkish word for "choice".

[![CI](https://github.com/Kursat6155/mcda-university-admissions/actions/workflows/ci.yml/badge.svg)](https://github.com/Kursat6155/mcda-university-admissions/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

![SAW vs TOPSIS ranking comparison on synthetic illustrative data](docs/img/ranking_comparison.png)

*Figure: ranking comparison on synthetic illustrative data. All eight programmes
(Programme A–H at "University 1–4") and every value in the example CSV are
fictional. They are not real university, tuition, or admission data.*


📄 **Project poster:** [PDF](docs/poster/poster.pdf) · [PNG](docs/poster/poster.png) — one-page summary of motivation, method, results and limitations.

## Why

University programme choice involves competing criteria: admission difficulty,
tuition, living costs, employability, satisfaction, and distance from home.
Informal rankings often hide how weights and normalisation choices affect the
result. This repository opens up the **method** — transparent, tested MCDA
algorithms and a clearly labelled illustrative case study — rather than the
code or data of any commercial product.

The author previously built [ykstercihyap.com](https://ykstercihyap.com), a
university-preference decision-support platform for Turkish students. This
repository is an independent, open toolkit for the underlying multi-criteria
methods; it does not contain that product's code or data.

## Install

```bash
pip install git+https://github.com/Kursat6155/mcda-university-admissions
```

For development from a clone:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quickstart

```python
import numpy as np
from tercih import ahp_weights, consistency_report, ranks, saw_scores, topsis

# Illustrative 4-programme, 3-criterion matrix:
# columns = [rank threshold (cost), tuition (cost), employability (benefit)]
matrix = np.array([
    [45000.0, 320000.0, 86.0],
    [120000.0, 210000.0, 72.0],
    [60000.0, 420000.0, 90.0],
    [180000.0, 150000.0, 68.0],
])
benefit_mask = [False, False, True]
weights = np.array([0.40, 0.30, 0.30])

saw = saw_scores(matrix, weights, benefit_mask)
topsis_result = topsis(matrix, weights, benefit_mask)
print("SAW scores:", np.round(saw, 3))
print("SAW ranks:", ranks(saw))
print("TOPSIS closeness:", np.round(topsis_result.closeness, 3))
print("TOPSIS ranks:", ranks(topsis_result.closeness))

pairwise = np.array([
    [1.0, 2.0, 4.0],
    [0.5, 1.0, 2.0],
    [0.25, 0.5, 1.0],
])
print("AHP weights:", np.round(ahp_weights(pairwise), 3))
print("Consistency:", consistency_report(pairwise, warn=False))
```

Command line (on the synthetic illustrative CSV in this repository):

```bash
tercih rank examples/data/programmes_illustrative.csv \
  --weights 0.25,0.20,0.10,0.25,0.10,0.10 \
  --method topsis \
  --cost success_rank_threshold,tuition,city_living_cost_index,distance_from_home_km
```

The CLI uses the standard-library `csv` module, ignores `#` comment lines, and
treats every criterion not named in `--cost` as a benefit criterion.

## Features

- **Normalisation** (`tercih.normalize`): min-max normalisation with explicit
  benefit/cost handling, and Euclidean vector normalisation.
- **Weighted sum** (`tercih.weighted_sum`): Simple Additive Weighting (SAW)
  scores, deterministic ordering, and competition ranks.
- **AHP** (`tercih.ahp`): pairwise comparison matrices to weights via the
  principal eigenvector (NumPy) or the row geometric-mean approximation;
  consistency index, Saaty's random index table for `n = 1..10`, consistency
  ratio, and a warning when `CR > 0.10`.
- **TOPSIS** (`tercih.topsis`): classical vector-normalised TOPSIS with ideal
  and anti-ideal solutions, distances, and closeness coefficients.
- **Sensitivity analysis** (`tercih.sensitivity`): one-at-a-time weight
  perturbation with proportional renormalisation of the other weights,
  rank-change tracking, and rank-reversal detection.
- **CLI**: `tercih rank data.csv --weights ... --method saw|topsis` with
  optional `--cost` and `--id-col`.
- **Illustrative case study**: eight fictional programmes, a ranking bar chart
  comparing SAW and TOPSIS, and a sensitivity heat map.

![Sensitivity heat map on synthetic illustrative data](docs/img/sensitivity_heatmap.png)

*Figure: TOPSIS rank under one-at-a-time weight changes of ±0.10 on the
synthetic case study. Lower rank is better; all data is fictional.*

## Method

**This toolkit is a decision aid, not a placement predictor.** It ranks
alternatives according to the criteria and weights you supply; it does not
estimate admission probabilities or predict placement outcomes.

### TOPSIS

For a decision matrix $x_{ij}$ with alternatives $i=1,\dots,m$ and criteria
$j=1,\dots,n$, vector normalisation and weighting give

$$
r_{ij} = \frac{x_{ij}}{\sqrt{\sum_{k=1}^{m} x_{kj}^2}},
\qquad v_{ij} = w_j r_{ij}, \qquad \sum_{j=1}^{n} w_j = 1.
$$

The ideal best $v_j^+$ and ideal worst $v_j^-$ depend on the criterion direction:

$$
v_j^+ =
\begin{cases}
\max_i v_{ij} & \text{benefit criterion} \\
\min_i v_{ij} & \text{cost criterion}
\end{cases},
\qquad
v_j^- =
\begin{cases}
\min_i v_{ij} & \text{benefit criterion} \\
\max_i v_{ij} & \text{cost criterion}
\end{cases}.
$$

Euclidean distances and the closeness coefficient are

$$
d_i^+ = \sqrt{\sum_{j=1}^{n} (v_{ij} - v_j^+)^2}, \qquad
d_i^- = \sqrt{\sum_{j=1}^{n} (v_{ij} - v_j^-)^2}, \qquad
C_i = \frac{d_i^-}{d_i^+ + d_i^-}.
$$

A higher $C_i \in [0, 1]$ means the alternative is closer to the ideal best and
farther from the ideal worst.

### AHP

A pairwise comparison matrix $A = (a_{ij})$ is positive and reciprocal, with
$a_{ii} = 1$ and $a_{ji} = 1/a_{ij}$. The principal eigenvector gives the
weights:

$$
A w = \lambda_{\max} w, \qquad \sum_{j=1}^{n} w_j = 1, \qquad w_j > 0.
$$

The row geometric-mean approximation is

$$
\tilde{w}_i = \left(\prod_{j=1}^{n} a_{ij}\right)^{1/n},
\qquad
w_i = \frac{\tilde{w}_i}{\sum_{k=1}^{n} \tilde{w}_k}.
$$

Consistency is summarised by

$$
CI = \frac{\lambda_{\max} - n}{n - 1}, \qquad CR = \frac{CI}{RI(n)},
$$

where $RI(n)$ is Saaty's random index (`0.00, 0.00, 0.58, 0.90, 1.12, 1.24,
1.32, 1.41, 1.45, 1.49` for $n = 1,\dots,10$). The library warns when
$CR > 0.10$.

### Sensitivity

One-at-a-time perturbation changes criterion $j$ by $\delta$ and rescales the
remaining weights proportionally so they still sum to 1:

$$
w_j' = w_j + \delta, \qquad
w_k' = w_k \frac{1 - w_j - \delta}{1 - w_j} \quad (k \ne j).
$$

The toolkit recomputes scores and ranks for each perturbation and reports rank
changes and pairwise rank reversals relative to the baseline.

## Assumptions & limitations

- **Weights are subjective inputs.** Different stakeholders can reasonably
  choose different weights and obtain different rankings.
- **Normalisation matters.** SAW uses min-max normalisation by default while
  TOPSIS uses vector normalisation; the two methods can disagree, and the
  comparison figure shows this transparently.
- **AHP consistency is a heuristic check.** `CR <= 0.10` is a common rule of
  thumb, not a guarantee that judgments are meaningful; the geometric-mean
  approximation is not identical to the eigenvector on inconsistent matrices.
- **Sensitivity is local and one-at-a-time.** It explores single-weight
  changes with proportional renormalisation and does not model simultaneous
  correlated changes or uncertainty in the decision matrix.
- **Rankings can reverse.** Weight changes can change the ordering of
  alternatives; that is a property of the methods, not an error.
- **No missing-data imputation.** Input matrices must be complete and numeric;
  the CLI skips non-numeric columns and requires weights matching the remaining
  numeric criteria.
- **The case study is synthetic.** The CSV and figures use eight fictional
  programmes at fictional universities ("Programme A–H", "University 1–4")
  purely to demonstrate the methods. No real institution, programme, tuition,
  or admission statistic is represented.
- **Not a placement predictor.** The tool supports structured comparison; it
  does not predict admission chances, scholarships, or labour-market outcomes.

## Project structure

```text
mcda-university-admissions/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md
│   │   └── feature_request.md
│   └── workflows/ci.yml
├── CHANGELOG.md
├── CITATION.cff
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── docs/
│   └── img/
│       ├── ranking_comparison.png
│       └── sensitivity_heatmap.png
├── examples/
│   ├── case_study.py
│   └── data/
│       └── programmes_illustrative.csv
├── pyproject.toml
├── src/
│   └── tercih/
│       ├── __init__.py
│       ├── _validation.py
│       ├── ahp.py
│       ├── cli.py
│       ├── normalize.py
│       ├── sensitivity.py
│       ├── topsis.py
│       └── weighted_sum.py
└── tests/
    ├── test_ahp.py
    ├── test_cli.py
    ├── test_normalize.py
    ├── test_sensitivity.py
    ├── test_topsis.py
    └── test_weighted_sum.py
```

## Related projects

- [strategic-program-planner](https://github.com/Kursat6155/strategic-program-planner): critical path, limited teams and Monte Carlo risk for programme schedules.
- [energy-supply-routes](https://github.com/Kursat6155/energy-supply-routes): where crude oil and LNG flows go when a maritime chokepoint closes.
- [robust-energy-design](https://github.com/Kursat6155/robust-energy-design): sizing a green hydrogen plant when costs and weather are uncertain.

All projects by topic: [topic explorer](https://kursat6155.github.io/strategos-portfolio/).

## Related simulations

- [Linear Transformations](https://eigenarium.com/en/sim/linear-transformations/): what an eigenvector is; AHP takes its weights from one.

[Eigenarium](https://eigenarium.com/en/) is my free, open collection of interactive science simulations.

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md), open
an issue using the templates, and run `ruff check .`, `pytest -q`, and
`python examples/case_study.py` before submitting a pull request.

## Citation

If you use this software, please cite it using the metadata in
[CITATION.cff](CITATION.cff):

```bibtex
@software{deniz2026tercih,
  author  = {Deniz, K{\"u}r{\c{s}}at},
  title   = {tercih: Open Multi-Criteria Decision-Support Toolkit for University Programme Choice},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/Kursat6155/mcda-university-admissions}
}
```

## Author

**Kürşat Deniz**

- GitHub: [https://github.com/Kursat6155](https://github.com/Kursat6155)
- Website: [https://kursatdeniz.me](https://kursatdeniz.me)
