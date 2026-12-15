# Changelog

## [0.1.0] - 2026-12-15

### Added

- Min-max (benefit/cost aware) and vector normalisation helpers.
- Simple Additive Weighting (SAW) scoring and ranking utilities.
- AHP pairwise-comparison weighting via principal eigenvector and geometric-mean
  approximation, with consistency index, Saaty random index table (n=1..10),
  consistency ratio, and warnings when CR > 0.10.
- Classical TOPSIS with closeness coefficients and ideal/anti-ideal solutions.
- One-at-a-time weight-perturbation sensitivity analysis, rank-change reporting,
  and rank-reversal detection.
- `tercih rank` CLI using the standard-library `csv` module.
- Illustrative, clearly labelled synthetic university-programme case study with
  ranking comparison and sensitivity heat-map figures.
