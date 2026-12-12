# Explainability example: degree-3 MMPO2 on Real Estate Valuation

This folder contains a self-contained explainability example for the
masking MPO (MMPO2) model.

## What it does

`realstate_mmpo2_polynomial.py`:

1. Loads the six-feature UCI Real Estate Valuation dataset (id 477).
2. Trains a degree-3 `MMPO2` (`L = 3`) on standardised inputs.
3. Extracts the exact polynomial represented by the trained tensor network by
   contracting the network with the physical legs left open.
4. Prunes the polynomial by greedy backward elimination with the coefficients
   held fixed: at each step it removes the term whose deletion increases the
   fit-split SSE the least.
5. Writes the full and pruned polynomials, the retained coefficients, the
   plots, and a compiled `preview.pdf`.

No coefficient is ever refit.

## Run

From the repository root:

```bash
nix develop --command bash -lc \
  '.venv/bin/python paper_scripts/explainability_example/realstate_mmpo2_polynomial.py'
```

The script uses the local cached dataset `realstate_uci477.csv`, so it also
works offline. Useful options:

```bash
# keep 8 terms per LaTeX line instead of 6
... --terms-per-line 8

# prune to a different fit-R^2 floor
... --r2-floor 0.60
```

The script imports the repository's `model/` package, so run it from the
repository root (or with the repository root on `PYTHONPATH`).

## Current result

| Model | Coefficients | Fit R² | Test R² |
|---|---:|---:|---:|
| Full polynomial | 84 | 0.739 | 0.729 |
| Backward, fit R² ≥ 0.65 | 48 | 0.655 | 0.692 |
| Backward, fit R² ≥ 0.60 | 45 | 0.622 | 0.649 |

## Files

### Document

- `preview.tex` / `preview.pdf` — structured document: intro, polynomials,
  plots, tables. The full coefficient table is commented out in `preview.tex`.
- `polynomial.tex` — full polynomial, split into constant/linear/quadratic/
  cubic parts.
- `polynomial_pruned.tex` — backward-eliminated polynomial.
- `figures.tex` — three figure environments with captions.
- `features.tex` — feature/standardisation table.
- `pruned_coefficients.tex` — retained coefficients.
- `coefficients.tex` — full coefficient table (not included in `preview.tex`).

### Plots

- `realstate_mmpo2_slices.pdf` / `.png` — full polynomial one-feature slices.
- `realstate_mmpo2_slices_pruned.pdf` / `.png` — full vs pruned slices.
- `backward_elimination.pdf` / `.png` — fit/test R² along the elimination path.
- `leading_terms.pdf` / `.png` — R² at 0, 10, 20, … retained coefficients with
  the retained fraction on the x-axis. Generated but not included in
  `preview.tex`.

### Data

- `backward_elimination.csv` — every removal step and the resulting R².
- `r2_decades.csv` — R² at 0, 10, 20, …, 83 non-constant coefficients.
- `coefficients.csv` — all monomial coefficients.
- `pruned_coefficients.csv` — retained monomial coefficients.
- `summary.json` — metrics, theory check, pruning summary, output paths.
- `realstate_uci477.csv` — cached dataset.
