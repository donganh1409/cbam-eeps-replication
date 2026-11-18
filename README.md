# Replication files — CBAM definitive regime and EU imports

Replication material for the manuscript "Carbon Border Adjustment and the Timing of Imports: Early Evidence from the Definitive Phase of the EU CBAM" (submitted to Environmental Economics and Policy Studies).

## Data
- `data/comext_extract_2026-10-24.csv` — Eurostat Comext DS-045409, EU27 imports (flow 1), monthly 2015-01 to 2026-08, 45 partners x 126 HS4/HS6 lines. `indicator` V = value in euros, Q = quantity in 100 kg. **All results in the paper use this extract.**
- `data/comext_refresh_2026-11-13_release.csv` — the same query re-extracted for 2026-01 to 2026-09 from the Comext release of 13 November 2026 (robustness check, Section 6.5).
- `data/pair_attributes_4815.csv` — the 4,815 partner-product pairs in the panel with CBAM coverage (Annex I of Regulation (EU) 2023/956), sector and control-group labels.
- `data/product_classification.csv`, `product_mapping_with_shares.csv`, `cbam_annex1.csv`, `bmg_2025_2620.csv` — product classification and default embedded-emission values (Implementing Regulation (EU) 2025/2620).
Eurostat data are public; see Eurostat's reuse terms.

## Code
- `code/fetch_comext.py` — downloads Comext data through the Eurostat dissemination API (`python3 fetch_comext.py 2026-01 2026-09 out.csv`).
- `code/build_panel.py` — builds the estimation panel (run from the repository root; reproduces the panel used in the paper exactly).
- `code/ppmlhdfe.py` — PPML with high-dimensional fixed effects and multiway clustering (validated against sklearn and row-replication checks, `results/ppml_validation.txt`).
- `code/p45_run_*.py`, `long_*.py`, `gt_run.py`, `ident_run.py`, `run_dose.py`, `sc_*.py`, `jed_*.py` — estimation scripts for the tables in the paper. `code/vintage_check.py` produces the vintage comparison in Section 6.5; `code/make_fig1.py` draws Fig. 1.
Note: the estimation scripts were run in a different directory layout and contain absolute paths (`/home/claude/...`) at the top; adjust these to your local paths and to the files built by `build_panel.py`.

## Results
`results/` contains the saved outputs of the runs reported in the paper.

## Vintage note
Comext values for recent months are provisional. Re-extracting 2026 from the 13 November 2026 release changes the main estimate from -15.8% to -16.1% (value, January-June) and gives -15.2% for January-September.
