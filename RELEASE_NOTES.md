# Release notes: v1.0.0 (CAISc 2026 camera-ready companion)

**Published at CAISc 2026 (archival).** 1st Conference For AI Scientists, Open-Ended Problems track. OpenReview: <https://openreview.net/forum?id=UmEr7Yr9mt>

## Contents
- Camera-ready paper (PDF and LaTeX source with the conference style file), unchanged from the camera-ready version.
- Training and audit code under `src/`, analysis scripts under `scripts/`, and the two probe sets under `data/` with attribution (CC BY 4.0 upstream).
- README, MIT LICENSE, DATA_LICENSE.md, CITATION.cff, .zenodo.json, llms.txt and SHA256SUMS.

## Changes since the previous public commit
- Replaced the March draft in `paper/` with the camera-ready source and PDF; figures now live in `paper/` and match the camera-ready.
- Added `scripts/` (deconcentration scores, format-forced decoding, bottleneck check, activation steering) and `data/` probe samples, which the paper says are distributed with the code.
- `src/scale_audit.py` now imports `configs` from `src/` (it previously pointed at a folder that is not in this repo). Docstring paths and device examples updated. No other code changes.
- README commands corrected to match the actual script flags; requirements pinned (`rho-eval==2.6.0`).
- README, citation and title now read "Not New Behavioral Knowledge", matching the published title.

Model checkpoints are not included.
