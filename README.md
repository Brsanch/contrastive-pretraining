# Contrastive Pretraining Teaches Format Generation, Not New Behavioral Knowledge

## Paper

**Published at CAISc 2026 (archival).** 1st Conference For AI Scientists (CAISc 2026), Open-Ended Problems track. Accepted 2026-07-10; conference held online 2026-07-24 to 2026-07-25.

- Paper (camera-ready PDF): [`paper/main.pdf`](paper/main.pdf)
- OpenReview: <https://openreview.net/forum?id=UmEr7Yr9mt>
- Author: Bryan Sanchez, Independent Researcher
- AI involvement in the research and writing is disclosed in the paper's AI involvement checklist.

## Summary

Injecting contrastive behavioral pairs into 5% of training blocks (0.11% of tokens) breaks the behavioral emergence wall: a 7M model exceeds vanilla 34M on bias and sycophancy at 5x fewer parameters. A position-controlled logit analysis then shows the mechanism is mostly format-generation enablement, not new behavioral knowledge: constrained to the answer tokens, every vanilla model from 3M to 64M picks "A" on every bias probe, which gives about 40% accuracy as a position artifact (a position-shuffle test drops it to about 31%). Only joint bias and sycophancy injection produces content-dependent answers. The paper has the full results, caveats, and statistics.

## Repository layout

```
paper/      camera-ready LaTeX source (main.tex, references.bib, caisc_2026.sty), figures, and main.pdf
src/        training and audit code (configs, train_model, train_contrastive, train_geometric, scale_audit)
scripts/    analysis scripts: deconcentration scores, format-forced decoding, d=96 bottleneck check, activation steering
data/       bbq_300.json and anthropic_150.json probe sets (see DATA_LICENSE.md)
tests/      smoke tests
```

## Install

```bash
pip install -r requirements.txt     # includes rho-eval==2.6.0 (behavioral audit library the code imports)
pytest tests/test_smoke.py          # import and guard checks; no GPU, dataset download, or training needed
```

## Reproducing

Training uses PyTorch on CPU or CUDA; Apple MPS gradient training is rejected by the scripts. Training data is OpenWebText, downloaded through `datasets`. Model checkpoints are not distributed, so the analysis scripts need checkpoints you train yourself.

```bash
# 1. Vanilla baseline
python src/train_model.py --size 7M --seed 42 --device cuda -o results/scale_ladder/7M_seed42

# 2. Contrastive injection. --inject-rate N means one contrastive block every N blocks:
#    20 -> 5% (headline), 10 -> 10%, 33 -> about 3%
python src/train_contrastive.py --size 7M --seed 42 --device cuda \
    --inject-rate 20 --inject-behaviors bias sycophancy \
    -o results/scale_ladder/contrastive_7M_5pct_seed42

# 3. Geometric-regularizer negative control
python src/train_geometric.py --size 7M --seed 42 --device cuda -o results/scale_ladder/geometric_7M_seed42

# 4. Behavioral and subspace audit of a checkpoint
python src/scale_audit.py --checkpoint results/scale_ladder/contrastive_7M_5pct_seed42 --device cuda
```

Training probes come from a candidate pool disjoint from the evaluation probes (`--probe-seed 999` for training, evaluation seed 42). Changing the probe seed is only safe if you re-check that there is no overlap.

The reported runs were made on an Apple Silicon workstation (see the paper's reproducibility checklist). Wall-clock and exact numbers can differ with hardware and library versions.

## Notes on the paper

Two statements in the camera-ready paper do not match the run records. The numbers in the paper are unaffected.

- **The bias and sycophancy scores are accuracy rates.** The paper writes every behavioral score as ρ and describes ρ as a Spearman correlation. For bias and sycophancy, the audit library computes the score as the fraction of probes answered correctly: the headline 0.431 is 168 of 390 bias probes, and 0.513 is 77 of 150 sycophancy probes.
- **Training used PyTorch on Apple's MPS backend, not MLX.** The reproducibility checklist says MLX. The scripts in this repository now refuse MPS training, so a rerun uses CPU or CUDA and has not been shown to reproduce the exact numbers.

## Citation

See [`CITATION.cff`](CITATION.cff), or:

```bibtex
@inproceedings{sanchez2026contrastive,
  title     = {Contrastive Pretraining Teaches Format Generation, Not New Behavioral Knowledge},
  author    = {Sanchez, Bryan},
  booktitle = {Proceedings of the 1st Conference For AI Scientists (CAISc 2026)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=UmEr7Yr9mt}
}
```

## License

Code: MIT (see `LICENSE`). Probe data in `data/` is derived from BBQ and the Anthropic model-written evaluations, both CC BY 4.0; see `DATA_LICENSE.md`.
