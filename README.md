# MyUncleVision

A reusable framework for **unsupervised anomaly discovery in images**: it cuts images into patches, puts the patch embeddings on a lattice, judges how rare each patch's appearance is at several prevalence scales, aggregates the score over the lattice, adds a second channel for anomalies of *arrangement* (ordinary embeddings in the wrong places, which no rarity score can see), and returns ranked, mapped, explained candidate regions with an audit trail.
It is the computer-vision sister of [MyUncle](https://github.com/sandlerleon/MyUncle) (Sandler, doi:[10.5281/zenodo.21223570](https://doi.org/10.5281/zenodo.21223570)): the order and entropy definitions of MyUncle's maintenance lattice are generalized to d dimensions and reused here, and MyUncle is vendored **unmodified**.
Whole-slide histopathology is the first application; nothing in the code is specific to any challenge, data set or tissue, and the same pipeline runs on any collection of images (SVS/TIFF/PNG/JPEG) with your own embedding model if you want one.

Leon Sandler, Independent Researcher, sandler.leon@gmail.com, ORCID 0009-0007-4584-808X. MIT license (code); MyUncle is vendored under its own MIT license.
Archived on Zenodo (all versions): software [10.5281/zenodo.24066260](https://doi.org/10.5281/zenodo.24066260), manuscript [10.5281/zenodo.24066256](https://doi.org/10.5281/zenodo.24066256).

## Latest results (v2.0.1): detectability limits and calibrated multichannel fusion

Study for *Data Mining and Knowledge Discovery* (manuscript in `docs/dmkd/`, modules `dmkd_theory`, `dmkd_e1`, `dmkd_core`, `dmkd_gen`, `dmkd_synth`, `dmkd_loco_extract`, `dmkd_loco`). Two prospectively frozen tests (git tags `dmkd-freeze-1`, `dmkd-freeze-2`; freeze files `results/dmkd_frozen.json`, `results/dmkd_loco_frozen.json`).

| Result | Value |
|---|---|
| Contextual detectability law: AUROC of the neighbourhood contrast for rearranged sites = F_{d,d}(v_a/v_n), from the normal covariance alone (Theorem 1) | 66 simulated conditions (lattices, random geometric and kNN graphs): mean abs. error **0.004**, max 0.016 |
| Rearrangements invisible in white and in very smooth backgrounds (non-monotone in correlation length) | d = 16: AUROC 0.50 (white), 1.00 (length 1.5), 0.54 (length 12) |
| New orientation channel (Di Zenzo structure tensor vs. its surrounding annulus) on rotated patches, frozen test, against label-free predictions frozen beforehand | G3 **0.96** (pred. 0.995), G4 0.60 (pred. 0.61: isotropic background, nothing can detect), G5 0.92 (pred. 0.98) |
| DACF (F, C, O channels, reference-calibrated, min-p) vs. the earlier study's rule max(IF, Shekhar), pooled worst-type AP | **0.33 vs 0.18** (+0.15 [+0.12, +0.17]) |
| Same fusion with global instead of context-conditional calibration (declared criterion S4 **failed**) | 0.42: conditioning hurt on stationary backgrounds, helped on heterogeneous G2 |
| False-alarm rate of the dependence-aware alarm at nominal 0.01 | 0.007 to 0.020 on held-out anomaly-free lattices |
| MVTec LOCO AD, DINOv2 ViT-S/14, no training: mean worst-type (logical, structural) image AUROC | DACF **0.745** vs PatchCore-like 0.644 (+0.10 [+0.06, +0.13]); structural AUROC lower (0.79 vs 0.84); image alarms too liberal in 3 of 5 categories; far below trained state of the art |

**v2.0.1 (post hoc, after both freezes; `dmkd_posthoc`):** (1) unequal graph degrees bias the raw contrast (white field, k = 3 vs 12: AUROC 0.58, predicted 0.58); the degree-normalised contrast S/(1 + sum w^2) stays at chance (0.49); (2) MVTec LOCO AD with the SAME four channels (F, P, C, G): every fusion rule reaches 0.727 to 0.739 worst-type AUROC vs 0.745 for DACF, so the real-data gain comes from the channel set, not the fusion rule; (3) the detectability law transfers approximately to DINOv2 embeddings: controlled rearrangements of validation images predicted from training images within 0.045 (mean 0.022), effective dimension 6 to 18. The theory section was also corrected (degree-matched limits and exchangeability, product assumption of the complementarity bound without an equality claim, orientation theorem split into impossibility / exact prediction under stated assumptions / approximate corollary with tie correction, d_eff as a moment-matched approximation).

Reproduce: `python -m myuncle_vision.dmkd_e1`, `python -m myuncle_vision.dmkd_synth dev|freeze|test|e2|e4|e6|e8`, `python -m myuncle_vision.dmkd_loco_extract <loco_root> <cache>` then `python -m myuncle_vision.dmkd_loco check|freeze|test` (MVTec LOCO AD is CC BY-NC-SA 4.0 and is not redistributed; download it from MVTec).

## Earlier results (v1.0.0, simulated evidence)

**Rarity and local order are two complementary label-free channels** ([docs/TWO_CHANNEL.md](docs/TWO_CHANNEL.md); letter in `docs/prl/`):

| Independent test (15 scenarios; one evaluation, rule chosen on development data) | Result |
|---|---|
| Rarity on regions of *rearranged* embeddings (average precision; prevalence 0.06 to 0.07) | **0.06**, which is chance |
| Directional local disorder (channel B; minimum of MyUncle's local disorder over the four quadrants of a site) on the same regions | **0.86** |
| Lower-tail score F = 0.5 mean AP + 0.5 min AP, rarity with similarity-weighted aggregation (channel A) | 0.20 |
| The same with a label-free tail index choosing the channel per cohort (`--aggregation two_channel`) | **0.36** (paired 95% interval of the gain **+0.10 to +0.25**) |
| Ten scenarios with feature anomalies only (mean AP, channel A against the fused detector) | 0.47 against 0.47: nothing lost |

Earlier findings that led here (ten independent test scenarios, paired bootstrap intervals): a fixed 3 x 3 smoothing window can destroy scattered and bar-shaped anomalies (F 0.11 against 0.23 without smoothing); a contrast-survival model explains why (a fixed window keeps only the interior of an anomaly; Spearman 0.82 between predicted and measured AP over 60 cohorts); aggregation weighted by embedding similarity restored the signal (F 0.32). Gates on local order and on the von Mises-Fisher information, a nucleation-and-growth rule and a GaaR configuration search (not better than random search; gain +0.08, interval including zero) did **not** help and are reported as negatives.

> **Honest limits.** (1) **All evidence is simulated**, from generators written by the author (images that are not tissue, MyUncle lattices, a controlled generator); the method has **not been run on real data**, and a permutation is an idealized arrangement anomaly. (2) A cohort that contains both kinds of anomaly needs **both maps** (`channel_A`, `channel_B`): the automatic choice is per cohort and misses the other kind. (3) The plain distance of a site to its neighbours detects rearranged regions equally well (0.86); the directional form matters because it ignores walls between ordered domains, which is what makes the channel choice work. (4) A first fusion attempt failed on the test scenarios (`results/og_geometry_first_attempt.json`), so 13 of the 15 test scenarios had been used once before the final rule was designed. (5) Similarity-weighted filtering is an established edge-preserving filter, not claimed as new, and it lowered the AP of scattered outliers in a smooth background. (6) The default `--aggregation` stays `mean` (the earlier frozen setting) so that old results stay reproducible; `two_channel` is the recommended setting for new data. Everything the tool outputs about real data is a candidate for expert review, not a finding. Compare encoders, scorers and aggregations on your data before trusting a ranking.
> Earlier status (v0.2): the framework runs end to end on SVS and plain images, is covered by automated tests (31 now) and was built and run in Docker; the first synthetic cohorts showed that the frozen score was the best method on the held-out cohort with DINOv2 and a poor one with handcrafted features, and that a smoothed Mahalanobis baseline scored higher on the development cohort (`results/frozen_settings.json`, `results/bench_*.json`).

## Quick start

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m myuncle_vision demo                                    # four small synthetic slides, about 20 seconds with the handcrafted encoder: findings, heat maps, masks
python -m myuncle_vision run --input images/ --output out/       # your images (recursive); DINOv2 by default when torch/timm are installed
python -m myuncle_vision run --input images/ --output out/ --aggregation two_channel   # recommended: rarity or directional local order, chosen per cohort
```

Docker (no manual step; DINOv2 weights are baked into the image):
```
docker build -t myuncle-vision .
docker run --rm -v /path/to/images:/input:ro -v /path/to/results:/output myuncle-vision
```

From Python (any image collection):
```python
import myuncle_vision as muv
res = muv.discover_images("images/", "out/", encoder="auto", mpp=0.5, patch_px=224, q=0.02)     # a directory
res = muv.discover_arrays([img1, img2, img3], "out/")                                           # uint8 RGB numpy arrays
enc = muv.CallableEncoder(my_function, dim=768, name="my-model")                                # your own embedding model
res = muv.discover_images("images/", "out/", encoder=enc)
```
Your own encoder on the command line: `--encoder-module path/to/file.py:function --encoder-dim 768` (see `examples/custom_encoder.py`). More in [docs/USAGE.md](docs/USAGE.md).
**Invoke it like MyUncle:** "use MyUncleVision to find unusual regions in these images" (point an assistant at this repository and at `docs/USAGE.md`).

## What it does

1. **Lattice.** Each image is cut into non-overlapping patches (default 224 px at 0.5 µm/px, set `--mpp` and `--patch-px` for your resolution); the patch grid is the lattice. Patches that fail QC (out of focus, pen ink, folds/debris, glass) are excluded everywhere (heuristics: tune them for new data).
2. **Embeddings** of every patch (DINOv2 ViT-S/14, a handcrafted colour/texture encoder, or your own), centred, reduced by a cohort PCA (16 components) and normalized to the unit sphere.
3. **Novelty score** (frozen default): appearance rarity, the mean distance to the nearest patches of a reference sample of the cohort, judged at five prevalence scales (0.5 to 10% of the reference set, highest rank), then aggregated over the lattice: `--aggregation mean` (3 x 3 window, the earlier frozen default), `simw` (weights from the similarity of neighbouring embeddings) or `two_channel` (adds the directional local disorder as channel B for anomalies of arrangement and chooses the channel per cohort with a label-free tail index; both maps are written as `channel_A` and `channel_B`). `--scorer mahalanobis` is an alternative.
4. **Order and entropy (MyUncle).** Local disorder `D = 1 - ||mean of the neighbours' unit embeddings||` is MyUncle's `MC.local_disorder` in any dimension; the von Mises-Fisher entropy of the neighbourhood and `H_chi = S_uniform - S_vmf` generalize MyUncle's order-entropy bridge from d = 2 (tests compare with the unmodified core). State-wise disorder and the rarity of contacts between states are computed as diagnostics and can be added with `--weights`.
5. **Discovery.** Top-scoring patches form connected regions; regions are clustered across images into candidate states, ranked by novelty, recurrence and reproducibility under two disjoint halves of the reference set.
6. **Explanations and maps.** Plain-language, number-only explanations per finding; heat maps, masks, per-patch scores.
7. **Exploratory scenarios** (opt-in `--scenarios`): a modelling analogy that maps the lattice onto MyUncle's simulation; not validated, not evidence about any process.

## Adapting it to a new project

Choose the patch size and resolution (`--patch-px`, `--mpp`); decide whether the default QC heuristics (blur, pen, dark, glass) make sense for your images; pick an embedding model (`--encoder`, `--encoder-module`); set the rarity scales deliberately (`--rarity`, the multi-scale default covers 0.5 to 10%);
decide the top fraction that counts as a candidate (`--q`); and run the baselines of the paper on your data before trusting the ranking (`myuncle_vision/bench.py`: Isolation Forest, LOF, kNN and Mahalanobis, raw and lattice-smoothed). Validate on your own labelled or expert-reviewed examples; the synthetic results here do not transfer automatically.

## Bridge to MyUncle

`myuncle_vision/bridge.py` connects the two repositories in both directions ([docs/BRIDGE.md](docs/BRIDGE.md)): simulate any MyUncle preset and analyse its lattice states with MyUncleVision's order maps and label-free novelty (`python -m myuncle_vision bridge`), check numerically that the two implementations agree (`verify_bridge`), or turn an analysed lattice of embeddings into the initial state of a MyUncle Monte Carlo (`slide_to_myuncle`, exploratory). MyUncle stays unmodified.

## Configuration search with GaaR

`myuncle_vision/gaar_opt.py` uses [GaaR](https://github.com/sandlerleon/GaaR) (vendored unmodified) to select a configuration of the score (smoothing type and window, axis weights, PCA dimension, largest rarity scale) on labeled development scenarios and tests the champions on fresh scenarios; see [docs/GAAR.md](docs/GAAR.md). It is supervised selection, not label-free adaptation; in the reported fresh test the gain of the selected configuration was not distinguishable from zero (paired 95% interval) and a random-search champion also beat the default, so any gain belongs to the configuration, not to the search algorithm. A controlled study on an independent generator (`myuncle_vision/morphology.py`) found that lattice smoothing hurt at every anomaly size, least for compact anomalies. The smoothing options (`smooth_type`, `smooth_window`) are available in `Config`; the defaults are unchanged.

## Two label-free channels: rarity and local order

A rarity score sees what is at a site, not how the sites are arranged. `myuncle_vision/two_channel.py` adds a second channel, the **directional local disorder** (the minimum of MyUncle's local disorder over the four quadrants of a site), and a label-free tail index that chooses the channel per cohort (`--aggregation two_channel`; [docs/TWO_CHANNEL.md](docs/TWO_CHANNEL.md)). On fifteen independent test scenarios (simulated): regions in which the same embeddings are rearranged are invisible to rarity (average precision 0.06, the prevalence) and found by the order channel (0.86); the fused detector raised the lower-tail average precision from 0.20 to 0.36 (paired 95% interval of the gain +0.10 to +0.25) without loss on the scenarios that contain only feature anomalies. Limits: a cohort with both kinds of anomaly needs both maps, and the simple distance of a site to its neighbors detects rearranged regions equally well (the directional form matters for the choice of the channel, because it ignores walls between ordered domains). Protocol: `myuncle_vision/tc_study.py`, results `results/two_channel*.json`.

## Spatial aggregation of anomaly scores

A fixed smoothing window can destroy an anomaly signal (scattered and bar-shaped anomalies); aggregation weighted by embedding similarity (an established edge-preserving filter, with a label-free scale) preserved it on independent test scenarios, while gates on local order and on the von Mises-Fisher information did not beat ordinary similarity. Rules: `myuncle_vision/gating.py`; protocol and search: `og_study.py`; independent generator: `morphology.py`; details and reproduction: [docs/AGGREGATION.md](docs/AGGREGATION.md).

## Models and files

| File | Function | Trained? |
|---|---|---|
| timm `vit_small_patch14_dinov2.lvd142m` (DINOv2 ViT-S/14, Oquab et al. 2023) | patch embeddings (384-d) | pretrained on natural images, not fine-tuned |
| `myuncle_vision/encoder.py::HandcraftedEncoder` | deterministic colour/stain/orientation/texture features (64-d); offline fallback and tests | no model file |
| your own function via `CallableEncoder` / `--encoder-module` | any embedding | yours |
| `third_party/gaar/GaaR_core.py` (GaaR, unmodified, SHA-256 in `GaaR_core.sha256`) | evolutionary configuration search (`gaar_opt.py`) | no |
| `third_party/myuncle/MyUncle_core.py` (MyUncle, unmodified, SHA-256 in `MyUncle_core.sha256`) | reference order-entropy definitions, bistability, kinetic Monte Carlo (scenarios) | no |
| `myuncle_vision/cohort.py` (PCA, k-means, nearest-neighbour reference fitted **at run time** on the input) | cohort space, prototype states, novelty axes | fitted per run; nothing is stored between runs |

## Outputs (`--output DIR`)

| Path | Content |
|---|---|
| `findings.json`, `findings.csv` | numbered candidate states F1..Fk: type, images, patches, area, axes, recurrence, reproducibility, score, explanation, region coordinates (level-0 pixels) |
| `slides/<image>/annotations.json` | region boxes per finding in the coordinates of the source image |
| `slides/<image>/patch_scores.csv` | per patch: grid position, coordinates, QC result, state, novelty and its axes, D, H_chi, state entropy, transition rarity, candidate flag |
| `slides/<image>/novelty_mask.png`, `novelty_map.npy`, `heatmaps.png` | binary candidate mask, novelty lattice, four-panel heat-map figure |
| `slides/<image>/progression_scenarios.json` | only with `--scenarios`: exploratory, labelled as such |
| `summary_statistics.csv` | per image: patches, artifacts, candidates, order against a spatial-shuffle null, D, H_chi |
| `images_used.csv` | every input image and how it was used (provenance statement via `--data-source`), size, optional SHA-256, resolution, patch counts, status |
| `run_manifest.json` | versions, configuration, encoder and model files, MyUncle core hash and `unmodified` flag, seeds, runtime, device |

## Evaluation (synthetic, reproducible)

The two-channel study (`python -m myuncle_vision.tc_study cache dev|test`, then `dev`, `test`; 15 development and 15 independent test scenarios) and the aggregation study (`og_study.py`) are described in [docs/TWO_CHANNEL.md](docs/TWO_CHANNEL.md) and [docs/AGGREGATION.md](docs/AGGREGATION.md); their results are in `results/two_channel*.json` and `results/og_*.json`. The original cohort benchmark:

`myuncle_vision/bench.py` builds two synthetic cohorts (development: 8 slides; held-out: 16 slides with three anomaly types never used in development, about 1% prevalence, stain and scanner shifts), computes every ablation and baseline for DINOv2 and the handcrafted encoder, and a robustness suite;
settings were frozen in `results/frozen_settings.json` before the held-out cohort existed. `python docs/build/build_documents.py` turns the results into the manuscript (its asserts stop the build if a sentence stops being true). `python tests/test_all.py` runs the automated checks.
The original v0.1 checks (`validate-synthetic`, `rarity-sweep`) are kept as development history. A second testbed on lattices simulated with MyUncle (`python -m myuncle_vision.bridge_bench`, results in `results/bridge_bench_*.json`) uses the same frozen settings and baselines; see [docs/BRIDGE.md](docs/BRIDGE.md).

## Compute

DINOv2 ViT-S/14 on one CPU core processes roughly 15-30 patches per second; use a GPU for large collections (`--max-patches N` bounds the work per image; the per-image embedding cache in `<output>/cache` makes runs resumable). Docker build: `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121` and `--gpus all` for CUDA.

## Applications

* [docs/herox/](docs/herox/): the NIDDK/HeroX Kidney AI Discovery Challenge (KPMP kidney whole-slide images): submission pack draft and run guide. That application is one use of this framework, not its scope.
* Papers: `docs/prl/` (letter "Rarity and local order: two complementary label-free channels for anomaly detection on lattices of embeddings", prepared for Pattern Recognition Letters, Elsevier: LaTeX source, PDF, highlights, cover letter; under editorial processing), `docs/MyUncleVision_Manuscript_ChemRxiv.*` (longer statistical-mechanics framing, prepared for ChemRxiv; not yet posted) and `docs/MyUncleVision_Manuscript_PRL.*` (first, histopathology-framed version, superseded).

## Reproducibility and provenance

Seeds are fixed (`--seed`). The vendored MyUncle core is byte-identical to `github.com/sandlerleon/MyUncle` commit `48409f9`; the tests fail if it changes. A generative AI assistant (Claude, Anthropic) helped write the code, tests, evaluation and documentation; the author reviewed and takes responsibility for them.

## Cite

See `CITATION.cff`. Pretrained model: Oquab et al., *DINOv2: Learning robust visual features without supervision*, TMLR (2024), arXiv:2304.07193.
