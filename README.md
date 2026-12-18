# Odin's Eye, Phase 1: Measuring Dense Crowds

**Multi-object tracking and crowd-state estimation from a single fixed camera.**
CS 5330 Pattern Recognition and Computer Vision (PRCV), final project · Northeastern University, Khoury College · Advisor: Dr. Akram Bayat

Team: **Taha Oğuzhan Uçar** (lead) · **Jinsha Lu** · **Shourya Kumar Srivastava**

| | |
|---|---|
| Code | this repository, branch `main`; the code that produced the reported results is tagged [`v1.0-phase1`](https://github.com/ozi14/Odin-s-Eye/releases/tag/v1.0-phase1) |
| Detector weights + official detections | [GitHub Release `v1.0-phase1`](https://github.com/ozi14/Odin-s-Eye/releases/tag/v1.0-phase1) |
| Detector training data | [Google Drive: `datasets/`](https://drive.google.com/drive/folders/1oPijfK5Jo5GJiMRCebIm_CFVfWLz_fJG?usp=drive_link) |
| Evaluation data (MOT20) | official site: <https://motchallenge.net/data/MOT20/> (not redistributed) |
| Results | [`docs/results/`](docs/results/) · design decisions: [`docs/decisions/`](docs/decisions/) |

---

## Contents

1. [Purpose and problem statement](#1-purpose-and-problem-statement)
2. [Objectives and research questions](#2-objectives-and-research-questions)
3. [System overview](#3-system-overview)
4. [Setup: environment and dependencies](#4-setup-environment-and-dependencies)
5. [Datasets](#5-datasets)
6. [Reproducing the results](#6-reproducing-the-results)
7. [Modules and scripts](#7-modules-and-scripts)
8. [Testing and validation](#8-testing-and-validation)
9. [Results](#9-results)
10. [Discussion: strengths, limitations, improvements](#10-discussion-strengths-limitations-improvements)
11. [Outcomes vs. original objectives](#11-outcomes-vs-original-objectives)
12. [Changes since Phase 2](#12-changes-since-phase-2)
13. [Known issues and special considerations](#13-known-issues-and-special-considerations)
14. [Version control and team contributions](#14-version-control-and-team-contributions)
15. [References](#15-references)

---

## 1. Purpose and problem statement

Crowd-safety work (venues, transit stations, events) needs *measurements* of a crowd: how many
people are in each part of the scene, how dense it is, which way and how fast people move, and where
flows meet. A camera sees all of this, but turning video into reliable numbers is hardest exactly
where it matters most: in dense crowds people occlude each other, detectors miss them, and trackers
lose or swap identities.

Odin's Eye Phase 1 builds and evaluates this measurement layer. It detects and tracks every person in
dense-crowd video from one fixed camera, converts the tracks into a per-second, per-cell **crowd
state** (count, density, flow, speed spread, divergence, curl, direction entropy, counter-flow,
stationary share, births/deaths), and scores both stages against ground truth on MOT20, the densest
public multi-object tracking benchmark (up to ~220 people per frame).

Scope: offline video only; no face recognition, no identification of individuals, no matching of
people across videos. The previous system (v3: ByteTrack + DINOv2 + Qwen3-VL) is archived on the
`v3` branch / `v3.0` tag. Later project phases (narration, incident triage) are outside this course project.

## 2. Objectives and research questions

**Research questions**
- **Q1** How does the accuracy of modern trackers change as crowd density increases?
- **Q2** How accurately can crowd state be measured from predicted tracks, compared with ground-truth tracks?
- **Q3** Where and why do tracking and measurement fail?

**Objectives**
1. A validated evaluation path: every tracking number comes from TrackEval through a wrapper that is
   checked against the original TrackEval and against known-answer perturbations (E0).
2. One shared detector run, then several trackers on the *same* detections, so tracker differences are
   not detector differences (Steps 3–4).
3. A fair tracker comparison by frame density and by local (per-cell) density (E1).
4. A crowd-state encoder (M2) and a direct comparison of crowd state from predicted vs. GT tracks (E2).
5. Reproducibility: frozen data formats, Hydra configs, one run record per experiment (config, git
   hash, environment, input hashes), and committed result tables.

## 3. System overview

```
MOT20 video ─► M1 Perception ─────────────────────────► M2 Crowd state ───────────► crowd_state-1.0
               YOLO26m detector → detections-1.0         16×16 grid, 1-s windows,      crowd_global-1.0
               BoxMOT tracker   → tracks-1.0             12 features per cell
                       │                                          │
                       ▼                                          ▼
               E1: TrackEval (HOTA, IDF1, ...)            E2: predicted vs GT crowd state
               overall + by frame / local density         by density, + perfect-detector check
               (E0 validates the evaluator first)
```

| Step | What | Output | Status |
|---|---|---|---|
| 0 | Repo, environment, frozen `tracks-1.0` format (ADR-001) | layout, schemas | ✅ |
| 1 | Data I/O | MOT20 GT → `gt_tracks-1.0` Parquet, streaming frame reader | ✅ |
| 2 | **E0** evaluator validation (ADR-002) | 92/92 checks, matches the original TrackEval | ✅ |
| 3 | Detection (ADR-003) | `detections-1.0`, 1,118,752 boxes on 8,931 frames | ✅ |
| 4 | Tracking (ADR-004) | ByteTrack, OC-SORT, BoT-SORT × 2 settings profiles → `tracks-1.0` | ✅ |
| 5 | **E1** tracker comparison by density (ADR-005) | HOTA / IDF1 / IDSW tables | ✅ |
| 6 | M2 crowd state (ADR-006) | `crowd_state-1.0` from GT + 6 tracker runs, G = 16 and 8 | ✅ |
| 7 | **E2** crowd-state accuracy + perfect-detector check | error tables by density | ✅ |
| 8 | Visualization tool | track / density / flow overlay videos | ✅ tool (open items in [Section 13](#13-known-issues-and-special-considerations)) |
| 9 | **Q3** failure analysis | FN causes, ID-switch types, example frames | ✅ |

## 4. Setup: environment and dependencies

**Requirements:** macOS or Linux, [uv](https://docs.astral.sh/uv/) (installs Python 3.12), git, and
about 6 GB of free disk for MOT20. A GPU is **not** needed to reproduce the results if you use the
released detections (Section 6.2, path A). Detection itself runs on Apple MPS, CUDA or CPU.

```bash
git clone https://github.com/ozi14/Odin-s-Eye.git odins-eye && cd odins-eye
curl -LsSf https://astral.sh/uv/install.sh | sh   # once, if uv is missing
uv python install 3.12
uv sync --locked            # creates .venv exactly from uv.lock
source .venv/bin/activate
pytest                      # 129 tests; the 4 integration tests skip if MOT20 is missing
```

**Dependencies** (declared in `pyproject.toml`, resolved exactly in `uv.lock`):

| Package | Version | Used for |
|---|---|---|
| torch / torchvision | 2.14.1 / 0.29.1 (Linux: CUDA 12.6 build) | detector inference |
| ultralytics | ≥ 8.4 (lock: 8.4.216) | YOLO26m detector |
| boxmot | ≥ 26.0 (lock: 26.0.0) | ByteTrack, OC-SORT, BoT-SORT |
| trackeval | 1.3.0 (maintained PyPI fork, NumPy 2 safe) | HOTA / CLEAR / Identity metrics |
| numpy, scipy, pandas, pyarrow, duckdb | see lock | arrays, Hungarian matching, Parquet tables |
| hydra-core, pydantic | see lock | run configs, schemas |
| opencv-python, matplotlib, tqdm | see lock | frame I/O, visualization |
| pytest, ruff, pre-commit (dev group) | see lock | tests, lint, commit hooks |

Add a dependency only with `uv add <pkg>` (never `pip install` into `.venv`). On an HPC cluster, run
`uv sync` inside a compute-node job ([`slurm/README.md`](slurm/README.md)).

## 5. Datasets

### 5.1 Evaluation data: MOT20 (required)

MOT20 (Dendorfer et al., 2020) is the evaluation set for every result in this repository. We use the
four **training** sequences, the only ones with public ground truth:

| Sequence | Frames | Resolution | fps | Scored GT pedestrians / frame |
|---|---|---|---|---|
| MOT20-01 | 429 | 1920×1080 | 25 | 46.3 |
| MOT20-02 | 2,782 | 1920×1080 | 25 | 55.6 |
| MOT20-03 | 2,405 | 1173×880 | 25 | 130.4 |
| MOT20-05 | 3,315 | 1654×1080 | 25 | 195.0 |

Download `MOT20.zip` from <https://motchallenge.net/data/MOT20/> (license CC BY-NC-SA 3.0, so it is not
redistributed here) and unpack it so that the tree is:

```
data/raw/MOT20/train/MOT20-0X/{img1/, gt/gt.txt, det/, seqinfo.ini}
```

`img1/` holds the JPEG frames, `gt/gt.txt` one line per box (frame, id, x, y, w, h, consider flag,
class, visibility) and `seqinfo.ini` the fps, size and length. MOT20 was **never** used to train or
tune the detector or the trackers.

### 5.2 Detector training data (Google Drive)

**Link:** <https://drive.google.com/drive/folders/1oPijfK5Jo5GJiMRCebIm_CFVfWLz_fJG?usp=drive_link> (folder `datasets/`)

This folder is **not** needed to reproduce the results (the trained weights are in the release). It
documents what the detector was trained on.

```
datasets/
├── merged_person_detection/   ← fine-tuning set of the detector used here (YOLO format)
│   ├── data.yaml              nc: 1, names: [person]
│   ├── images/{train,val}/    file-name prefix = source: cctv_* (CCTV Persons), ch_* (CrowdHuman)
│   └── labels/{train,val}/    one .txt per image, lines "0 cx cy w h" (normalised), class 0 = person
├── cctv_persons/              original Roboflow export of CCTV Persons (train/test, YOLO format)
└── wildtrack/, wildtrack_calibrations/, yolo11m.pt, yolo26n.pt   ← legacy (v3), NOT used in Phase 1
```

| Source | License | Content |
|---|---|---|
| CCTV Persons ([Roboflow Universe](https://universe.roboflow.com/car-vision/cctv-persons/dataset/1)) | CC BY 4.0 | surveillance-view images with person boxes |
| CrowdHuman (Shao et al., 2018) | non-commercial research | crowded scenes with full-body person boxes |

The validation split has 5,343 images (4,370 CrowdHuman, 973 CCTV Persons). The whole set is about
39.6k images (an estimate from the training log; the folder itself is the exact reference).

**Preprocessing before training.** CCTV Persons comes from Roboflow already resized to 640×640
(stretch), with 3 augmented copies per source image (rotation ±45°, Gaussian blur 0–3.4 px). Both
sources were converted to one `person` class in YOLO format and merged, with the source as a file-name
prefix. During training, Ultralytics added its standard online augmentation (mosaic 1.0, turned off for
the last 10 epochs; mixup 0.05; horizontal flip 0.5; scale 0.3; HSV jitter).

**Training settings** (read from the checkpoint's `train_args`; the run used the Ultralytics trainer
on the NEU Explorer cluster, outside this repository, and is not re-run here): YOLO26m, image size
1280, batch 32, SGD (lr0 0.01, cosine decay to lrf 0.01, momentum 0.937, weight decay 5e-4, 3 warm-up
epochs), AMP, seed 0, 161 epochs on one H200 GPU. Final validation on the CrowdHuman + CCTV val split:
**precision 0.881, recall 0.849, mAP50 0.922, mAP50-95 0.667**.

### 5.3 Preprocessing and transformations in this project

| Transformation | Where | Rule |
|---|---|---|
| MOT20 GT → `gt_tracks-1.0` Parquet | `scripts/00_prepare_data.py` | stored unfiltered, with `consider`, `mot_class`, `visibility` |
| GT for tracking metrics (E1) | `odins_eye.eval.trackeval_runner` | MOTChallenge standard: scored pedestrians (class 1, `consider=1`); predictions on distractors (classes 2, 6, 7, 8, 12) are removed by TrackEval preprocessing |
| GT for crowd state (E2) | `scripts/40_crowd_state.py` | every person: class 1 + class 7 (static person), ADR-005 |
| Position of a person in the grid | E1 grid bins, crowd state, viz | box bottom-center (the feet), ADR-005 |
| Detector input / output | `odins_eye.perception.detector` | full frame letterboxed to 1280; keep conf ≥ 0.1, NMS IoU 0.7, at most 1000 boxes |
| Time windows | crowd state | 1 s = 25 frames, from `seqinfo.ini`; the trailing partial window is dropped |
| Units | everywhere | pixels and seconds (MOT20 has no homography); speeds also in body heights / s |

## 6. Reproducing the results

Every script writes a run record to `experiments/YYYYMMDD_<exp>_<desc>/` (resolved config, `git.json`,
`env.json`, input/output sha256) and **refuses to run on a dirty git tree** (`allow_dirty=false`),
including untracked files. Start from a fresh clone and keep downloads under `data/` (gitignored).

### 6.0 Data and release assets

```bash
# MOT20: unpack to data/raw/MOT20/train/MOT20-0X/ (Section 5.1)

B=https://github.com/ozi14/Odin-s-Eye/releases/download/v1.0-phase1
mkdir -p data/weights data/interim/detections
curl -L -o data/weights/yolo26m_ft1_v3_1280.pt $B/yolo26m_ft1_v3_1280.pt
curl -L $B/detections_yolo26m_ft1_v3_1280.tar.gz | tar -xz -C data/interim/detections
curl -L -o data/SHA256SUMS $B/SHA256SUMS
shasum -a 256 data/weights/yolo26m_ft1_v3_1280.pt               # 379b9bbd...7e87
(cd data/interim/detections && grep parquet ../../SHA256SUMS | shasum -a 256 -c)

python scripts/00_prepare_data.py          # MOT20 GT -> data/interim/gt_tracks/MOT20/*.parquet
```

### 6.1 E0: validate the evaluator (optional, ~2 min)

```bash
git clone https://github.com/JonathonLuiten/TrackEval.git external/TrackEval
git -C external/TrackEval checkout 12c8791
# unpack data.zip from the TrackEval README into data/raw/trackeval_example/
python scripts/91_e0_validate_eval.py
```

### 6.2 Step 3: detection

- **Path A (no GPU):** use the released detections from 6.0. They are the official Step 3 output.
- **Path B (re-run):** `python scripts/10_detect.py` (~5 min on an Apple M4 Max with MPS; CUDA and CPU
  also work). Boxes can differ from the release by sub-pixel amounts across devices and library
  versions; compare runs with `scripts/tools/compare_detections.py` (IoU matching), not row by row.

```bash
python scripts/tools/detection_dev_check.py data/interim/detections/yolo26m_ft1_v3_1280 docs/results/step3
```

### 6.3 Steps 4–5: tracking and E1 (CPU, minutes)

```bash
for t in bytetrack ocsort botsort; do
  python scripts/20_track.py tracker=$t profile=A detections=gt          # acceptance test (GT boxes)
  python scripts/90_evaluate.py predictions_dir=data/interim/tracks/gt/${t}_A
  for p in A B; do
    python scripts/20_track.py tracker=$t profile=$p                     # real detections
    python scripts/90_evaluate.py predictions_dir=data/interim/tracks/yolo26m_ft1_v3_1280/${t}_$p
  done
  python scripts/20_track.py tracker=$t profile=A detections=gt_people   # perfect detector, for E2
done
python scripts/tools/acceptance_structural_fn.py docs/results/step4/acceptance_structural_fn.csv
python scripts/tools/e1_compare.py docs/results/step4     # comparison tables + provenance checks
```

### 6.4 Steps 6–7: crowd state and E2 (seconds)

```bash
T="bytetrack_A ocsort_A botsort_A bytetrack_B ocsort_B botsort_B"
for G in 16 8; do                                        # main grid and sensitivity grid
  python scripts/40_crowd_state.py source=gt crowd_state.grid=$G
  for r in $T; do python scripts/40_crowd_state.py tracks=yolo26m_ft1_v3_1280/$r crowd_state.grid=$G; done
  for t in bytetrack ocsort botsort; do
    python scripts/40_crowd_state.py tracks=gt_people/${t}_A crowd_state.grid=$G
  done
done
for tau in 0.05 0.2; do                                  # stationary-threshold check
  python scripts/40_crowd_state.py source=gt crowd_state.stationary_heights_per_s=$tau
  python scripts/40_crowd_state.py tracks=yolo26m_ft1_v3_1280/botsort_A crowd_state.stationary_heights_per_s=$tau
done
python scripts/92_e2.py                                  # all E2 tables (runs listed in configs/e2.yaml)
```

### 6.5 Q3 failure analysis (about 1 min)

```bash
python scripts/tools/q3_failure_analysis.py docs/results/q3   # needs the 6 tracking runs of 6.3
```

### 6.6 Visualization (optional)

```bash
python scripts/30_visualize.py sequence=MOT20-01 mode=combined end=125                 # ground truth
python scripts/30_visualize.py source=tracks sequence=MOT20-05 mode=combined end=250 \
  input_path=data/interim/tracks/yolo26m_ft1_v3_1280/botsort_A/MOT20-05.parquet
```
More options: [`docs/visualization.md`](docs/visualization.md).

### 6.7 Where the numbers end up

Each script prints its main table and writes CSVs to its `experiments/` run folder. The official values
in Section 9 are committed in [`docs/results/step3/`](docs/results/step3/README.md),
[`docs/results/step4/`](docs/results/step4/README.md),
[`docs/results/step6-7/`](docs/results/step6-7/README.md) and [`docs/results/q3/`](docs/results/q3/README.md), each with the commit, environment and input
hashes it came from. Tracking and crowd state are deterministic for the same detection files, so path A
reproduces the committed tables.

## 7. Modules and scripts

All code is one package, `src/odins_eye/`, organised by pipeline stage. Modules exchange data only
through frozen Parquet tables, defined in `src/odins_eye/io/schemas.py` (ADR-001, ADR-006):

| Table | One row per | Columns |
|---|---|---|
| `detections-1.0` | (video, frame, box) | `video_id, frame, det_id, x1, y1, x2, y2, score` |
| `tracks-1.0` | (video, frame, track) | `video_id, frame, track_id, x1, y1, x2, y2, score, anchor` |
| `gt_tracks-1.0` | (video, frame, GT box) | `tracks-1.0` + `consider, mot_class, visibility` |
| `crowd_state-1.0` / `crowd_global-1.0` | (video, window, cell) / (video, window) | features + validity masks (ADR-006) |

| Course module | Code | What it does |
|---|---|---|
| **Data loading** | `io/mot.py` | MOTChallenge text files ↔ Parquet tables |
| | `io/frames.py` | streams frames one at a time (a whole sequence would need ~17 GB of RAM) |
| | `io/seqinfo.py` | reads `seqinfo.ini`, the only source of fps, size and length |
| | `io/schemas.py` | frozen schemas + validating `read_table` / `write_table` |
| **Data preprocessing** | `scripts/00_prepare_data.py` | MOT20 GT → `gt_tracks-1.0` |
| | `eval/sanity.py` | scored-GT filter and known-answer perturbations (drop rows, swap IDs, shift boxes, ...) |
| **Feature extraction** | `crowd_state/encoder.py` | tracks → per-cell, per-window features: count, density, mean velocity, speed spread, divergence, curl, direction entropy, counter-flow, stationary share, births, deaths (+ masks) |
| | `crowd_state/io.py` | read/write `crowd_state-1.0` and `crowd_global-1.0` |
| **Model definition** | `perception/detector.py` | YOLO26m wrapper → `detections-1.0` (weights checked by sha256) |
| | `perception/tracker.py` | BoxMOT adapter for ByteTrack / OC-SORT / BoT-SORT with explicit shared and published settings → `tracks-1.0` |
| **Model training** | outside the repo | the detector was fine-tuned with the Ultralytics trainer (Section 5.2). The trackers are motion-only and have no learned parameters. |
| **Evaluation and testing** | `eval/trackeval_runner.py` | TrackEval wrapper (HOTA, CLEAR, Identity), validated by E0 |
| | `eval/density.py` | metrics by frame density and by per-cell local density |
| | `eval/crowd_state_error.py` | E2: predicted vs GT crowd state |
| **Visualization** | `viz/render.py`, `viz/grid.py` | box/ID overlays, density heatmaps, flow arrows, demo videos |
| **Utilities** | `utils/run.py`, `utils/env.py`, `utils/paths.py` | run folders with git state, hardware/library record, repo-relative paths |

**Entry-point scripts** (numbered by stage; each reads a Hydra config in `configs/`, and any value can be
overridden on the command line as `key=value`):

| Script | Config | Purpose |
|---|---|---|
| `scripts/00_prepare_data.py` | `config.yaml`, `data/mot20.yaml` | Step 1: GT → Parquet, dataset summary |
| `scripts/10_detect.py` | `detect.yaml`, `perception/detector/*.yaml` | Step 3: detector on every frame |
| `scripts/20_track.py` | `track.yaml`, `tracker/*.yaml` | Step 4: one tracker, one profile, one detection source |
| `scripts/30_visualize.py` | `viz.yaml` | overlay videos and snapshots |
| `scripts/40_crowd_state.py` | `crowd_state.yaml` | Step 6: crowd state from GT or from tracks |
| `scripts/90_evaluate.py` | `e1.yaml` | E1: tracking metrics + density tables |
| `scripts/91_e0_validate_eval.py` | `e0.yaml` | E0: evaluator validation |
| `scripts/92_e2.py` | `e2.yaml` | E2: crowd-state error tables |
| `scripts/tools/*.py` | – | checks behind the reported results: `detection_dev_check`, `compare_detections`, `nms_edge_check`, `acceptance_structural_fn`, `e1_compare`, `trackeval_reference`, `q3_failure_analysis` (Q3); viz helpers `make_viz_fixture`, `prepare_mot20_preview` |

Other folders: `tests/` (unit + integration), `slurm/` (job templates for the Explorer HPC cluster),
`docs/decisions/` (ADR-001 … ADR-006, each design decision with its reason), `docs/results/` (committed
result tables), `.github/workflows/ci.yml` (CI). Not in git: `data/`, `experiments/`, `external/`.

## 8. Testing and validation

| Layer | What | Result |
|---|---|---|
| Unit tests | 125 tests, no data needed: schemas, MOT I/O, detector config, tracker adapter, density bins, crowd-state encoder (synthetic fields with known divergence, curl, counter-flow, entropy), E2, viz, Slurm templates | all pass |
| Integration tests | 4 tests on MOT20 (skipped without the data) | all pass |
| Mutation check | 15 encoder rules and 10 E2 rules broken on purpose | every mutation fails at least one test |
| **E0** evaluator | (A) our wrapper vs the original TrackEval @ `12c8791` on MPNTrack / MOT20; (B) known-answer perturbations of GT on all 4 sequences | 92/92 checks pass; max difference 4.9e-11 |
| Tracker acceptance | GT boxes as detections; pass if HOTA ≥ 98 and the lost boxes are explained | BoT-SORT 99.53, OC-SORT 98.66 pass; ByteTrack 95.31, explained by its published `xyah` Kalman filter (adapter verified) |
| Different data subsets | 4 sequences (46–195 people/frame), density bins, two grid sizes, three stationary thresholds, two settings profiles, perfect vs real detections | Section 9 |
| Reproducibility | official detections vs a dev run with another torch version; fresh-clone run from the release assets | identical recall/precision, boxes within 0.66 px; fresh clone gives the committed E1 numbers |
| Q3 re-matching | FN / FP / IDSW recomputed per frame for the failure analysis | equal to E1 for all 6 runs; detection recall equal to Step 3 |
| CI | `ruff check`, `ruff format --check`, pytest on every PR | runs before every merge |

```bash
pytest                                   # all tests
ruff check . && ruff format --check .    # lint
```

## 9. Results

Numbers are COMBINED over MOT20-01/02/03/05 unless noted. Full and per-sequence tables:
[`docs/results/`](docs/results/).

### Detection (Step 3)

| Seq | GT ped / frame | Recall (conf ≥ 0.1) | Precision | Recall, < 25 % visible | Recall, 75–100 % visible |
|---|---|---|---|---|---|
| MOT20-01 | 46.3 | 85.0 % | 95.1 % | 64 % | 99 % |
| MOT20-02 | 55.6 | 84.0 % | 95.1 % | 65 % | 98 % |
| MOT20-03 | 130.4 | 87.3 % | 91.6 % | 53 % | 94 % |
| MOT20-05 | 195.0 | 81.2 % | 93.2 % | 52 % | 93 % |

### Tracking, E1 (Q1)

Profile A = settings shared by all trackers; profile B = each author's published MOT20 settings.
Ceiling = HOTA of the same tracker with GT boxes as detections.

| Tracker | Profile | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | Ceiling |
|---|---|---|---|---|---|---|---|---|
| BoT-SORT | A | **55.78** | 59.54 | 52.40 | 74.09 | 70.06 | 2,295 | 99.53 |
| ByteTrack | A | 54.80 | 58.94 | 51.09 | 73.75 | 69.29 | 2,377 | 95.31 |
| OC-SORT | A | 50.76 | 51.67 | 49.96 | 63.25 | 65.78 | 2,165 | 98.66 |
| BoT-SORT | B | **55.44** | 58.76 | 52.45 | 73.16 | 69.88 | 2,073 | 99.53 |
| ByteTrack | B | 54.54 | 58.23 | 51.22 | 72.92 | 69.18 | 2,153 | 95.31 |
| OC-SORT | B | 54.23 | 56.57 | 52.12 | 69.74 | 69.43 | 2,455 | 98.66 |

HOTA by local density (scored GT people in a 16×16 grid cell):

| People in cell | GT boxes | BoT-SORT A | ByteTrack A | OC-SORT A | Share of GT missed (BoT-SORT A) |
|---|---|---|---|---|---|
| 1 | 454,752 | 64.49 | 63.26 | 60.59 | 16 % |
| 2–3 | 586,999 | 53.58 | 52.79 | 47.46 | 27 % |
| 4–7 | 92,439 | 44.63 | 44.48 | 36.54 | 46 % |

**Answer to Q1:** HOTA drops by about 19–24 points from 1 to 4–7 people per cell for every tracker and
both profiles, and the share of missed people almost triples. The ranking BoT-SORT > ByteTrack >
OC-SORT holds in both profiles; most of OC-SORT's gap in profile A comes from the shared 0.6 score
threshold. Per-frame density bins are confounded with the sequence, so the local-density view is the
reliable one.

### Crowd state, E2 (Q2): BoT-SORT A, 16×16 grid

| Measure | Result |
|---|---|
| People per frame, mean relative error | 21.4 % (15.8 % MOT20-03 … 26.6 % MOT20-05); every window undercounts |
| Cell count bias, GT [1, 2) / [2, 4) people per cell | −0.25 / −0.85 people (the error is almost all bias) |
| Flow direction, median angle error | 4–8° (G = 16), 3–7° (G = 8) |
| Flow coverage (GT-moving cells that also get a predicted velocity) | 0.72–0.88 |
| Speed spread, divergence, curl, entropy, stationary share (G = 8) | rough: MAE is 28–90 % of the GT value; divergence is not usable at G = 16 |
| Interior births / deaths vs GT | 5.3× / 4.2×: they measure track fragmentation, not real entries and exits |
| **Same trackers with GT boxes as detections** | count error 0.15–0.45 %, coverage ≥ 0.97, interior births 0.97–0.98× |

**Answer to Q2:** counts and flow direction are usable, with a systematic undercount that grows with
density; second-order features are only roughly measurable, and only on the coarser grid. With perfect
detections the trackers add almost no crowd-state error, so the error appears with imperfect detections
and depends on how trackers handle them (tracker choice alone moves count error from 21.4 % to 32.8 %).

### Failure analysis (Q3)

Full analysis: [`docs/results/q3/`](docs/results/q3/README.md). Every missed GT box (FN) and every ID switch
of the six tracking runs is traced to a cause; the totals reproduce the official E1 FN, FP and IDSW exactly.

Why BoT-SORT A misses people (share of all FN; COMBINED):

| Cause | Share of FN | Share of GT boxes | Trend |
|---|---|---|---|
| Detector miss (no detection at IoU ≥ 0.5) | 66.6 % | 16.1 % | 5.7 % of fully visible → 42.5 % of < 25 %-visible people; 10.8 % → 31.5 % from 1 to 4–7 people per cell |
| Detected with score 0.1–0.6 (below the track-start / first-pass threshold) | 29.5 % | 7.1 % | OC-SORT A, which ignores these boxes: 14.7 % of GT boxes |
| Detected with score ≥ 0.6, still no track box | 3.9 % | 0.9 % | the tracker's own loss |

Why identities break (BoT-SORT A, 2,295 ID switches): 53.6 % are **fragmentation** (the track is lost, median
44 frames ≈ 1.8 s, longer than the 30-frame lost-track lifetime, and a new track starts on the same person);
46.4 % are an **existing track** taking the person over, and 20.4 % of all switches are a direct transfer from
another person in the previous frame. Switches per 1,000 GT boxes rise from 0.67 (fully visible) to 3.76
(< 25 % visible) and from 1.35 (1 person per cell) to 3.19 (4–7).

| Identity swap (two people overlap) | Fragmentation (track lost for 22 frames, new track) |
|---|---|
| ![idswap](docs/results/q3/q3_example_idswap.jpg) | ![fragmentation](docs/results/q3/q3_example_fragmentation.jpg) |

**Answer to Q3:** tracking fails mainly where people are occluded in dense cells. Two thirds of the misses are
detector misses that no tracker can recover, about a third are low-confidence detections that the trackers'
thresholds discard, and only a few percent are lost by the tracker itself. About half of the identity breaks
are fragmentation (a track lost for ~2 s and restarted), the rest are swaps, a fifth of all switches being
direct transfers between overlapping people. The crowd-state errors follow from these: undercounting from the
misses, and false interior births/deaths from the fragmentation. On the measurement side, 16×16 cells are
too small for derivatives such as divergence, the τ = 0.1 stationary threshold separates standing from walking
people only partly, and bottom-row flow is biased because MOT20 boxes are cut at the image edge.

## 10. Discussion: strengths, limitations, improvements

**Strengths**
- Every metric goes through an evaluator validated against the original TrackEval (E0), and every
  reported number traces to a run record with commit, environment and input hashes.
- Fair by design: one detection file for every tracker, shared settings stated explicitly (profile A)
  next to the authors' settings (profile B), and each tracker's ceiling measured on GT input.
- The perfect-detector check separates "the tracker cannot do it" from "the tracker cannot do it with
  these detections".
- Density is measured locally (per cell), which avoids the frame-level confound with the sequence.

**Limitations**
- Four MOT20 training sequences, no held-out set, no uncertainty estimates. Pooled numbers are dominated
  by MOT20-05, and density bins are confounded with sequence and person size.
- Pixel units without a homography: densities and speeds cannot be compared across sequences or with
  metric crowd-safety thresholds (people/m²).
- Motion-only trackers (no ReID, no camera-motion compensation) and no gap interpolation.
- The detector was not fine-tuned on MOT-style footage, and its training run is not part of this repository.

**Possible improvements**
- Fine-tune the detector on MOT20 with leave-one-sequence-out evaluation, or on more crowd/CCTV data
  (occlusion is the main failure).
- Gap interpolation or track stitching, which would also make births/deaths usable as entry/exit counts.
- ReID trackers (BoT-SORT / Deep OC-SORT with OSNet) and OC-SORT with its BYTE pass.
- A density-dependent count correction, fitted on data outside these four sequences.
- A per-camera homography to report density in people/m².

## 11. Outcomes vs. original objectives

| Objective (proposal) | Outcome |
|---|---|
| Validated evaluation (E0) | ✅ 92/92 checks; matches the original TrackEval to 4.9e-11 |
| Detect once, compare several trackers | ✅ one detection run; 3 trackers × 2 profiles, plus GT-input runs |
| Q1: tracker accuracy vs density | ✅ answered (E1) |
| Q2: crowd state from predicted vs GT tracks | ✅ answered (E2 + perfect-detector check) |
| Q3: where and why it fails | ✅ answered: FN causes and ID-switch types for all runs, with example frames |
| Crowd-state encoder (16×16 grid, 12 features, 1-s windows) | ✅ implemented, tested, ADR-006 |
| Visualization / demo video | 🟡 tool implemented and tested; no final demo video |
| Reproducibility | ✅ locked environment, run records, released weights and detections, fresh-clone check |

## 12. Changes since Phase 2

At the Phase 2 progress report (23 Nov 2026), Steps 0–3 were done (I/O, E0, detection) and the E1 scorer had
just been merged (PR #2). Since then:
- Steps 4–5: three BoxMOT trackers in two settings profiles, an acceptance test on GT input, and E1 with
  frame- and local-density tables (PRs #5, #6).
- ADR-005: one position rule (box bottom-center) for E1, crowd state and visualization, and one GT
  population rule per stage (E1 = MOTChallenge standard, crowd state = all people).
- Steps 6–7: the crowd-state encoder, E2 and the perfect-detector check (PR #7).
- Q3: failure analysis with FN causes, ID-switch types and example frames (`docs/results/q3/`).
- Infrastructure: CI on every PR, Slurm templates for the Explorer cluster, and the visualization tool (PR #4).
- Tests grew to 129; detector weights and official detections were published as a release.

## 13. Known issues and special considerations

- **Not done:** a final narrated demo video (the visualization tool can render one, Section 6.6).
- **Visualization GT mode draws class 1 only.** ADR-005 defines the crowd-state population as class 1 + 7,
  so GT density overlays leave out static persons.
- **Clean tree required:** scripts stop with "Uncommitted changes" if the working tree has any change or
  untracked file outside ignored folders. Commit first, or pass `allow_dirty=true` for throwaway runs.
- **No overwrite:** tracking and crowd-state outputs are not overwritten (`overwrite=false`); delete the
  output folder or pass `overwrite=true`.
- **MOT20 license (CC BY-NC-SA 3.0):** download it yourself; it is not in the release or the Drive folder.
- **Legacy Drive content:** `wildtrack/`, `wildtrack_calibrations/`, `yolo11m.pt` and `yolo26n.pt` belong to
  v3 and are not used in Phase 1.
- **Linux + NVIDIA:** the lock installs the CUDA 12.6 build of torch (the Explorer nodes run driver 570).
  On a cluster, install dependencies inside a compute-node job; login nodes can kill the build.
  `slurm/README.md` still downloads `setup_explorer.sh` from the retired `v4-phase1` branch; use `main`.
- **macOS:** `ModuleNotFoundError: No module named 'odins_eye'` with the venv active means macOS set the
  *hidden* flag on the `.pth` files (e.g. in an iCloud-synced folder). Fix: `chflags -R nohidden .venv`.
- **Detection numerics** differ slightly between devices and library versions (sub-pixel boxes, ~1e-5
  scores), and `det_id` order can swap for tied scores; compare detection runs by IoU matching.
- **Ultralytics clips boxes after NMS,** so 392 box pairs (0.03 %, all at the image edge) overlap above
  the NMS threshold; kept as standard output (ADR-003).
- Frames are 1-based; fps is always read from `seqinfo.ini` (MOT20 is 25 fps); track IDs are local to one video.

## 14. Version control and team contributions

### Workflow
- `main` is protected: changes only through pull requests, CI (ruff + pytest) on every PR, merge commits
  only (no squash/rebase, so the commit hashes stored in run records stay in `main`), no force-push.
- One task = one branch = one PR, named `<type>/<stream>-<topic>` (e.g. `feat/eval-e1-density-bins`,
  `feat/infra-visualization`, `feat/track-boxmot-e1`, `feat/crowd-state-encoder`).
- Conventional Commits (`feat(eval): ...`, `fix(track): ...`, `docs(step6-7): ...`).
- Every reported number comes from a script run on a clean commit; design decisions are recorded as ADRs.
- Never committed: data, weights, videos, experiment outputs (pre-commit blocks files over 1 MB).

Merged PRs: [#1](https://github.com/ozi14/Odin-s-Eye/pull/1) workflow ·
[#2](https://github.com/ozi14/Odin-s-Eye/pull/2) E1 scorer ·
[#3](https://github.com/ozi14/Odin-s-Eye/pull/3) Step 3 detection ·
[#4](https://github.com/ozi14/Odin-s-Eye/pull/4) CI, Slurm, visualization ·
[#5](https://github.com/ozi14/Odin-s-Eye/pull/5) Step 4 tracking + E1 ·
[#6](https://github.com/ozi14/Odin-s-Eye/pull/6) E1 bottom-center anchor ·
[#7](https://github.com/ozi14/Odin-s-Eye/pull/7) Steps 6–7 crowd state + E2 ·
[#9](https://github.com/ozi14/Odin-s-Eye/pull/9) Q3 failure analysis + final README.

### Contributions

| Member (GitHub) | Role | Contributions (traceable in commits and PRs) |
|---|---|---|
| **Taha Oğuzhan Uçar** (`ozi14`) | Lead: perception, crowd state, integration | Repo design, environment and frozen formats (Steps 0–1); E0 evaluator validation (Step 2); detector choice and official detection run (Step 3); tracker adapter, acceptance test and all tracking/E1 runs (Steps 4–5); crowd-state encoder, E2 and the perfect-detector check (Steps 6–7); Q3 failure analysis; ADR-001 … ADR-006; result write-ups; code review and merges. PRs #1, #3, #5, #6, #7, #9. |
| **Jinsha Lu** (`Ginsalulu-Jinsha`) | Evaluation | E1 scorer: density-binned tracking evaluation by frame and by grid cell (`src/odins_eye/eval/density.py`, `scripts/90_evaluate.py`, `configs/e1.yaml`, `tests/unit/test_density.py`). PR #2. |
| **Shourya Kumar Srivastava** (`shouryasrivastava`) | Infrastructure + visuals | GitHub Actions CI; Slurm job templates and GPU-race submission for Explorer (`slurm/`); visualization module and CLI: track overlays, density heatmaps, flow arrows, demo-video writer (`src/odins_eye/viz/`, `scripts/30_visualize.py`, `docs/visualization.md`, tests). PR #4. |

## 15. References

MOT20: Dendorfer et al., *MOT20: A benchmark for multi object tracking in crowded scenes*, 2020 ·
HOTA / TrackEval: Luiten et al., IJCV 2021 · ByteTrack: Zhang et al., ECCV 2022 · OC-SORT: Cao et al.,
CVPR 2023 · BoT-SORT: Aharon et al., 2022 · Deep OC-SORT: Maggiolino et al., 2023 · BoxMOT (Broström) ·
YOLO26 (Ultralytics, 2026) · CrowdHuman: Shao et al., 2018 · CroHD: Sundararaman et al., CVPR 2021.

License: MIT (code). Datasets keep their own licenses (Section 5).
