"""Q3: where and why do tracking and measurement fail? (failure breakdown + example frames)

Usage
    python scripts/tools/q3_failure_analysis.py docs/results/q3

For every Step 4 run on the official detections (3 trackers x 2 profiles) this script
1. re-does TrackEval's MOT20 preprocessing and CLEAR matching per frame, and stops unless the
   totals (FN, FP, IDSW) equal the official E1 values in docs/results/step4/e1_overall.csv;
2. splits every missed GT box (FN) by its cause: the detector missed it, the detector found it
   with a low score (0.1-0.6), or the detector found it with a high score (>= 0.6) and the tracker
   still output no matching box; by local density (E1 grid, bottom-center anchor) and visibility;
3. classifies every ID switch: a NEW track for the same person (fragmentation: the old track was
   lost and a new one was born) or an EXISTING track taking over the person (identity swap),
   and records local density and visibility at the switch.
For BoT-SORT A it also draws one identity-swap and one fragmentation example from the raw frames.

Detection matching uses the Step 3 rule (Hungarian, IoU >= 0.5, against scored pedestrians plus
distractor boxes, so boxes on distractors are neutral); it must reproduce the Step 3 recall in
docs/results/step3/detection_check.csv.

Outputs (in the given folder): q3_fn_breakdown.csv, q3_idsw_breakdown.csv, q3_idsw_context.csv,
q3_fn_breakdown.png, q3_example_idswap.jpg, q3_example_fragmentation.jpg, provenance.json
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from odins_eye.io.seqinfo import read_seqinfo  # noqa: E402

SEQS = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]
RAW = ROOT / "data/raw/MOT20/train"
GT_DIR = ROOT / "data/interim/gt_tracks/MOT20"
DETECTIONS = "yolo26m_ft1_v3_1280"
DET_DIR = ROOT / "data/interim/detections" / DETECTIONS
TRACK_DIR = ROOT / "data/interim/tracks" / DETECTIONS
RUNS = [(t, p) for p in "AB" for t in ("botsort", "bytetrack", "ocsort")]
DISTRACTORS = [
    2,
    6,
    7,
    8,
    12,
]  # MOT20: person_on_vehicle, non_mot_vehicle, static, distractor, reflection
GRID, GRID_EDGES = 16, [0, 1, 2, 4, 8]
GRID_LABELS = ["empty", "1", "2-3", "4-7", "8+"]
VIS_EDGES, VIS_LABELS = [0.25, 0.5, 0.75], ["0-25%", "25-50%", "50-75%", "75-100%"]
HIGH = 0.6  # profile A high / birth threshold
EPS = np.finfo(float).eps


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (n,4) and (m,4) xyxy boxes."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def hungarian(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not scores.size:
        return np.empty(0, int), np.empty(0, int)
    rows, cols = linear_sum_assignment(-scores)
    keep = scores[rows, cols] > EPS
    return rows[keep], cols[keep]


def as_mot(df: pd.DataFrame) -> np.ndarray:
    """Boxes exactly as TrackEval reads them from the MOT text files (2-decimal x, y, w, h)."""
    x1, y1 = df.x1.round(2).to_numpy(), df.y1.round(2).to_numpy()
    w, h = (df.x2 - df.x1).round(2).to_numpy(), (df.y2 - df.y1).round(2).to_numpy()
    return np.stack([x1, y1, x1 + w, y1 + h], axis=1)


def by_frame(df: pd.DataFrame, n_frames: int) -> list[np.ndarray]:
    idx = [np.empty(0, int)] * (n_frames + 1)
    for frame, rows in df.groupby("frame").indices.items():
        idx[frame] = rows
    return idx


def remove_on_distractors(sim: np.ndarray, gt_class: np.ndarray) -> np.ndarray:
    """TrackEval MOT20 preprocessing: boolean mask of predictions to keep."""
    keep = np.ones(sim.shape[1], bool)
    if sim.size:
        s = sim.copy()
        s[s < 0.5 - EPS] = 0
        r, c = hungarian(s)
        keep[c[np.isin(gt_class[r], DISTRACTORS)]] = False
    return keep


def cell_occupancy(boxes: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """E1 grid: bottom-center anchor, clipped; returns cell of each box and people per cell."""
    xy = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2 / w, boxes[:, 3] / h], axis=1)
    cells = np.floor(xy * GRID).astype(int).clip(0, GRID - 1)
    flat = cells[:, 1] * GRID + cells[:, 0]
    return flat, np.bincount(flat, minlength=GRID * GRID)


def analyse_sequence(seq: str, tracks: pd.DataFrame | None, gt: pd.DataFrame, det: pd.DataFrame):
    info = read_seqinfo(RAW / seq)
    n = info.seq_length
    gt_idx, det_idx = by_frame(gt, n), by_frame(det, n)
    gt_boxes = gt[["x1", "y1", "x2", "y2"]].to_numpy(float)
    det_boxes, det_score = det[["x1", "y1", "x2", "y2"]].to_numpy(float), det.score.to_numpy()
    scored = gt.consider.to_numpy() & (gt.mot_class.to_numpy() == 1)
    gt_class, gt_id, vis = gt.mot_class.to_numpy(), gt.track_id.to_numpy(), gt.visibility.to_numpy()

    box_rows = []  # one row per scored GT box
    events = []  # one row per ID switch
    if tracks is not None:
        tr_idx = by_frame(tracks, n)
        tr_boxes, tr_id = as_mot(tracks), tracks.track_id.to_numpy()
        first_seen = tracks.groupby("track_id").frame.min().to_dict()
        prev = np.full(gt_id.max() + 1, -1)  # previous-frame match (continuity bonus)
        last = np.full(gt_id.max() + 1, -1)  # last-ever match (IDSW)
        last_frame = np.full(gt_id.max() + 1, -1)
        owner_prev: dict[int, int] = {}  # track id -> scored GT id it matched in the previous frame
    fp_total = 0
    for f in range(1, n + 1):
        g = gt_idx[f]
        gs = g[scored[g]]
        _, occ = cell_occupancy(gt_boxes[gs], info.im_width, info.im_height)
        cells, _ = cell_occupancy(gt_boxes[gs], info.im_width, info.im_height)
        dens = np.searchsorted(GRID_EDGES, occ[cells], side="right") - 1  # E1 bin index

        # Step 3 rule (detection_dev_check.py): scored pedestrians + distractor boxes, raw boxes.
        d = det_idx[f]
        gd = g[scored[g] | np.isin(gt_class[g], DISTRACTORS)]
        s = iou(gt_boxes[gd], det_boxes[d])
        s[s < 0.5] = 0
        r, c = hungarian(s)
        detected = np.zeros(len(gd), bool)
        det_conf = np.full(len(gd), np.nan)
        detected[r] = True
        det_conf[r] = det_score[d][c]
        sel = scored[gd]
        detected, det_conf = detected[sel], det_conf[sel]

        matched = np.zeros(len(gs), bool)
        if tracks is not None:
            t = tr_idx[f]
            t = t[remove_on_distractors(iou(gt_boxes[g], tr_boxes[t]), gt_class[g])]
            sim = iou(gt_boxes[gs], tr_boxes[t])
            ids_g, ids_t = gt_id[gs], tr_id[t]
            score = sim + 1000 * (ids_t[None, :] == prev[ids_g][:, None])
            score[sim < 0.5 - EPS] = 0
            r, c = hungarian(score)
            matched[r] = True
            fp_total += len(t) - len(c)
            mg, mt = ids_g[r], ids_t[c]
            for k, (pid, tid) in enumerate(zip(mg, mt, strict=True)):
                old = last[pid]
                if old != -1 and old != tid:
                    born_after = first_seen[tid] > last_frame[pid]
                    events.append(
                        {
                            "seq": seq,
                            "frame": f,
                            "gt_id": pid,
                            "old_track": old,
                            "new_track": tid,
                            "gap_frames": f - last_frame[pid] - 1,
                            "type": "new_track" if born_after else "existing_track",
                            "new_track_prev_owner": owner_prev.get(tid, -1),
                            "density_bin": GRID_LABELS[dens[r[k]]],
                            "visibility": vis[gs[r[k]]],
                        }
                    )
            prev.fill(-1)
            prev[mg] = mt
            last[mg] = mt
            last_frame[mg] = f
            owner_prev = dict(zip(mt.tolist(), mg.tolist(), strict=True))
        box_rows.append(
            pd.DataFrame(
                {
                    "density_bin": np.array(GRID_LABELS)[dens],
                    "vis_bin": np.array(VIS_LABELS)[np.searchsorted(VIS_EDGES, vis[gs], "right")],
                    "matched": matched,
                    "detected": detected,
                    "det_conf": det_conf,
                }
            )
        )
    return pd.concat(box_rows, ignore_index=True), pd.DataFrame(events), fp_total


def fn_cause(boxes: pd.DataFrame) -> pd.Series:
    cause = np.where(
        boxes.matched,
        "tracked",
        np.where(
            ~boxes.detected,
            "detector_miss",
            np.where(boxes.det_conf < HIGH, "detected_low_score", "detected_high_score"),
        ),
    )
    return pd.Series(cause, index=boxes.index)


def put_label(img: np.ndarray, text: str, org: tuple[int, int], color: tuple) -> None:
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    x, y = org
    cv2.rectangle(img, (x, y - th - base), (x + tw + 4, y + base - 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 2, y - 2), font, scale, color, thick, cv2.LINE_AA)


def dashed_rect(img: np.ndarray, p1: tuple, p2: tuple, color: tuple) -> None:
    corners = [p1, (p2[0], p1[1]), p2, (p1[0], p2[1]), p1]
    for a, b in zip(corners[:-1], corners[1:], strict=True):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) // 7))
        for i in range(0, n, 2):
            s = (int(a[0] + (b[0] - a[0]) * i / n), int(a[1] + (b[1] - a[1]) * i / n))
            e = (int(a[0] + (b[0] - a[0]) * (i + 1) / n), int(a[1] + (b[1] - a[1]) * (i + 1) / n))
            cv2.line(img, s, e, color, 2, cv2.LINE_AA)


def crop(seq: str, frame: int, gt_boxes: list, track_boxes: list, center, size: int) -> np.ndarray:
    """GT boxes dashed (no text); track boxes solid with an id label (first above, second below)."""
    img = cv2.imread(str(RAW / seq / "img1" / f"{frame:06d}.jpg"))
    for box, color in gt_boxes:
        dashed_rect(img, tuple(int(v) for v in box[:2]), tuple(int(v) for v in box[2:]), color)
    for k, (box, color, label) in enumerate(track_boxes):
        p1, p2 = tuple(int(v) for v in box[:2]), tuple(int(v) for v in box[2:])
        cv2.rectangle(img, p1, p2, color, 2)
        put_label(img, label, (p1[0], p1[1] - 3) if k == 0 else (p1[0], p2[1] + 20), color)
    h, w = img.shape[:2]
    x0 = int(np.clip(center[0] - size / 2, 0, w - size))
    y0 = int(np.clip(center[1] - size / 2, 0, h - size))
    return cv2.cvtColor(img[y0 : y0 + size, x0 : x0 + size], cv2.COLOR_BGR2RGB)


def box_of(df: pd.DataFrame, frame: int, col: str, value: int) -> np.ndarray | None:
    row = df[(df.frame == frame) & (df[col] == value)]
    return None if row.empty else row[["x1", "y1", "x2", "y2"]].to_numpy(float)[0]


def pick(cand: pd.DataFrame, gts: dict, frames_of) -> tuple[pd.Series, int, tuple]:
    """Candidate closest to the middle of the (seq, frame)-sorted list whose GT person is present
    in every panel frame and far enough from the image border for a centred crop."""
    cand = cand.sort_values(["seq", "frame"]).reset_index(drop=True)
    for i in sorted(range(len(cand)), key=lambda i: abs(i - len(cand) // 2)):
        ev = cand.iloc[i]
        info = read_seqinfo(RAW / ev.seq)
        boxes = [box_of(gts[ev.seq], fr, "track_id", int(ev.gt_id)) for fr in frames_of(ev)]
        if any(b is None for b in boxes):
            continue
        b = boxes[len(boxes) // 2]
        size = int(max(220, 3.2 * (b[3] - b[1])))
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if (
            size / 2 <= cx <= info.im_width - size / 2
            and size / 2 <= cy <= info.im_height - size / 2
        ):
            return ev, size, (cx, cy)
    raise RuntimeError("no example away from the image border")


def as_dict(ev: pd.Series) -> dict:
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in ev.items()}


def draw_examples(out: Path, events: pd.DataFrame, gts: dict, tracks: dict) -> dict:
    white, grey, c_old, c_new = (
        (255, 255, 255),
        (170, 170, 170),
        (0, 200, 255),
        (255, 80, 220),
    )  # BGR

    # Identity swap: a track that followed a neighbour takes over this person, with no gap.
    cand = events[
        (events.type == "existing_track")
        & (events.gap_frames == 0)
        & (events.new_track_prev_owner >= 0)
        & events.density_bin.isin(["2-3", "4-7"])
        & (events.visibility >= 0.4)
    ]
    ev, size, centre = pick(cand, gts, lambda e: (int(e.frame) - 1, int(e.frame)))
    seq, f, gid, other = ev.seq, int(ev.frame), int(ev.gt_id), int(ev.new_track_prev_owner)
    gt, tr = gts[seq], tracks[seq]
    panels = []
    for fr, title in ((f - 1, "before"), (f, "switch")):
        gtb = [
            (b, c)
            for b, c in (
                (box_of(gt, fr, "track_id", gid), white),
                (box_of(gt, fr, "track_id", other), grey),
            )
            if b is not None
        ]
        trb = [
            (b, c, f"#{t}")
            for t, c in ((int(ev.old_track), c_old), (int(ev.new_track), c_new))
            if (b := box_of(tr, fr, "track_id", t)) is not None
        ]
        panels.append((f"frame {fr}: {title}", crop(seq, fr, gtb, trb, centre, size)))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.6))
    for ax, (title, im) in zip(axes, panels, strict=True):
        ax.imshow(im)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(
        f"Identity swap ({seq}): track #{int(ev.new_track)}, which followed the neighbour "
        f"(dashed grey), takes\nover the person (dashed white) of track #{int(ev.old_track)}. "
        f"{ev.density_bin} people in the cell, visibility {ev.visibility:.2f}",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "q3_example_idswap.jpg", dpi=110, pil_kwargs={"quality": 85})
    plt.close(fig)
    chosen = {"idswap": as_dict(ev)}

    # Fragmentation: the track is lost for a while and a new track is born for the same person.
    cand = events[
        (events.type == "new_track")
        & events.gap_frames.between(8, 25)
        & events.density_bin.isin(["2-3", "4-7"])
        & (events.visibility >= 0.4)
    ]

    def frames(e: pd.Series) -> tuple[int, int, int]:
        lost = int(e.frame) - int(e.gap_frames) - 1
        return lost, (lost + int(e.frame)) // 2, int(e.frame)

    ev, size, centre = pick(cand, gts, frames)
    seq, gid = ev.seq, int(ev.gt_id)
    gt, tr = gts[seq], tracks[seq]
    panels = []
    for fr, title in zip(
        frames(ev),
        ("last frame of the old track", "gap: no track on the person", "new track born"),
        strict=True,
    ):
        gtb = [(box_of(gt, fr, "track_id", gid), white)]
        trb = [
            (b, c, f"#{t}")
            for t, c in ((int(ev.old_track), c_old), (int(ev.new_track), c_new))
            if (b := box_of(tr, fr, "track_id", t)) is not None
        ]
        panels.append((f"frame {fr}: {title}", crop(seq, fr, gtb, trb, centre, size)))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4))
    for ax, (title, im) in zip(axes, panels, strict=True):
        ax.imshow(im)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(
        f"Fragmentation ({seq}): track #{int(ev.old_track)} loses the person (dashed white) for "
        f"{int(ev.gap_frames)} frames, then a new track #{int(ev.new_track)} starts on them.\n"
        f"{ev.density_bin} people in the cell, visibility {ev.visibility:.2f} at the restart",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "q3_example_fragmentation.jpg", dpi=110, pil_kwargs={"quality": 85})
    plt.close(fig)
    chosen["fragmentation"] = as_dict(ev)
    return chosen


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True
    ).stdout
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    official = pd.read_csv(ROOT / "docs/results/step4/e1_overall.csv")
    step3 = pd.read_csv(ROOT / "docs/results/step3/detection_check.csv").set_index("seq")

    gts = {s: pd.read_parquet(GT_DIR / f"{s}.parquet") for s in SEQS}
    dets = {s: pd.read_parquet(DET_DIR / f"{s}.parquet") for s in SEQS}
    for s in SEQS:  # detection matching must reproduce Step 3
        boxes, _, _ = analyse_sequence(s, None, gts[s], dets[s])
        if round(boxes.detected.mean(), 4) != step3.loc[s, "recall@0.1"]:
            raise RuntimeError(f"{s}: detection recall {boxes.detected.mean():.4f} != Step 3")

    fn_rows, idsw_rows, ctx_rows, inputs = [], [], [], {}
    keep = {}
    for tracker, profile in RUNS:
        name = f"{tracker}_{profile}"
        boxes, events, fp = [], [], 0
        trk = {}
        for s in SEQS:
            path = TRACK_DIR / name / f"{s}.parquet"
            inputs[str(path.relative_to(ROOT))] = sha256(path)
            trk[s] = pd.read_parquet(path)
            b, e, p = analyse_sequence(s, trk[s], gts[s], dets[s])
            boxes.append(b)
            events.append(e)
            fp += p
        boxes, events = pd.concat(boxes, ignore_index=True), pd.concat(events, ignore_index=True)
        ref = official[
            (official.detections == DETECTIONS)
            & (official.tracker == tracker)
            & (official.profile == profile)
        ].iloc[0]
        got = {"FN": int((~boxes.matched).sum()), "FP": fp, "IDSW": len(events)}
        if got != {"FN": int(ref.FN), "FP": int(ref.FP), "IDSW": int(ref.IDSW)}:
            raise RuntimeError(
                f"{name}: {got} does not reproduce E1 {ref[['FN', 'FP', 'IDSW']].to_dict()}"
            )
        print(f"{name}: reproduces E1 {got}")

        boxes["cause"] = fn_cause(boxes)
        for scope, col in (("density", "density_bin"), ("visibility", "vis_bin"), ("all", None)):
            groups = boxes.groupby(col) if col else [("all", boxes)]
            for key, grp in groups:
                row = {
                    "tracker": tracker,
                    "profile": profile,
                    "scope": scope,
                    "bin": key,
                    "gt_boxes": len(grp),
                }
                row.update(
                    grp.cause.value_counts()
                    .reindex(
                        ["tracked", "detector_miss", "detected_low_score", "detected_high_score"],
                        fill_value=0,
                    )
                    .to_dict()
                )
                fn_rows.append(row)
        counts = events.type.value_counts()
        swap = events[events.type == "existing_track"]
        idsw_rows.append(
            {
                "tracker": tracker,
                "profile": profile,
                "IDSW": len(events),
                "new_track": int(counts.get("new_track", 0)),
                "existing_track": int(counts.get("existing_track", 0)),
                "existing_from_other_person": int((swap.new_track_prev_owner >= 0).sum()),
                "new_track_gap_median": float(
                    events[events.type == "new_track"].gap_frames.median()
                ),
                "existing_track_gap0_share": float((swap.gap_frames == 0).mean()),
            }
        )
        for scope, col, labels in (
            ("density", "density_bin", GRID_LABELS[1:]),
            ("visibility", "vis_bin", VIS_LABELS),
        ):
            ev_bins = (
                events[col]
                if col == "density_bin"
                else pd.Series(
                    np.array(VIS_LABELS)[np.searchsorted(VIS_EDGES, events.visibility, "right")]
                )
            )
            for lab in labels:
                n_gt = int((boxes[col] == lab).sum())
                n_ev = int((ev_bins == lab).sum())
                ctx_rows.append(
                    {
                        "tracker": tracker,
                        "profile": profile,
                        "scope": scope,
                        "bin": lab,
                        "gt_boxes": n_gt,
                        "IDSW": n_ev,
                        "IDSW_per_1000_gt": round(1000 * n_ev / n_gt, 3) if n_gt else np.nan,
                    }
                )
        if name == "botsort_A":
            keep = {"events": events, "tracks": trk, "boxes": boxes}

    fn = pd.DataFrame(fn_rows)
    fn.to_csv(out / "q3_fn_breakdown.csv", index=False)
    pd.DataFrame(idsw_rows).to_csv(out / "q3_idsw_breakdown.csv", index=False)
    pd.DataFrame(ctx_rows).to_csv(out / "q3_idsw_context.csv", index=False)

    # Chart: BoT-SORT A, share of GT boxes by outcome, per local-density and visibility bin.
    sub = fn[(fn.tracker == "botsort") & (fn.profile == "A")]
    cols = ["detector_miss", "detected_low_score", "detected_high_score"]
    names = ["detector missed it", "detected, score 0.1-0.6", "detected, score >= 0.6"]
    colors = ["#d1495b", "#edae49", "#66a182"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, scope, order, xlabel in (
        (axes[0], "density", GRID_LABELS[1:], "GT people in the 16x16 cell"),
        (axes[1], "visibility", VIS_LABELS, "GT visibility"),
    ):
        part = sub[sub.scope == scope].set_index("bin").reindex(order)
        bottom = np.zeros(len(part))
        for c, lab, colr in zip(cols, names, colors, strict=True):
            share = 100 * part[c] / part.gt_boxes
            ax.bar(order, share, bottom=bottom, color=colr, label=lab)
            bottom += share
        for x, (tot, n) in enumerate(zip(bottom, part.gt_boxes, strict=True)):
            ax.text(x, tot + 1, f"{tot:.0f}%\nn={n:,}", ha="center", fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("missed GT boxes (FN), % of GT boxes")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(
        "Why BoT-SORT A misses people: cause of each missed box (MOT20, 4 sequences)", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(out / "q3_fn_breakdown.png", dpi=120)
    plt.close(fig)

    chosen = draw_examples(out, keep["events"], gts, keep["tracks"])
    for s in SEQS:
        inputs[str((DET_DIR / f"{s}.parquet").relative_to(ROOT))] = sha256(DET_DIR / f"{s}.parquet")
        inputs[str((GT_DIR / f"{s}.parquet").relative_to(ROOT))] = sha256(GT_DIR / f"{s}.parquet")
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "commit": commit,
                "dirty": bool(status.strip()),
                "inputs": inputs,
                "checks": "FN/FP/IDSW equal docs/results/step4/e1_overall.csv for all 6 runs; "
                "detection recall equals docs/results/step3/detection_check.csv for all 4 seqs",
                "examples": chosen,
            },
            indent=2,
            default=str,
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main(ROOT / (sys.argv[1] if len(sys.argv) > 1 else "docs/results/q3"))
