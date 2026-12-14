#!/usr/bin/env python3
"""Contact sheet of player crops over time, one row per label.

A quick human check of identity: every row should show one person. Crops
are taken at evenly spaced moments when the label is on the court with its
feet visible; each crop carries the track id (top) and the minute:second
(bottom). Usage:

    uv run tools/identity_sheet.py data/positions/match_b_600.jsonl \\
        data/samples/match_b.mp4 data/debug/match_b_600_ids.jpg --per-label 30
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

CROP_W, CROP_H = 54, 126


def _label_block(lab: str, crops: list[np.ndarray], wrap: int, w: int, h: int):
    """The label's crops in rows of `wrap`, a name column on the left."""
    blank = np.zeros((h, w, 3), np.uint8)
    rows = []
    for k in range(0, max(len(crops), 1), wrap):
        part = crops[k : k + wrap]
        part = part + [blank] * (wrap - len(part))
        head = np.zeros((h, 30, 3), np.uint8)
        if k == 0:
            cv2.putText(
                head, lab, (2, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1
            )
        rows.append(np.hstack([head, *part]))
    return np.vstack(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("positions")
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--per-label", type=int, default=24)
    ap.add_argument("--wrap", type=int, default=0, help="crops per row (0: all)")
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--end", type=float, default=float("inf"), help="seconds")
    ap.add_argument("--scale", type=float, default=1.0, help="crop size factor")
    args = ap.parse_args()
    w, h = round(CROP_W * args.scale), round(CROP_H * args.scale)

    with open(args.positions) as f:
        rows = [json.loads(line) for line in f]
    labels = sorted({k for r in rows for k in r["players"]})
    cap = cv2.VideoCapture(args.video)
    sheet = []
    for lab in labels:
        idx = [
            i
            for i, r in enumerate(rows)
            if lab in r["players"]
            and args.start <= r["t"] <= args.end
            and r["players"][lab].get("on_court", True)
            and not r["players"][lab]["hidden"]
        ]
        picks = (
            [idx[int(k)] for k in np.linspace(0, len(idx) - 1, args.per_label)]
            if idx
            else []
        )
        crops = []
        for i in picks:
            r = rows[i]
            cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
            ok, frame = cap.read()
            if not ok:
                continue
            x1, y1, x2, y2 = r["players"][lab]["box"]
            crop = frame[max(0, y1) : y2, max(0, x1) : x2]
            crop = cv2.resize(crop, (w, h))
            m, s = divmod(int(r["t"]), 60)
            cv2.putText(
                crop,
                str(r["players"][lab]["track"]),
                (2, 11),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 255, 255),
                1,
            )
            cv2.putText(
                crop,
                f"{m}:{s:02d}",
                (2, h - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
            )
            crops.append(crop)
        sheet.append(_label_block(lab, crops, args.wrap or args.per_label, w, h))
    cv2.imwrite(args.out, np.vstack(sheet))
    print(f"{len(labels)} labels -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
