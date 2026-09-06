#!/usr/bin/env python3
"""
scripts/generate_scan_mat.py -- render the printed ChArUco "Scan Mat".

Reads the shared board spec from reconstruct/mat_spec.py (7x5 squares, 40 mm
squares / 30 mm markers, DICT_5X5_100 -- the app pins the same numbers) and
writes a print-ready PNG (and PDF when Pillow is present; it already is in the
worker image) sized for A1 at 300 dpi, with the board drawn at TRUE metric
size, centred, plus a footer stating the spec and a 100 mm ruler so the print
shop can verify "no scaling". Uses ONLY OpenCV (+ numpy, Pillow).

  python scripts/generate_scan_mat.py --out scan_mat_v1.png
  python scripts/generate_scan_mat.py --out scan_mat_v1.pdf --paper A1 --dpi 300
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from reconstruct import mat_spec  # noqa: E402

PAPER_MM = {"A1": (594.0, 841.0), "A2": (420.0, 594.0), "A3": (297.0, 420.0), "A4": (210.0, 297.0)}


def render(paper: str = "A1", dpi: int = 300, landscape: bool = True) -> np.ndarray:
    import cv2

    w_mm, h_mm = PAPER_MM[paper]
    if landscape:
        w_mm, h_mm = h_mm, w_mm
    px_per_mm = dpi / 25.4
    W, H = int(round(w_mm * px_per_mm)), int(round(h_mm * px_per_mm))
    page = np.full((H, W), 255, np.uint8)

    board, _ = mat_spec.make_board()
    bw_px = int(round(mat_spec.BOARD_WIDTH_M * 1000 * px_per_mm))
    bh_px = int(round(mat_spec.BOARD_HEIGHT_M * 1000 * px_per_mm))
    if hasattr(board, "generateImage"):
        img = board.generateImage((bw_px, bh_px), marginSize=0, borderBits=1)
    else:  # pragma: no cover -- legacy API
        img = board.draw((bw_px, bh_px), marginSize=0, borderBits=1)
    if bw_px > W - 2 * int(20 * px_per_mm) or bh_px > H - 2 * int(40 * px_per_mm):
        raise SystemExit(f"board {bw_px}x{bh_px}px does not fit {paper} at {dpi} dpi")
    x0, y0 = (W - bw_px) // 2, (H - bh_px) // 2 - int(15 * px_per_mm)
    page[y0:y0 + bh_px, x0:x0 + bw_px] = img

    # Corner-crop marks 10 mm outside the board so the mat can be trimmed
    # without touching the pattern (the border keeps marker detection robust).
    m = int(10 * px_per_mm)
    for (cx, cy) in ((x0 - m, y0 - m), (x0 + bw_px + m, y0 - m),
                     (x0 - m, y0 + bh_px + m), (x0 + bw_px + m, y0 + bh_px + m)):
        cv2.drawMarker(page, (cx, cy), 0, cv2.MARKER_CROSS, int(6 * px_per_mm), 2)

    # 100 mm verification ruler + spec footer.
    ry = y0 + bh_px + int(35 * px_per_mm)
    rx0 = x0
    rx1 = x0 + int(100 * px_per_mm)
    cv2.line(page, (rx0, ry), (rx1, ry), 0, max(2, int(0.6 * px_per_mm)))
    for k in range(0, 101, 10):
        x = rx0 + int(k * px_per_mm)
        cv2.line(page, (x, ry - int(3 * px_per_mm)), (x, ry + int(3 * px_per_mm)), 0, 2)
    scale = max(0.6, px_per_mm / 6.0)
    cv2.putText(page, "100 mm -- print at 100% (no scaling)", (rx0, ry + int(10 * px_per_mm)),
                cv2.FONT_HERSHEY_SIMPLEX, scale, 0, 2, cv2.LINE_AA)
    footer = (f"SafeLens Scan Mat v{mat_spec.VERSION}  |  ChArUco {mat_spec.SQUARES_X}x"
              f"{mat_spec.SQUARES_Y}  {mat_spec.SQUARE_LENGTH_M * 1000:.0f} mm squares / "
              f"{mat_spec.MARKER_LENGTH_M * 1000:.0f} mm markers  |  {mat_spec.DICTIONARY}  |  "
              f"board {mat_spec.BOARD_WIDTH_M * 1000:.0f} x {mat_spec.BOARD_HEIGHT_M * 1000:.0f} mm  |  "
              "lay FLAT on the floor, keep in view at scan start")
    cv2.putText(page, footer, (x0, ry + int(22 * px_per_mm)), cv2.FONT_HERSHEY_SIMPLEX,
                scale * 0.9, 0, 2, cv2.LINE_AA)
    return page


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="scan_mat_v%d.png" % mat_spec.VERSION)
    ap.add_argument("--paper", default="A1", choices=sorted(PAPER_MM))
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--portrait", action="store_true")
    args = ap.parse_args(argv)

    page = render(args.paper, args.dpi, landscape=not args.portrait)
    out = args.out
    if out.lower().endswith(".pdf"):
        from PIL import Image
        Image.fromarray(page).convert("L").save(out, "PDF", resolution=args.dpi)
    else:
        import cv2
        cv2.imwrite(out, page)
    print(f"wrote {out}  ({page.shape[1]}x{page.shape[0]} px, {args.paper} @ {args.dpi} dpi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
