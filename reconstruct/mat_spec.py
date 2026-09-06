"""
reconstruct/mat_spec.py -- the printed ChArUco "Scan Mat".

SINGLE SOURCE OF TRUTH on the worker side. The app carries the SAME numbers in
`src/features/site-scan/config.ts::SCAN_MAT_SPEC`; tests/test_reconstruct_mat.py
pins these values so a change on either side fails loudly.

7 x 5 squares, 40 mm squares, 30 mm markers, DICT_5X5_100 -> 280 x 200 mm.
Pure Python (no cv2 import at module import time) so the router can be
registered even in a CPU-only test image.
"""

from __future__ import annotations

from typing import Any, Dict

SQUARES_X = 7
SQUARES_Y = 5
SQUARE_LENGTH_M = 0.04
MARKER_LENGTH_M = 0.03
DICTIONARY = "DICT_5X5_100"
VERSION = 1

BOARD_WIDTH_M = SQUARES_X * SQUARE_LENGTH_M    # 0.28
BOARD_HEIGHT_M = SQUARES_Y * SQUARE_LENGTH_M   # 0.20


def spec() -> Dict[str, Any]:
    """JSON-serialisable spec; the app's SCAN_MAT_SPEC uses camelCase keys."""
    return {
        "squaresX": SQUARES_X,
        "squaresY": SQUARES_Y,
        "squareLengthM": SQUARE_LENGTH_M,
        "markerLengthM": MARKER_LENGTH_M,
        "dictionary": DICTIONARY,
        "version": VERSION,
    }


def make_board():
    """Build the cv2.aruco CharucoBoard for this spec (lazy cv2 import)."""
    import cv2  # opencv-python-headless is already a worker dependency

    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, DICTIONARY))
    # OpenCV >= 4.7 API (CharucoBoard constructor); fall back for older builds.
    if hasattr(aruco, "CharucoBoard"):
        try:
            return aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_LENGTH_M,
                                      MARKER_LENGTH_M, dictionary), dictionary
        except TypeError:  # pragma: no cover -- legacy signature
            pass
    return aruco.CharucoBoard_create(SQUARES_X, SQUARES_Y, SQUARE_LENGTH_M,
                                     MARKER_LENGTH_M, dictionary), dictionary
