"""Self-contained 86-dim geometric feature extraction for MediaPipe 21 Hand Landmarks.

Matches `src/preprocess/webcam_features.py` (`experiment/svm`) bit-for-bit:
- Input: 21 MediaPipe hand landmarks (each `{x, y}` dict, `{x, y, z}` dict, or object with
  `.x`/`.y` attributes) plus `(image_width, image_height)`.
- Output: `float32` vector of shape `(86,)` under schema `mediapipe_21_xy_geom_v2`:
  - [0:42]  42 wrist-centered, aspect-ratio-consistent, max-radius-normalized (x, y) coords
  - [42:52] 10 pairwise Euclidean distances between the 5 fingertips (4, 8, 12, 16, 20)
  - [52:57]  5 fingertip-to-wrist distances d(tip, 0)
  - [57:62]  5 fingertip-to-own-MCP distances d(4,2), d(8,5), d(12,9), d(16,13), d(20,17)
  - [62:67]  5 thumb-tip (4) to finger-knuckle distances d(4, 5/9/13/17/10)
  - [67:82] 15 finger joint bend cosines (3 consecutive joints per finger, 5 fingers)
  - [82:86]  4 adjacent inter-finger splay cosines between MCP->TIP rays
"""

from __future__ import annotations

import numpy as np

LANDMARK_FEATURE_SCHEMA = "mediapipe_21_xy_wrist_norm_aspect_v2"
LANDMARK_FEATURE_DIM = 42
LANDMARK_GEOM_V2_FEATURE_SCHEMA = "mediapipe_21_xy_geom_v2"
LANDMARK_GEOM_V2_FEATURE_DIM = 86

_FINGERTIP_INDICES = (4, 8, 12, 16, 20)
_FINGERTIP_PAIRS = (
    (4, 8),
    (4, 12),
    (4, 16),
    (4, 20),
    (8, 12),
    (8, 16),
    (8, 20),
    (12, 16),
    (12, 20),
    (16, 20),
)
_TIP_TO_MCP_PAIRS = ((4, 2), (8, 5), (12, 9), (16, 13), (20, 17))
_THUMB_TO_KNUCKLE_PAIRS = ((4, 5), (4, 9), (4, 13), (4, 17), (4, 10))
_JOINT_ANGLE_TRIPLETS = (
    # Thumb: CMC, MCP, IP
    (0, 1, 2),
    (1, 2, 3),
    (2, 3, 4),
    # Index: MCP, PIP, DIP
    (0, 5, 6),
    (5, 6, 7),
    (6, 7, 8),
    # Middle: MCP, PIP, DIP
    (0, 9, 10),
    (9, 10, 11),
    (10, 11, 12),
    # Ring: MCP, PIP, DIP
    (0, 13, 14),
    (13, 14, 15),
    (14, 15, 16),
    # Pinky: MCP, PIP, DIP
    (0, 17, 18),
    (17, 18, 19),
    (18, 19, 20),
)
_SPLAY_FINGER_RAYS = (
    (2, 4),   # thumb ray
    (5, 8),   # index ray
    (9, 12),  # middle ray
    (13, 16), # ring ray
    (17, 20), # pinky ray
)


def _extract_xy_point(point) -> tuple[float, float]:
    """Read (x, y) from either a MediaPipe Landmark object or a {x, y} dict."""
    if isinstance(point, dict):
        return float(point["x"]), float(point["y"])
    return float(point.x), float(point.y)


def normalize_hand_landmarks_xy(
    landmarks,
    image_width: float = 1.0,
    image_height: float = 1.0,
) -> np.ndarray:
    """Convert 21 MediaPipe hand landmarks into an aspect-ratio-consistent 42-dim vector."""
    if len(landmarks) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}")
    w = float(image_width)
    h = float(image_height)
    if w <= 0 or h <= 0 or not np.isfinite(w) or not np.isfinite(h):
        raise ValueError(f"image_width and image_height must be positive finite numbers, got ({w}, {h})")

    coords = np.array(
        [[px * w, py * h] for px, py in (_extract_xy_point(p) for p in landmarks)],
        dtype=np.float32,
    )
    rel = coords - coords[0]
    dists = np.linalg.norm(rel, axis=1)
    scale = float(np.max(dists))
    if scale < 1e-6:
        scale = 1.0
    normed = (rel / scale).reshape(-1).astype(np.float32)
    if normed.shape != (LANDMARK_FEATURE_DIM,) or not np.isfinite(normed).all():
        raise ValueError("Normalized landmark feature vector is invalid or non-finite.")
    return normed


def _safe_cos_angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Compute bounded cosine similarity in [-1, 1] with zero-length safety (no NaN/Inf)."""
    dot = np.sum(u * v, axis=-1)
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    denom = nu * nv
    cos_val = np.where(denom > 1e-8, dot / np.maximum(denom, 1e-8), 0.0)
    return np.clip(cos_val, -1.0, 1.0).astype(np.float32)


def extract_landmark_geometric_features_v2(features_xy_42: np.ndarray) -> np.ndarray:
    """Build the 86-dim v2 geometric landmark feature vector from 42-dim normalized (x, y)."""
    arr = np.asarray(features_xy_42, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        if arr.shape != (LANDMARK_FEATURE_DIM,):
            raise ValueError(f"Expected shape ({LANDMARK_FEATURE_DIM},), got {arr.shape}")
        xy_2d = arr.reshape(1, LANDMARK_FEATURE_DIM)
    elif arr.ndim == 2:
        if arr.shape[1] != LANDMARK_FEATURE_DIM:
            raise ValueError(f"Expected shape (N, {LANDMARK_FEATURE_DIM}), got {arr.shape}")
        xy_2d = arr
    else:
        raise ValueError(f"Expected 1D or 2D array, got ndim={arr.ndim}")

    pts = xy_2d.reshape(-1, 21, 2)  # (N, 21, 2)

    # Block B: 10 pairwise fingertip distances
    tip_pair_dists = [
        np.linalg.norm(pts[:, a, :] - pts[:, b, :], axis=-1)
        for a, b in _FINGERTIP_PAIRS
    ]
    # Block C1: 5 fingertip-to-wrist distances
    tip_wrist_dists = [
        np.linalg.norm(pts[:, tip, :] - pts[:, 0, :], axis=-1)
        for tip in _FINGERTIP_INDICES
    ]
    # Block C2: 5 fingertip-to-MCP distances
    tip_mcp_dists = [
        np.linalg.norm(pts[:, tip, :] - pts[:, mcp, :], axis=-1)
        for tip, mcp in _TIP_TO_MCP_PAIRS
    ]
    # Block C3: 5 thumb-tip to knuckle distances
    thumb_knuckle_dists = [
        np.linalg.norm(pts[:, a, :] - pts[:, b, :], axis=-1)
        for a, b in _THUMB_TO_KNUCKLE_PAIRS
    ]
    # Block D: 15 joint bend cosines at vertex b for triplet (a, b, c)
    joint_cosines = [
        _safe_cos_angle(pts[:, a, :] - pts[:, b, :], pts[:, c, :] - pts[:, b, :])
        for a, b, c in _JOINT_ANGLE_TRIPLETS
    ]
    # Block E: 4 adjacent inter-finger splay cosines between MCP->TIP rays
    rays = [pts[:, tip, :] - pts[:, mcp, :] for mcp, tip in _SPLAY_FINGER_RAYS]
    splay_cosines = [_safe_cos_angle(rays[i], rays[i + 1]) for i in range(len(rays) - 1)]

    geom_block = np.stack(
        tip_pair_dists + tip_wrist_dists + tip_mcp_dists + thumb_knuckle_dists + joint_cosines + splay_cosines,
        axis=1,
    ).astype(np.float32)

    out = np.concatenate([xy_2d.astype(np.float32), geom_block], axis=1)
    if out.shape[1] != LANDMARK_GEOM_V2_FEATURE_DIM or not np.isfinite(out).all():
        raise ValueError(f"Invalid v2 geometric feature matrix: shape={out.shape}")
    return out[0] if single else out


def normalize_hand_landmarks_geom_v2(
    landmarks,
    image_width: float = 1.0,
    image_height: float = 1.0,
) -> np.ndarray:
    """Convert 21 landmarks (MediaPipe objects or {x, y} dicts) directly to 86-dim v2."""
    xy_42 = normalize_hand_landmarks_xy(landmarks, image_width=image_width, image_height=image_height)
    return extract_landmark_geometric_features_v2(xy_42)
