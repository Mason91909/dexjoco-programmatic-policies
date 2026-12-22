"""Extract hammer and nail references using wrist motion in one demonstration."""

import cv2
import numpy as np

from .hammer import FRAMES, edge, line, measure, normalized, pose, ray

EPISODE = 5
PAIR = (0, 17)
REQUIRED_FRAMES = {"wrist": PAIR + tuple(FRAMES)}


def detect_cap(frame, illuminant):
    # Find the most prominent cool, horizontal component in the lower half.
    col = frame / illuminant
    mask = (col.max(2) < 0.85) & (col.mean(2) > 0.30)
    mask &= (col[:, :, 1] > col[:, :, 0] * 0.93) & (col[:, :, 2] > col[:, :, 0] * 1.08)
    mask[: frame.shape[0] // 2] = False
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    x, y, w, h, _ = max(
        (r for r in stats[1:] if r[2] > r[3] and r[2] < 3 * r[3]), key=lambda r: r[-1]
    )
    return (x + w // 2, y + h // 2), h


def background_corner(img):
    # Use the high endpoint of a long background edge for parallax.
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    seg = cv2.createLineSegmentDetector().detect(gray)[0].reshape(-1, 4)
    x, y, u, v = seg.T
    valid = (x > u) & (y < v) & (y > img.shape[0] // 3) & (v - y < x - u)
    x, y, _, _ = max(seg[valid], key=lambda r: r[0] - r[2])
    return (x, y)


def triangulate(s, features, cal):
    # Minimize squared distance to all viewing rays.
    mats, obs = [], []
    for i, uv in features.items():
        eye, d = ray(s[i], uv, cal)
        perp = np.eye(3) - np.outer(d, d) / (d @ d)
        mats.append(perp)
        obs.append(perp @ eye)
    p, _, rank, _ = np.linalg.lstsq(np.vstack(mats), np.concatenate(obs), rcond=None)
    if rank != 3:
        raise ValueError("Insufficient demo parallax")
    return p


def fit(action, state, frames, cal):
    s = np.array([pose(q) for q in state])
    images = frames["wrist"]
    # Sample local chromaticity around the nail head and stem.
    rgb = normalized(images[0])

    def sample(uv):
        x, y = uv
        return np.median(rgb[y - 2 : y + 3, x - 2 : x + 3], axis=(0, 1))

    h, w = rgb.shape[:2]
    light = np.median(images[0][h // 5 : h // 3, w // 3 : 2 * w // 3], axis=(0, 1))
    caps = {i: detect_cap(images[i], light) for i in PAIR}
    uv, dia = caps[0]
    rod = (uv[0], uv[1] + dia)
    handle = {i: line(images[i])[:2] for i in FRAMES}
    model = {
        "episode": EPISODE,
        "center": np.array(uv),
        "cap": sample(uv),
        "stem": sample(rod),
        "depth_n": triangulate(s, {i: pair[0] for i, pair in caps.items()}, cal)[2],
        "depth_h": triangulate(s, handle, cal)[2],
    }
    # Use the background edge to estimate vertical displacement.
    far = triangulate(s, {i: background_corner(images[i]) for i in FRAMES}, cal)
    row = edge(images[0], h // 2)
    eye, d = ray(s[0], [cal["principal_px"][0], row], cal)
    model.update(edge_row=row, span=far[0] - eye[0], slope=d[2] / d[0])
    samples = [(s[i], images[i]) for i in [0, *FRAMES]]
    model["ref"] = measure(samples, cal, model, 0)
    if model["ref"] is None:
        raise ValueError("Could not detect the hammer handle in the demo")
    # Derive grasp and swing timing from measured wrist height.
    gr = np.argmin(s[: len(s) // 2, 2])
    peak = gr + np.argmax(s[gr:, 2])
    strike = peak + np.flatnonzero(s[peak:, 2] < 0.6 * s[gr, 2] + 0.4 * s[peak, 2])[0]
    transfer = strike - 30
    model.update(
        gr=gr,
        transfer=transfer,
        strike=s[strike],
        swing=s[peak, 2] - s[strike, 2],
        cmd=action[: transfer + 1].copy(),
    )
    return model
