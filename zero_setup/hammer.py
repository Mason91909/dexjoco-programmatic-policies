"""敲钉子。单条演示重定向，只接收腕部 RGB 和本体。"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

FRAMES = {t: ("wrist",) for t in [24, 28, 32, 36]}


def pose(q):
    return np.r_[q[:3], Rot.from_quat(np.roll(q[3:7], -1)).as_rotvec()]


def ray(state, uv, cal):
    # 机器人法兰与安装座绕局部 Z 轴相差半圈。仅使用硬件手眼参数。
    wrist = Rot.from_rotvec(state[3:6]) * Rot.from_rotvec([0, 0, np.pi])
    cam = wrist * Rot.from_quat(np.roll(cal["camera_quat_wxyz"], -1))
    eye = state[:3] + wrist.apply(cal["camera_offset_m"])
    xy = (np.asarray(uv) - cal["principal_px"]) / 320 * np.tan(np.deg2rad(cal["fov_y_deg"] / 2))
    return eye, cam.apply([xy[0], -xy[1], -1])


def project(state, uv, height, cal):
    eye, d = ray(state, uv, cal)
    return eye + (height - eye[2]) / d[2] * d


def normalized(img):
    # 首帧上方背景校正光照色偏。
    h, w = img.shape[:2]
    ref = np.median(img[h // 5 : h // 3, w // 3 : 2 * w // 3], axis=(0, 1))
    return img.astype(np.float32) / np.maximum(ref, 1.0)


def nail(img, model):
    """按示教提供的颜色样本分割圆帽和杆。连通区的宽度、高度均从新图中推断。"""
    h, w = img.shape[:2]
    cx, cy = model["center"]
    y0, y1 = int(cy - h * 0.15), int(cy + h * 0.20)
    x0, x1 = int(cx - w * 0.25), int(cx + w * 0.25)
    color = normalized(img)[y0:y1, x0:x1]
    color = cv2.GaussianBlur(color, (3, 3), 0.9)

    def match(reference):
        # 允许亮度变化，保留色度差异。
        d = color - reference
        d = d - 0.53 * d.mean(axis=-1, keepdims=True)
        return np.exp(-np.sum(d * d, axis=2) / 0.011)

    cap, stem = match(model["cap"]), match(model["stem"])
    # 多个色度阈值下寻找偏横向、下方带竖杆的圆帽候选。
    best, uv = 0.0, np.array(model["center"])
    for cut in (0.28, 0.5, 0.7):
        _, _, stats, _ = cv2.connectedComponentsWithStats((cap > cut).astype("uint8"))
        for x, y, a, b, area in stats[1:]:
            if a < b or b < 3 or a > 4 * b or area < 0.33 * a * b:
                continue
            mid = x + a // 2
            v = y + b // 2
            if mid < a or mid + a >= cap.shape[1] or v + a * 2 >= cap.shape[0]:
                continue
            body = stem[y + b : y + b + a, mid - a // 5 : mid + a // 5 + 1]
            rim = stem[y + b : y + b + a, np.r_[mid - a : mid - a // 3, mid + a // 3 : mid + a]]
            score = np.sqrt(area) * cap[y : y + b, x : x + a].mean() * (body.mean() - rim.mean())
            if score > best:
                best, uv = score, np.array([mid + x0, v + y0])
    return uv


def edge(img, row):
    # 初始图左右两侧背景的横向明暗分界。取相邻像素梯度，不指定物理位置。
    h, w = img.shape[:2]
    lo, hi = int(row - 0.06 * h), int(row + 0.06 * h)
    bands = img[lo:hi, np.r_[0 : w // 5, 4 * w // 5 : w]].astype(float)
    g = np.abs(np.diff(bands, axis=0)).mean((1, 2))
    return lo + g.argmax() + 0.5


def line(img):
    """从腕部多帧里寻找斜向长条上的平行纹理。"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    segments = cv2.createLineSegmentDetector().detect(gray)[0]
    if segments is None:
        return None
    x1, y1, x2, y2 = segments.reshape(-1, 4).T
    length = np.hypot(x2 - x1, y2 - y1)
    angle = np.rad2deg(np.arctan2(y2 - y1, x2 - x1)) % 180
    h, w = gray.shape
    valid = (angle > 4) & (angle < 58)
    valid &= (np.minimum(y1, y2) > h * 0.27) & (np.minimum(x1, x2) > w * 0.18)
    if valid.sum() < 2:
        return None
    valid &= length >= np.quantile(length[valid], 0.75)
    hist = np.histogram(angle[valid], bins=np.arange(0, 62), weights=length[valid] ** 2)[0]
    peak = (hist[:-2] + hist[1:-1] + hist[2:]).argmax() + 1.5
    valid &= np.abs(angle - peak) < 2.6
    theta = np.deg2rad(np.average(angle[valid], weights=length[valid] ** 2))
    x = np.minimum(x1, x2)[valid]
    y = np.where(x1 < x2, y1, y2)[valid]
    u = np.percentile(x, 15)
    v = np.median(y - np.tan(theta) * (x - u))
    return np.r_[u, v, theta]


def measure(samples, cal, model, dz):
    s0, img0 = samples[0]
    p = project(s0, nail(img0, model), model["depth_n"] + dz, cal)
    handles = []
    for s, img in samples[1:]:
        feature = line(img)
        if feature is None:
            continue
        u, v, a = feature
        h = model["depth_h"] + dz
        base = project(s, [u, v], h, cal)
        direction = project(s, [u + np.cos(a), v + np.sin(a)], h, cal) - base
        yaw = np.arctan2(direction[1], direction[0]) % (2 * np.pi)
        handles.append(np.r_[base, yaw])
    if not handles:
        return None
    return np.r_[np.median(handles, axis=0), p]


def plan(obs, cal, model):
    seq = model["cmd"]
    samples = [(pose(obs["state"]), obs["wrist"].copy())]
    prev = 0
    for t in FRAMES:
        yield from seq[prev:t]
        samples.append((pose(obs["state"]), obs["wrist"].copy()))
        prev = t

    # 通过同一背景边界的角度变化估计竖直平移，比例尺从原示教运动视差获得。
    s0, frame = samples[0]
    row = edge(frame, model["edge_row"])
    _, d = ray(s0, [cal["principal_px"][0], row], cal)
    dh = model["span"] * (d[2] / d[0] - model["slope"])
    ref = model["ref"]
    cur = measure(samples, cal, model, dh)
    if cur is None:
        cur = ref
    yaw = np.clip(cur[3] - ref[3], -0.34, 0.34)
    delta = np.clip(cur[:3] - ref[:3], -0.17, 0.17)
    shift = np.clip(cur[4:] - ref[4:], -0.13, 0.13)
    gr = int(model["gr"])
    t1 = int(model["transfer"])
    # 接近抓握时按锤柄平移、转动，抬腕后逐渐切换到钉帽坐标。
    for i in range(prev, t1):
        b = seq[i].copy()
        fade = np.clip((i - gr - 21) / 37, 0, 1)
        w = np.clip((i - prev + 1) / 6, 0, 1) * (1 - fade)
        turn = Rot.from_rotvec([0, 0, yaw * w])
        b[:3] = ref[:3] + turn.apply(b[:3] - ref[:3]) + w * delta + fade * shift
        b[3:6] = (turn * Rot.from_rotvec(b[3:6])).as_rotvec()
        yield b

    # 击打行程与搜索步幅按人类下挥的手腕行程比例确定，闭环仅依赖实测腕位。
    goal = model["strike"][:3] + shift
    b = seq[t1].copy()
    b[3:6] = model["strike"][3:6]
    amplitude = model["swing"]
    for i in range(16):
        theta = i * 2.4
        p = goal + amplitude * 0.065 * np.sqrt(i) * np.array([np.sin(theta), np.cos(theta), 0])
        for offset, count, limit in ((0.5, 30, 0.18), (-0.24, 20, 0.21)):
            target = p + [0, 0, offset * amplitude]
            for _ in range(count):
                wrist = obs["state"][:3]
                b[:3] = wrist + np.clip(2.0 * (target - wrist), -limit, limit)
                yield b.copy()
