"""用手眼运动恢复尺度，从一条旧示教自动提取可见的销和孔座轮廓。"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

FRAMES = {45: ("wrist_left", "wrist_right")}


class View:
    def __init__(self, image, tcp, cal):
        self.rgb = image
        mount = R.from_quat(tcp[3:7], scalar_first=True) * R.from_euler("z", np.pi)
        self.m = (mount * R.from_quat(cal["camera_quat_wxyz"], scalar_first=True)).as_matrix()
        self.eye = tcp[:3] + mount.apply(cal["camera_offset_m"])
        self.f = 320 / np.tan(np.deg2rad(cal["fov_y_deg"] / 2))
        self.c = np.array(cal["principal_px"])

    def ratio(self, uv):
        # 假设工作面水平，像素对应的水平距离除以垂直距离，与实际桌高无关。
        a = (uv - self.c) * [1 / self.f, -1 / self.f]
        d = a @ self.m[:, :2].T - self.m[:, 2]
        return -d[..., :2] / d[..., 2:]

    def project(self, xy, h):
        d = (xy - self.eye[:2]) @ self.m[:2, :] + (h - self.eye[2]) * self.m[2]
        return self.c + d[..., :2] * [-self.f, self.f] / d[..., 2:]

    def edge(self):
        # 远沿平行于机器人基座的 Y 轴，纵向扫描寻找横跨视野的最近一条长边。
        v0 = np.arange(0.2 * 640, 0.90 * 640, 0.5)
        u0 = np.linspace(25, 615, 250)
        g = self.ratio(np.c_[v0 * 0 + self.c[0], v0])[:, 0]
        # 投影长边，求每条射线的图像行号。
        p = self.m[0] + g[:, None] * self.m[2]
        v = (
            self.c[1] + ((u0[None, :] - self.c[0]) * p[:, :1] - self.f * p[:, 2:]) / p[:, 1:2]
        ).astype("f")
        u = np.broadcast_to(u0, v.shape).astype("f")

        def scan(offset):
            return cv2.remap(
                self.rgb, u, v + offset, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            ).astype(float)

        contrast = np.linalg.norm(scan(1) - scan(-1), axis=2)
        score = np.median(contrast, axis=1)
        return v0, g, score


def edge_ratio(camera):
    # 两条最显著的横线对应背景边界与近处工作面。对靠近相机的边缘做亚像素定位。
    v, g, s = camera.edge()
    a = int(s.argmax())
    b = int(np.argmax(np.where(abs(v - v[a]) > 12, s, -1)))
    j = max(a, b)
    idx = np.clip(np.arange(j - 3, j + 4), 0, len(v) - 1)
    w = np.maximum(s[idx] - np.min(s[idx]), 0)
    return np.average(g[idx], weights=w + 1e-6)


def triangulate(views):
    # 联立 edge_x = eye_x + g * (eye_z - surface_z)，位置、高度都是未知量。
    ratios = np.array([edge_ratio(view) for view in views])
    eye = np.stack([v.eye for v in views])
    b = eye[:, 0] + ratios * eye[:, 2]
    a = np.c_[np.ones(len(b)), ratios]
    if np.ptp(ratios) < 1e-3:
        raise ValueError("insufficient baseline")
    x, h = np.linalg.lstsq(a, b, rcond=None)[0]
    return x, h


def patch(cam, h, focus):
    # 工作区以示教抓取腕位为中心。网格步距 1 mm，半幅为 300 个网格。
    r, c = np.mgrid[-300:301, -300:301]
    uv = cam.project(focus - np.stack([r, c], axis=-1) * 0.001, h).astype("f")
    im = cv2.remap(cam.rgb, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ok = ((uv > 2) & (uv < 637)).all(axis=-1)
    return im, ok


def peg_template(image, valid, depth_mm):
    # 从示教的颜色对比分出长销，自动测表观长、宽、主轴和投影中心。
    red, _, blue = cv2.split(image.astype("f"))
    contrast = (red - blue) / (red + blue + 1)
    channel = cv2.normalize(contrast, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    _, msk = cv2.threshold(channel, 0, 255, cv2.THRESH_OTSU)
    msk[~valid] = 0
    cs = cv2.findContours(msk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    uv, (w, l), ang = cv2.minAreaRect(max(cs, key=cv2.contourArea))
    if w > l:
        w, l = l, w
        ang -= 90
    heading = (-ang + 90) % 180 - 90
    # 圆柱半径使投影平面高于工作面，解投影缩放的自洽条件。
    scale = depth_mm / (depth_mm + w / 2)
    r = w * scale / 2
    half = (l - w) * scale / 2
    a = np.linspace(-np.pi / 2, np.pi / 2, 16)
    v = np.linspace(-half, half, 42)
    u = np.full_like(v, r)
    shape = np.array(
        [
            np.r_[u, -u, r * np.sin(a), r * np.sin(a)],
            np.r_[v, v, half + r * np.cos(a), -half - r * np.cos(a)],
        ]
    )
    return np.r_[uv, heading], shape, r


def turn(uv, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s], [-s, c]]) @ uv


def gradient(image, valid):
    sm = cv2.GaussianBlur(image, (5, 5), 1.0)
    dx = cv2.Sobel(sm, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(sm, cv2.CV_32F, 0, 1)
    return np.sqrt((dx**2 + dy**2).mean(2)).clip(0, 190) * valid


def socket_template(image, valid, cam, focus, z):
    # 孔座近侧两个透孔与远侧一个透孔构成直角。由三者相对位置推断中心和偏航。
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray[~valid] = 0
    mask = (gray < np.percentile(gray[valid], 80) * 0.5).astype("uint8")
    contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    blobs = []
    for contour in contours:
        if len(contour) < 15:
            continue
        (u, v), (a, b), _ = cv2.fitEllipse(contour)
        if a / b > 0.50 and cv2.contourArea(contour) > a * b * 0.6:
            blobs.append([u, v, a, b])
    # 选大小相近，水平和纵向间隔接近、连线近似正交的 L 形三点。
    holes = np.array(sorted(blobs, key=lambda q: -q[2])[:15])
    candidates = []
    from itertools import permutations

    for i, j, k in permutations(range(len(holes)), 3):
        a, b, c = holes[[i, j, k]]
        ab = b[:2] - a[:2]
        ac = c[:2] - a[:2]
        if ab[0] <= abs(ab[1]) or -ac[1] <= abs(ac[0]):
            continue
        score = np.linalg.norm(ac - [ab[1], -ab[0]]) / np.linalg.norm(ab)
        score += np.std([a[3], b[3], c[3]]) / a[3]
        candidates.append((score, i, j, k))
    _, i, j, k = min(candidates)
    pair = holes[[i, j]]
    du, dv = pair[1, :2] - pair[0, :2]
    d = np.hypot(du, dv)
    deg = np.rad2deg(np.arctan2(-dv, du))
    uv = pair[:, :2].mean(0) - np.array([-dv, du]) / 2
    # 透孔近似圆形。根据视线方向及椭圆的长短轴差，估计底板遮挡的高度。
    oblique = np.linalg.norm(focus - (uv[::-1] - 300) / 1000 - cam.eye[:2]) / (cam.eye[2] - z)
    thickness = np.mean(pair[:, 3] - pair[:, 2]) / max(oblique, 0.1)
    # 从上方和侧面的可见直边自估底板半宽，避免用零件尺寸标定。
    dist = np.arange(int(d / 2) + 1, int(1.5 * d))
    tangent = np.linspace(-d / 2, d / 2, 50)
    x, y = np.meshgrid(dist, tangent)
    points = np.array([np.r_[-x, y, x].ravel(), np.r_[y, -x, y].ravel()])
    pixels = (uv[:, None] + turn(points, deg)).round().astype(int)
    grad = gradient(image, valid)
    weights = grad[pixels[1].clip(0, 600), pixels[0].clip(0, 600)].reshape(-1, len(dist)).mean(0)
    half = dist[weights.argmax()]
    scale = 1 - thickness / (1000 * (cam.eye[2] - z))
    half *= scale
    rad = pair[:, 3].mean() / 2 * scale
    b = d / 2 * scale
    v = np.linspace(-half, half, 38)
    u = np.full_like(v, half)
    angle = np.linspace(-np.pi, np.pi, 24, endpoint=False)
    shape = np.array(
        [
            np.r_[u, -u, v, b + rad * np.sin(angle), -b + rad * np.sin(angle)],
            np.r_[v, v, u, b + rad * np.cos(angle), b + rad * np.cos(angle)],
        ]
    )
    return np.r_[uv, deg], shape, thickness


def align(image, valid, shape, center, wide):
    # 在示教对应的局部工作区，粗到细拟合平面刚体运动。超出图像的点记零分。
    grad = gradient(image, valid)
    levels = (
        [(125, 55, 4, 6, 4.0), (11, 7, 1, 2, 2.2), (4, 2, 0.25, 0.5, 1.0)]
        if wide
        else [(12, 4, 1, 1, 2.0), (3, 2, 0.25, 0.5, 1.0)]
    )
    x, y = shape
    for width, span, da, step, sigma in levels:
        edge = cv2.GaussianBlur(grad, (0, 0), sigma)
        offsets = np.arange(-width, width + 0.01, step)
        u, v = np.meshgrid(center[0] + offsets, center[1] + offsets)
        yy, xx = np.rint(v).astype(int).ravel(), np.rint(u).astype(int).ravel()
        angles = np.arange(center[2] - span, center[2] + span + 0.01, da)
        c = np.cos(np.deg2rad(angles))[:, None]
        s = np.sin(np.deg2rad(angles))[:, None]
        dx = np.rint(c * x + s * y).astype(int)
        dy = np.rint(-s * x + c * y).astype(int)
        pad = int(np.max(np.abs([dx, dy]))) + 1
        data = np.pad(edge, pad)
        stride = data.shape[1]
        start = (yy + pad) * stride + (xx + pad)
        flat = data.ravel()
        scores = np.array(
            [flat[(start[:, None] + d).clip(0, len(flat) - 1)].mean(1) for d in dx + stride * dy]
        )
        m, i = np.unravel_index(np.argmax(scores), scores.shape)
        center = np.array([u.ravel()[i], v.ravel()[i], angles[m]])
    return center, scores[m, i]


def views(q, right, left, cal):
    return [View(right, q[:7], cal), View(left, q[7:14], cal)]


def reference(d, cal):
    # 仅从同一条示教最初运动的视差估计参考工作面和模板，一次完成。
    cams = []
    for j, t in enumerate([0, 10, 20, 30, 40, 50]):
        cams.extend(views(d["pose"][j], d["right_" + str(t)], d["left_" + str(t)], cal))
    _, z = triangulate(cams)
    result = {key: d[key] for key in ("cmd", "grasp", "episode")}
    for i, cam in enumerate(cams[:2]):
        focus = d["cmd"][d["grasp"][i], 22 * i : 22 * i + 2]
        im, valid = patch(cam, z, focus)
        if i == 0:
            center, shape, dz = peg_template(im, valid, (cam.eye[2] - z) * 1000)
        else:
            center, shape, dz = socket_template(im, valid, cam, focus, z)
        center[:2] = 300 + (center[:2] - 300) * (1 - dz / 1000 / (cam.eye[2] - z))
        center, _score = align(*patch(cam, z + dz / 1000, focus), shape, center, False)
        result[f"shape{i}"] = shape
        result[f"ref{i}"] = np.r_[center, z, dz / 1000]
    return result


def ramp(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def corrected(first, active, model):
    # 不传入原桌位置。先从本局的四条视线重新定位工作面，深度不合理时不再下探。
    try:
        _, height = triangulate(first + active)
    except ValueError:
        return
    cmd = model["cmd"].copy()
    t = np.arange(len(cmd))
    for i, cam in enumerate(active):
        k = 22 * i
        gr = int(model["grasp"][i])
        ref = model[f"ref{i}"]
        focus = cmd[gr, k : k + 2].copy()
        if not np.isfinite(height) or height >= cam.eye[2] or abs(height - ref[3]) > 0.25:
            return
        im, valid = patch(cam, height + ref[4], focus)
        estimate, score = align(im, valid, model[f"shape{i}"], ref[:3], True)
        if score < 5:
            return
        # 图像列对应 -Y，行对应 -X。每只手独立修正抓取，提起后回到示教配合。
        pivot = focus + (300 - ref[1::-1]) * 0.001
        delta = np.r_[(ref[1::-1] - estimate[1::-1]) * 0.001, height - ref[3]]
        wt = ramp((t - max(0, gr - 130)) / 40) * (1 - ramp((t - gr - 15) / 50))
        rot = R.from_rotvec(np.outer(wt, [0.0, 0.0, np.deg2rad(estimate[2] - ref[2])]))
        pos = cmd[:, k : k + 3]
        ori = cmd[:, k + 3 : k + 6]
        pivot = np.r_[pivot, ref[3]]
        pos[:] = pivot + rot.apply(pos - pivot) + wt[:, None] * delta
        ori[:] = (rot * R.from_rotvec(ori)).as_rotvec()
    yield from cmd


def plan(obs, cal, model):
    def capture():
        return views(obs["state"], obs["wrist_right"], obs["wrist_left"], cal)

    first = capture()
    home = model["cmd"][0]
    look = home.copy()
    # 相对起始腕姿后撤并靠拢，产生视差，同时避免零件被图像裁切。
    for offset, sign in [(0, -1), (22, 1)]:
        look[offset : offset + 3] += [-0.175, -sign * 0.20, 0]
    for t in range(45):
        yield home + (look - home) * ramp((t + 1) / 25.0)
    active = capture()
    for t in range(60):
        yield look + (home - look) * ramp((t + 1) / 25.0)
    yield from corrected(first, active, model)
