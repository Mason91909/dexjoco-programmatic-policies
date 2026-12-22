"""单条人类示教引导的双臂微波炉操作。使用腕相机、机器人本体和既有手眼标定。"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

LOOK = 55
FRAMES = {LOOK: ("wrist_right",)}


def camera(q, cal):
    mount = Rotation.from_quat(np.roll(q[3:7], -1)) * Rotation.from_euler("z", np.pi)
    cam = mount * Rotation.from_quat(np.roll(cal["camera_quat_wxyz"], -1))
    eye = q[:3] + mount.apply(cal["camera_offset_m"])
    focal = 320 / np.tan(np.deg2rad(cal["fov_y_deg"] / 2))
    return eye, cam, focal


def edge_row(frame, weight=None):
    # 从整幅图寻找强水平亮边，连续窗降低边界截断对检测的影响。
    bright = np.maximum(np.diff(frame.astype(np.float32).mean(axis=-1), axis=0), 0)
    bright *= np.hanning(len(bright))[:, None]
    if weight is None:
        weight = bright[np.argmax(bright.sum(axis=1))]
    row = (bright * weight).sum(axis=1).argmax()
    return float(row), weight


def ortho(image, q, center, pitch, n, cal):
    # 以多视角恢复的纹理中心为原点，将图像重采样到局部水平平面。
    eye, cam, focal = camera(q, cal)
    v, u = np.indices((n, n))
    xyz = center + pitch * np.stack([n // 2 - v, n // 2 - u, v * 0], axis=-1)
    r = (xyz - eye) @ cam.as_matrix()
    uv = cal["principal_px"] + focal * np.stack([-r[..., 0], r[..., 1]], axis=-1) / r[..., 2, None]
    return cv2.remap(image, uv.astype(np.float32), None, cv2.INTER_LINEAR)


def color_edges(image):
    # 归一化色差再去掉慢变分量，尽量降低光照和背景颜色变化的影响。
    r, g, _b = cv2.split(image.astype(np.float32))
    red = (r - g) / (r + g + 1)
    return cv2.GaussianBlur(red, (0, 0), 1) - cv2.GaussianBlur(red, (0, 0), 5)


def register(rgb, wrist, dz, model, cal):
    center, ref = model["center"], model["pose"]
    eye, _, focal = camera(ref, cal)
    # 按示教的观察距离和相机焦距决定栅格尺度。模板范围由自动分割结果生成。
    pitch = 2 * np.linalg.norm(center - eye) / focal
    n = rgb.shape[0] // 2 + 1
    source = ortho(model["right"], ref, center, pitch, n, cal)
    mask = ortho(model["mask"].astype("uint8"), ref, center, pitch, n, cal)
    dest = ortho(rgb, wrist, center + [0, 0, dz], pitch, n, cal)
    pixels = np.argwhere(mask) - n // 2
    radius = int(np.ceil(np.linalg.norm(pixels, axis=1).max()))
    width = 2 * radius + 1
    if width > n:
        raise ValueError("示教颜色前景超出重采样范围")
    # 仅匹配由该示教检测出的前景。中心取恢复出的三维点，旋转围绕竖直方向。
    ref_map = color_edges(source) * cv2.dilate(mask, np.ones((5, 5), np.uint8))
    target = color_edges(dest)
    crop = slice(n // 2 - radius, n // 2 + radius + 1)
    template = ref_map[crop, crop]
    best = (-np.inf, 0, 0, 0)
    for angle in range(-90, 91, 2):
        mat = cv2.getRotationMatrix2D((radius, radius), angle, 1.0)
        patch = cv2.warpAffine(template, mat, (width, width))
        score = cv2.matchTemplate(target, patch, cv2.TM_CCORR_NORMED)
        _, value, _, (x, y) = cv2.minMaxLoc(score)
        if value > best[0]:
            best = value, x, y, angle
    value, x, y, angle = best
    move = pitch * np.array([n // 2 - radius - y, n // 2 - radius - x, 0.0])
    return move, np.deg2rad(angle), value


def plan(obs, cal, model):
    # 只估计相对于参考场景的高度变化。无需绝对台面高度、炉腔位置和工件尺寸。
    reference, weight = edge_row(model["left"])
    row, _ = edge_row(obs["wrist_left"], weight)
    dz = float((row - reference) * model["slope"])
    cmd = model["action"].copy()
    t = np.arange(len(cmd))
    cmd[:, 24] += np.minimum(t / LOOK, 1) * dz
    yield from cmd[:LOOK]

    delta, yaw, quality = register(obs["wrist_right"], obs["state"][:7], dz, model, cal)
    if not np.isfinite(quality) or quality <= 0:
        return
    # 根据抓取和搬运阶段逐渐切换坐标。离开取物区后只保留高度修正。
    grasp = int(model["grasp"])
    enter = grasp + np.argmax(cmd[grasp:, 1])
    blend = np.interp(t, [LOOK, (LOOK + 2 * grasp) / 3, grasp, (grasp + enter) / 2], [0, 1, 1, 0])
    turn = Rotation.from_rotvec(np.outer(blend, [0, 0, yaw]))
    pivot = model["center"]
    cmd[:, :3] = pivot + turn.apply(cmd[:, :3] - pivot) + blend[:, None] * delta
    cmd[:, 2] += np.clip((t - LOOK) / (grasp - LOOK), 0, 1) * dz
    cmd[:, 3:6] = (turn * Rotation.from_rotvec(cmd[:, 3:6])).as_rotvec()
    yield from cmd[LOOK:]
