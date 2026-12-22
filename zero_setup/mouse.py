"""腕部主动观察、无尺度先验的圆垫和滚轮定位、三指推移。

唯一外部标定是机器人自带的腕相机内外参。已知手部连杆尺寸用于
本体正运动学和规划。观察阶段不接触桌面，多视角基线由实测腕位姿给出。
"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

FRAMES = {step: ("wrist",) for step in (20, 40, 50, 60, 70, 90, 100)}
# 三段中指的关节中心距及末段到指腹中心长度、指腹半径、相邻指根间距。
LINKS = np.array([0.054, 0.0384, 0.019])
TIP = 0.012
SPACING = 0.0435


def _camera(q, cal, height):
    """由手眼标定及机器人本体读数计算光心和射线，不读取场景相机信息。"""
    mount = R.from_quat(q[3:7], scalar_first=True) * R.from_quat([0, 0, 0, 1], scalar_first=True)
    origin = q[:3] + mount.apply(cal["camera_offset_m"])
    view = mount * R.from_quat(cal["camera_quat_wxyz"], scalar_first=True)
    focal = 0.5 * height / np.tan(np.deg2rad(cal["fov_y_deg"]) / 2)

    def rays(pixels):
        uv = (pixels - cal["principal_px"]) / [focal, -focal]
        q_world = view.apply(np.column_stack([uv, -np.ones(len(uv))]))
        if np.any(q_world[:, 2] >= -0.05):
            return None
        # 参数为相对光心的竖直落差，单位落差对应以下水平位移。
        return q_world[:, :2] / -q_world[:, 2, None]

    return origin, rays


def _pad_ray(img, rays, *, with_radius=False):
    """把圆弧投到相对光心下降一个单位的平面。圆心射线与实际半径无关。"""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (126, 130, 35), (169, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = []
    for contour in contours:
        if cv2.contourArea(contour) < 0.01 * h * w:
            continue
        pixels = contour[:, 0]
        visible = pixels[((pixels >= 3) & (pixels < [w - 3, h - 3])).all(axis=1)]
        if len(visible) < 0.15 * h:
            continue
        points = rays(visible)
        if points is None:
            continue
        x, y, d = np.linalg.lstsq(
            np.c_[2 * points, np.ones(len(points))], (points**2).sum(axis=1), rcond=None
        )[0]
        radius = np.sqrt(max(d + x * x + y * y, 0))
        residual = np.linalg.norm(points - [x, y], axis=1) - radius
        if radius > 0 and np.median(np.abs(residual)) < 0.003:
            candidates.append(np.array([x, y, radius] if with_radius else [x, y]))
    return candidates[0] if len(candidates) == 1 else None


def _wheel_ray(img, rays):
    """找被明亮面板包围的深色小滚轮，不使用其物理尺寸或固定像素位置。"""
    light = img.max(axis=2)
    ref = np.percentile(light, 99)
    if ref < 45:
        return None
    for fraction in (0.705, 0.8, 0.6):
        _, labels, stats, centers = cv2.connectedComponentsWithStats(
            (light < fraction * ref).astype(np.uint8)
        )
        found = []
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if not (3 < w < 0.08 * img.shape[1] and 0.55 * w < h < 3 * w and area >= 0.5 * w * h):
                continue
            margin = max(2, round(0.4 * w))
            if min(x, y, img.shape[1] - x - w, img.shape[0] - y - h) < margin:
                continue
            region = np.s_[y - margin : y + h + margin, x - margin : x + w + margin]
            core = labels[region] == i
            dark = np.median(light[region][core])
            white = np.percentile(img[region][~core].min(axis=1), 25)
            if white > max(0.62 * ref, 1.17 * dark):
                found.append(centers[i])
        if len(found) == 1:
            direction = rays(np.asarray(found))
            if direction is not None:
                return direction[0]
    return None


def triangulate(observations):
    """多视角解 x,y = 光心水平坐标 + (光心高度 - 未知高度) * 射线。

    先用各对射线提议高度，剔除误匹配后用所有内点最小二乘求解。
    """
    if len(observations) < 3:
        return None
    origins, rays = map(np.array, zip(*observations))
    intercepts = origins[:, :2] + rays * origins[:, 2:]
    candidates = []
    for i in range(len(rays)):
        for j in range(i):
            change = rays[i] - rays[j]
            norm2 = change @ change
            if norm2 < 0.01:
                continue
            z = ((intercepts[i] - intercepts[j]) @ change) / norm2
            projected = intercepts - z * rays
            diff = np.linalg.norm(projected - 0.5 * (projected[i] + projected[j]), axis=1)
            candidates.append((int((diff < TIP / 2).sum()), -np.median(diff), diff < TIP / 2))
    if not candidates:
        return None
    n, _, keep = max(candidates, key=lambda v: v[:2])
    if n < 3 or n <= len(rays) / 2:
        return None
    vec = rays[keep] - rays[keep].mean(0)
    xy0 = intercepts[keep]
    z = (vec * (xy0 - xy0.mean(0))).sum() / (vec**2).sum()
    if z >= origins[keep, 2].min():
        return None
    return np.r_[(xy0 - z * rays[keep]).mean(0), z]


def _finger(q):
    """用腕部和四个中指实测关节角计算指腹中心。"""
    bends = np.cumsum(q[12:15])
    reach = LINKS @ np.sin(bends)
    offset = [0.0671 + LINKS @ np.cos(bends), -np.sin(q[11]) * reach, 0.03 + np.cos(q[11]) * reach]
    return q[:3] + R.from_quat(q[3:7], scalar_first=True).apply(offset)


def plan(obs, cal, model, *, finish=None):
    """主动观察阶段只移动腕部，推移阶段用中指位置反馈。"""
    initial = obs["state"].copy()
    home = np.r_[initial[:3], R.from_quat(initial[3:7], scalar_first=True).as_rotvec(), initial[7:]]
    pad_views, wheel_views, radii = [], [], []
    # 从起始位向两个不同方向采样，用实测相机运动建立米制基线。
    # 首帧只检查是否看见目标垫。等手腕开始移动再进行多视角匹配。
    _, rays = _camera(initial, cal, obs["wrist"].shape[0])
    if _pad_ray(obs["wrist"], rays) is None:
        return
    for t in range(100):
        a = home.copy()
        a[:3] += [-0.19, 0 if t < 50 else -0.21, 0]
        yield a
        if t + 1 in FRAMES:
            image = obs["wrist"]
            origin, rays = _camera(obs["state"], cal, image.shape[0])
            pad_ray = _pad_ray(image, rays, with_radius=True)
            wheel_ray = _wheel_ray(image, rays)
            if pad_ray is not None:
                pad_views.append((origin, pad_ray[:2]))
                radii.append((origin[2], pad_ray[2]))
            if wheel_ray is not None:
                wheel_views.append((origin, wheel_ray))

    pad, wheel = triangulate(pad_views), triangulate(wheel_views)
    for _ in range(70):
        yield home.copy()
    if pad is None or wheel is None or wheel[2] <= pad[2]:
        return

    tilt = np.pi / np.sqrt(2.0)
    posture = np.r_[tilt, tilt, 0, [0, 0.72, 0.9, 0.2] * 3, 0.3, 0.5, 1, 1]
    # 选择指掌横向可达范围内、到垫心轨迹最直的推移线。
    # 滚轮投影必须落在三指横向覆盖带内，整个过程无需推断鼠标中心。
    lateral = R.from_rotvec(posture[:3]).apply([0.0, 1.0, 0.0])[:2]
    half_span = SPACING + TIP + np.sin(np.deg2rad(5)) * (LINKS @ np.cos(np.cumsum(posture[4:7])))
    shift = np.clip((pad[:2] - wheel[:2]) @ lateral, -half_span, half_span)
    contact = wheel[:2] + shift * lateral
    distance = np.linalg.norm(pad[:2] - contact)
    if distance < TIP or wheel[2] - pad[2] > LINKS.sum():
        return
    direction = (pad[:2] - contact) / distance
    start = contact - LINKS[:2].sum() * direction

    def step(goal):
        q = obs["state"]
        delta = np.clip(2 * (goal - _finger(q)), -0.15, 0.15)
        return np.r_[q[:3] + delta, posture]

    # 用手指长度留出抬手距离。接触时瞄准观测滚轮与垫面之间的中间高度。
    origin = _finger(obs["state"])
    for xy, z, n in [
        (origin[:2], pad[2] + 1.25 * LINKS.sum(), 50),
        (start, pad[2] + LINKS.sum(), 65),
        (start, wheel[2], 42),
    ]:
        goal = np.r_[xy, z]
        for _ in range(n):
            yield step(goal)
    stroke = np.linalg.norm(pad[:2] - start)
    stride = TIP / 5
    if finish is not None:
        # 只使用当前多视角估计的半径。不接收物体状态、接触或计分信号。
        radius = np.median([(camera_z - pad[2]) * r for camera_z, r in radii])
        yield from finish(step, start, direction, stroke, stride, radius, wheel[2], pad[2])
        return
    for i in range(int(np.ceil(stroke / stride)) + 60):
        yield step(np.r_[start + min(i * stride, stroke) * direction, (wheel[2] + pad[2]) / 2])
