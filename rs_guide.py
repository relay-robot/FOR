"""
Coarse aiming with the RealSense (colour + depth) when the wrist camera does not see the cube.

No calibration and no marker: the arm opens and closes the gripper, and what changed in the RealSense picture is the
gripper. Seen at several known poses, that fixes the camera relative to the arm; then the cube converts directly.
"""
import math

import cv2
import numpy as np

import config as C


class RealSense:
    def __init__(self):
        import pyrealsense2 as rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        profile = self.pipe.start(cfg)
        self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        self.intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        for _ in range(15):
            self.pipe.wait_for_frames(5000)

    def read(self):
        """(colour BGR, depth in metres) after dropping old frames."""
        for _ in range(6):
            frames = self.pipe.wait_for_frames(5000)
        frames = self.align.process(frames)
        return (np.asanyarray(frames.get_color_frame().get_data()).copy(),
                np.asanyarray(frames.get_depth_frame().get_data()) * self.scale)

    def point(self, mask, depth):
        """3D position (camera frame, m) of the pixels in mask: median depth, through the mask's centre."""
        good = mask.astype(bool) & (depth > 0.07) & (depth < 1.2)
        if good.sum() < 40:
            return None
        rows, cols = np.nonzero(good)
        z = float(np.median(depth[good]))
        u, v = float(np.median(cols)), float(np.median(rows))
        return np.array([(u - self.intr.ppx) / self.intr.fx * z, (v - self.intr.ppy) / self.intr.fy * z, z]), (u, v)

    def close(self):
        self.pipe.stop()


def cube_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 150, 60), (9, 255, 255)) | cv2.inRange(hsv, (170, 150, 60), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 80 and
                  0.5 < stats[i, cv2.CC_STAT_WIDTH] / stats[i, cv2.CC_STAT_HEIGHT] < 2.0]      # a cube, not a cup
    if not candidates:
        return None
    return (labels == max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])).astype(np.uint8)


def locate_gripper(camera, move, pose):
    """3D position of the gripper at `pose` = (pan, reach, height)."""
    move(*pose, grip=C.GRIP_OPEN, seconds=0.8)
    open_frame, open_depth = camera.read()
    move(*pose, grip=5.0, seconds=0.5)
    shut_frame, _ = camera.read()
    move(*pose, grip=C.GRIP_OPEN, seconds=0.5)
    diff = cv2.cvtColor(cv2.absdiff(open_frame, shut_frame), cv2.COLOR_BGR2GRAY)
    mask = cv2.morphologyEx((diff > 30).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    found = camera.point((labels == biggest) & (diff > 30), open_depth)
    return None if found is None else found[0]


def arm_point(pan, reach, height, side=1.0):
    """Fingertips in the arm's own frame: x forward, y to the left, z up (pan + = to the right when side = 1)."""
    return np.array([reach * math.cos(math.radians(pan)), -side * reach * math.sin(math.radians(pan)), height])


def fit(camera_points, arm_points):
    """Rotation R and shift t with arm = R @ camera + t (Kabsch), and the typical leftover error (m)."""
    c, a = np.array(camera_points), np.array(arm_points)
    h = (c - c.mean(0)).T @ (a - a.mean(0))
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    t = a.mean(0) - r @ c.mean(0)
    return r, t, float(np.sqrt(((c @ r.T + t - a) ** 2).sum(1).mean()))


def guide(move, gui, pan, reach, height, limits):
    """Returns (pan, reach) that puts the gripper over the cube, or None. `move(pan, reach, height, grip, seconds)`
    moves the arm; limits = ((pan lo, hi), (reach lo, hi)).

    The gripper is located in the RealSense's 3D picture at several known arm poses. That fixes where the camera is
    relative to the arm, so the cube's 3D position converts directly into an arm pose."""
    camera = RealSense()
    try:
        frame, depth = camera.read()
        mask = cube_mask(frame)
        cube = None if mask is None else camera.point(mask, depth)
        if cube is None:
            print("RealSense: no cube seen")
            return None
        cube_xyz, pixel = cube
        view = frame.copy()
        cv2.circle(view, (int(pixel[0]), int(pixel[1])), 10, (0, 255, 0), 2)
        cv2.putText(view, f"RealSense: cube at {cube_xyz[2]:.2f} m", (8, 22), 0, 0.6, (0, 255, 255), 2)
        gui.show(view)
        poses = [(pan, reach, height), (pan - 25, reach, height), (pan + 22, reach, height),
                 (pan, reach + 0.05, height), (pan, reach - 0.01, height - 0.05), (pan - 15, reach + 0.04, height - 0.03),
                 (pan + 12, reach + 0.02, height + 0.02)]
        seen, known = [], []
        for p, r, h in poses:
            p, r = float(np.clip(p, *limits[0])), float(np.clip(r, *limits[1]))
            at = locate_gripper(camera, move, (p, r, h))
            if at is not None:
                seen.append(at)
                known.append((p, r, h))
        if len(seen) < 4:
            print(f"RealSense: gripper found in only {len(seen)} of {len(poses)} poses")
            return None
        best = None
        for side in (1.0, -1.0):
            points = [arm_point(*k, side) for k in known]
            keep = list(range(len(seen)))
            r, t, error = fit(seen, points)
            while len(keep) > 4 and error > 0.015:               # drop a bad detection and fit again
                trial = [fit([seen[i] for i in keep if i != j], [points[i] for i in keep if i != j]) + (j,) for j in keep]
                r, t, error, worst = min(trial, key=lambda x: x[2])
                keep.remove(worst)
            if best is None or error < best[0]:
                best = (error, side, r, t)
        error, side, rotation, shift = best
        print(f"RealSense: arm located from {len(seen)} poses, fit error {error * 100:.1f} cm")
        if error > 0.03:
            return None
        target = rotation @ cube_xyz + shift
        reach = float(np.clip(math.hypot(target[0], target[1]), *limits[1]))
        pan = float(np.clip(math.degrees(math.atan2(-side * target[1], target[0])), *limits[0]))
        print(f"RealSense: cube at pan {pan:.0f}, reach {reach * 100:.0f} cm")
        move(pan, reach, height, grip=C.GRIP_OPEN, seconds=1.0)
        return pan, reach
    finally:
        camera.close()
