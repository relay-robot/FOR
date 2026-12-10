"""Simulation: a camera looking at a table from the side, tags at their real heights, and a fake LeKiwi.
World frame: metres, x right, y forward, z up; angles counter-clockwise in degrees. No hardware needed."""
import math

import cv2
import numpy as np

from config import CAM_H, CAM_W, CART_ID, LEKIWI_ID, TAG_SIZE_M
from vision import SQUARE

_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def look_at(eye, target):
    """Rotation (world -> camera) and translation for a camera at `eye` looking at `target`, image up = world up."""
    z = np.array(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return R, -R @ np.array(eye, float)


class SimWorld:
    """Acts as both the camera (read) and the robot (drive / stop / arm)."""
    DT = 1 / 20

    def __init__(self, robot=(0.5, 0.9, 200.0), cart=(0.75, 0.25, 20.0), obstacles=(), tag_offset=(0.06, 0.0),
                 tag_angle=90.0, focal=1300.0, eye=(0.2, -0.75, 1.0), seed=0, occlusion=True):
        self.x, self.y, self.th = robot
        self.cart, self.obstacles = list(cart), obstacles
        self.tag_offset, self.tag_angle = tag_offset, tag_angle
        self.eye, self.occlusion = np.array(eye, float), occlusion
        self.K = np.array([[focal, 0, CAM_W / 2], [0, focal, CAM_H / 2], [0, 0, 1]], float)
        self.R, self.t = look_at(np.array(eye, float), (0.6, 0.6, 0.0))
        self.cmd, self.t_now = (0.0, 0.0, 0.0), 0.0
        self.arm = [-48.4, -96.9, 31.0, 96.5, -100.4, 25.5]
        self.arm_target = list(self.arm)
        self.rng = np.random.default_rng(seed)

    # ---- robot interface ----
    def now(self):
        return self.t_now

    def read_arm(self):
        return list(self.arm)

    def set_arm(self, target):
        self.arm_target = [float(v) for v in target]

    def drive(self, vx, vy, wz):
        self.cmd = (vx, vy, wz)

    def read_turn_rate(self):
        return self.cmd[2] / 1.07 + self.rng.normal(0, 0.3)     # the real robot turns 7 % more than its wheels report

    def stop(self):
        self.cmd = (0.0, 0.0, 0.0)

    def close(self, relax=False):
        self.stop()

    # ---- camera interface ----
    def _px(self, pts):
        cam = (self.R @ np.asarray(pts, float).T).T + self.t
        uv = (self.K @ cam.T).T
        return uv[:, :2] / uv[:, 2:3]

    def _tag(self, frame, tag_id, x, y, z, yaw, size):
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        quad = self._px([np.array([x, y, z]) + Rz @ (p * size * 1.5) for p in SQUARE])     # with the white border
        n = 120
        m = np.full((n * 3 // 2, n * 3 // 2), 255, np.uint8)
        m[n // 4:n // 4 + n, n // 4:n // 4 + n] = cv2.aruco.generateImageMarker(_dict, tag_id, n)
        e = m.shape[0]
        H = cv2.getPerspectiveTransform(np.array([[0, 0], [e, 0], [e, e], [0, e]], np.float32), quad.astype(np.float32))
        cv2.warpPerspective(cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), H, (CAM_W, CAM_H), dst=frame,
                            borderMode=cv2.BORDER_TRANSPARENT, flags=cv2.INTER_AREA)

    def _disc(self, frame, x, y, z, r, color):
        ring = [(x + r * math.cos(a), y + r * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, 40)]
        cv2.fillConvexPoly(frame, self._px(ring).astype(np.int32), color)

    def read(self):
        vx, vy, wz = self.cmd
        c, s = math.cos(math.radians(self.th)), math.sin(math.radians(self.th))
        self.x += (vx * c - vy * s) * self.DT
        self.y += (vx * s + vy * c) * self.DT
        self.th += wz * self.DT
        self.arm = [a + max(-5.0, min(5.0, t - a)) for a, t in zip(self.arm, self.arm_target)]
        self.t_now += self.DT
        frame = np.full((CAM_H, CAM_W, 3), (225, 228, 230), np.uint8)
        table = [(0, 0, 0), (1.2, 0, 0), (1.2, 1.3, 0), (0, 1.3, 0)]
        cv2.fillConvexPoly(frame, self._px(table).astype(np.int32), (150, 150, 145))
        for tid, ox, oy, oa in self.obstacles:
            self._tag(frame, tid, ox, oy, 0.0, oa, 0.12)
        cx, cy, ca = self.cart
        self._disc(frame, cx + 0.14 * math.cos(math.radians(ca)), cy + 0.14 * math.sin(math.radians(ca)), 0.02, 0.10,
                   (200, 170, 255))
        self._tag(frame, CART_ID, cx, cy, 0.02, ca, TAG_SIZE_M[CART_ID])
        self._disc(frame, self.x, self.y, 0.10, 0.14, (70, 70, 70))
        tx = self.x + self.tag_offset[0] * c - self.tag_offset[1] * s + self.rng.normal(0, 0.0005)
        ty = self.y + self.tag_offset[0] * s + self.tag_offset[1] * c + self.rng.normal(0, 0.0005)
        # the arm stands behind the tag: the camera sees the tag only when the robot's front is turned towards it
        to_cam = math.degrees(math.atan2(self.eye[1] - self.y, self.eye[0] - self.x))
        if not self.occlusion or abs((self.th - to_cam + 180) % 360 - 180) < 100:
            self._tag(frame, LEKIWI_ID, tx, ty, 0.10, self.th + self.tag_angle, TAG_SIZE_M[LEKIWI_ID])
        return True, frame

    def release(self):
        pass
