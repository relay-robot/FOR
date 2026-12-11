"""
Drive the pink car once to its meeting-point tag, using the car's own planner modules (path_planning_robot).

  python car_drive.py --camera N          exit code 0 = arrived, 1 = not
  python car_drive.py --sim               test without camera and car
Runs in its own process because the planner has its own `config` module. Keys: space or q = stop.
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PLANNER = os.environ.get("CAR_PLANNER_DIR", os.path.join(HERE, "..", "path_planning_robot"))
if not os.path.isfile(os.path.join(PLANNER, "planner.py")):
    sys.exit(f"car planner not found in {PLANNER} (set CAR_PLANNER_DIR)")
sys.path = [os.path.abspath(PLANNER)] + [p for p in sys.path if os.path.abspath(p or ".") != HERE]

import cv2                      # noqa: E402
import numpy as np              # noqa: E402
import config as car            # noqa: E402  the planner's settings

# the shared tag numbers (same as make_tags.py); set before the other modules copy them
car.CAR_ID = car.START_ID = 11
car.CAR_IDS = (11,)
# 21 = meeting point, 25 = station. Read here, because the planner modules copy GOAL_ID when they are imported.
car.GOAL_ID = int(sys.argv[sys.argv.index("--goal") + 1]) if "--goal" in sys.argv else 21
car.OBSTACLE_IDS = (31, 32, 33, 12)                       # 12 = the LeKiwi: the car must not drive into it
car.USED_IDS = car.CAR_IDS + (car.GOAL_ID,) + car.OBSTACLE_IDS

from car_link import CarLink, CarMonitor                    # noqa: E402
from follower import Follower                               # noqa: E402
from mapping import Smoother, find_obstacles, make_cost     # noqa: E402
from planner import plan_from, to_pixel                     # noqa: E402
from vision import car_pose, find_markers, to_plan          # noqa: E402


class SimCar:
    """A camera picture with the tags and a differential-drive car that obeys left/right speeds."""
    connected, ip, addr = True, "sim", ("sim", 0)

    def __init__(self):
        self.x, self.y, self.h = 200.0, 520.0, -20.0          # full-frame pixels, heading in degrees (clockwise)
        self.cmd = (0, 0)

    def read(self):
        left, right = self.cmd
        speed, turn = (left + right) / 2 * 1.6, (left - right) / 2 * 1.1
        dt = 0.05
        self.h += turn * dt
        self.x += speed * math.cos(math.radians(self.h)) * dt
        self.y += speed * math.sin(math.radians(self.h)) * dt
        frame = np.full((720, 1280, 3), 200, np.uint8)
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        # the tag sits on the car's front, car.CAR_CENTER_BACK tag widths ahead of the turning centre
        tx = self.x + car.CAR_CENTER_BACK * 80 * math.cos(math.radians(self.h))
        ty = self.y + car.CAR_CENTER_BACK * 80 * math.sin(math.radians(self.h))
        for tag, x, y, angle, size in ((car.GOAL_ID, 1050, 180, -90, 90), (31, 640, 360, 0, 90), (11, tx, ty, self.h, 80)):    # car last: on top
            m = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(d, tag, size), 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
            M = cv2.getRotationMatrix2D((m.shape[1] / 2, m.shape[0] / 2), -(angle + 90), 1.0)
            M[:, 2] += (x - m.shape[1] / 2, y - m.shape[0] / 2)
            cv2.warpAffine(cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), M, (1280, 720), dst=frame, borderMode=cv2.BORDER_TRANSPARENT)
        return True, frame

    def drive(self, left, right):
        self.cmd = (left, right)

    def stop(self):
        self.cmd = (0, 0)

    close = release = stop


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, help="OpenCV number of the camera that watches the car")
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--goal", type=int, default=21, help="tag to drive to: 21 meeting point, 25 station")
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()
    if args.sim:
        cap = link = monitor = SimCar()
    else:
        if args.camera is None:
            sys.exit("give --camera N (the camera that watches the car)")
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, car.CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, car.CAM_H)
        if not cap.read()[0]:
            sys.exit(f"camera {args.camera} gives no picture")
        monitor = CarMonitor()
        monitor.start()
        link = None
    smoother, follower, goal_seen = Smoother(), None, None
    t0 = ready_since = time.time()
    arrived, last_cmd, status = False, (0, 0), "starting"
    try:
        while time.time() - t0 < args.timeout:
            ok, frame = cap.read()
            if not ok:
                status = "camera lost"
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            centers, _, quads = find_markers(gray)
            pose = car_pose(quads)
            small = to_plan(frame)
            _, grid, inflated = find_obstacles(small.shape, quads, car.INFLATE, smoother)
            centers = smoother.filter_markers(centers)
            if car.GOAL_ID in centers:
                goal_seen = centers[car.GOAL_ID]
            elif goal_seen is not None:
                centers[car.GOAL_ID] = goal_seen                  # the car covers the goal tag when it gets there
            s = dict(grid=grid, inflated=inflated, cost=make_cost(inflated), centers=centers)
            if follower is None:
                if pose is None or not monitor.connected:
                    status = "need car tag 11" if pose is None else "waiting for the car's Wi-Fi"
                    ready_since = time.time()
                else:
                    path, wps, status = plan_from(s, pose[0])
                    if status == "ok" and time.time() - ready_since >= (0.0 if args.sim else car.AUTO_START_S):
                        link = link or CarLink(monitor.ip)
                        follower = Follower([to_pixel(p) for p in wps])
            else:
                left, right, status = follower.step(pose, now=None)
                if left is not None:
                    last_cmd = (left, right)
                link.drive(*last_cmd)
                if follower.done:
                    arrived = True
                    break
            if not args.no_gui:
                view = small.copy()
                if follower is not None:
                    cv2.polylines(view, [np.array(follower.wps, np.int32)], False, (255, 0, 255), 2)
                if pose is not None:
                    cv2.circle(view, pose[0], 12, (0, 255, 255), 2)
                cv2.putText(view, f"CAR: {status}", (8, 24), 0, 0.6, (0, 0, 0), 3)
                cv2.putText(view, f"CAR: {status}", (8, 24), 0, 0.6, (255, 255, 255), 1)
                cv2.imshow("car", view)
                if cv2.waitKey(1) & 0xFF in (ord(" "), ord("q")):
                    status = "stopped by key"
                    break
    finally:
        if link is not None:
            link.stop()
        if hasattr(monitor, "running"):
            monitor.running = False
        cap.release()
        cv2.destroyAllWindows()
    print("car arrived" if arrived else f"car did NOT arrive: {status}")
    sys.exit(0 if arrived else 1)


if __name__ == "__main__":
    main()
