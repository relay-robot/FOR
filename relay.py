"""
Relay: the pink car brings the cube, the LeKiwi takes over.

  CAR      drive the car to tag 21 (its own camera; car_drive.py)
  HANDOVER wait until the LeKiwi's camera sees the car standing still with the red cube on it
  LEKIWI   mission.py: dock, grab, drive to the box, drop, park

  python relay.py --car-cam N                  everything
  python relay.py --skip-car                   start at HANDOVER (car placed by hand)
  python relay.py --check                      only watch for the car and cube, nothing moves
Anything after `--` goes to mission.py, for example:  python relay.py --car-cam 3 -- --policy CHECKPOINT
"""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np

import config as C
from vision import detect

HERE = os.path.dirname(os.path.abspath(__file__))


def cube_on_car(frame):
    """(car tag centre, tag side) if the car's tag is seen with a red cube close to it, else None."""
    quad = dict(detect(frame)).get(C.CART_ID)
    if quad is None:
        return None
    centre, side = quad.mean(0), float(np.linalg.norm(quad[0] - quad[1]))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 150, 60), (9, 255, 255)) | cv2.inRange(hsv, (170, 150, 60), (180, 255, 255))
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _, stats, middles = cv2.connectedComponentsWithStats(red)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] > 0.03 * side * side and np.linalg.norm(middles[i] - centre) < C.CUBE_NEAR_TAG * side:
            return centre, side
    return None


def wait_for_handover(cap, timeout, gui=True):
    """True once the car stands still with the cube for C.CART_SETTLE_S seconds."""
    t0, since, anchor = time.time(), None, None
    while time.time() - t0 < timeout:
        ok, frame = cap.read()
        if not ok:
            return False
        found = cube_on_car(frame)
        if found is None:
            since = anchor = None
        elif anchor is None or np.linalg.norm(found[0] - anchor) > 0.15 * found[1]:
            since, anchor = time.time(), found[0]
        elif time.time() - since >= C.CART_SETTLE_S:
            return True
        if gui:
            view = cv2.resize(frame, (960, 540))
            text = "car with cube: holding still" if since else "waiting for the car with the cube"
            cv2.putText(view, f"HANDOVER: {text}", (8, 28), 0, 0.8, (0, 255, 255), 2)
            cv2.imshow("relay", view)
            if cv2.waitKey(1) & 0xFF in (ord(" "), ord("q")):
                return False
    return False


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--car-cam", type=int, help="OpenCV number of the second camera, which watches the car")
    ap.add_argument("--skip-car", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--handover-timeout", type=float, default=60.0)
    args = ap.parse_args(argv)
    if not (args.skip_car or args.check):
        if args.car_cam is None:
            sys.exit("give --car-cam N, or --skip-car")
        if args.car_cam == C.CAM_INDEX:
            sys.exit(f"camera {args.car_cam} is the LeKiwi's camera: give the other one")
        print("== CAR")
        if subprocess.call([sys.executable, os.path.join(HERE, "car_drive.py"), "--camera", str(args.car_cam)]):
            sys.exit("relay stopped: the car did not arrive")
    print("== HANDOVER")
    from dock import open_camera
    cap = open_camera()
    try:
        ready = wait_for_handover(cap, args.handover_timeout)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    if not ready:
        sys.exit("relay stopped: no still car with a cube in the LeKiwi camera. LeKiwi not started.")
    if args.check:
        print("car and cube seen: the LeKiwi would start now")
        return
    print("== LEKIWI")
    mission = ["--grab", "ik"] if "--policy" not in extra and "--grab" not in extra else []
    sys.exit(subprocess.call([sys.executable, os.path.join(HERE, "mission.py"), *mission, *extra], cwd=HERE))


if __name__ == "__main__":
    main()
