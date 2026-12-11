"""
Relay: the pink car brings the cube, the LeKiwi takes it away, and it repeats.

  1 wait until the car's camera sees the car standing with a red cube on it
  2 drive the car to the meeting point (tag 21)
  3 wait until the LeKiwi's camera sees the car standing there with the cube
  4 mission.py: dock, grab, drive to the box, drop, park (tag 24)
    while the LeKiwi is at the box, the car drives back to its station (tag 25)
  5 start again at 1

  python relay.py --car-cam N              the loop (q or space in a window stops it)
  python relay.py --car-cam N --once       one delivery
  python relay.py --skip-car               car placed by hand, one delivery
  python relay.py --check                  only watch for the car and cube, nothing moves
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


def car_command(car_cam, goal):
    return [sys.executable, os.path.join(HERE, "car_drive.py"), "--camera", str(car_cam), "--goal", str(goal)]


def watch(camera_index, what, timeout):
    """Blocks until that camera sees the car standing still with the cube. False on q / space / timeout."""
    cap = (cv2.VideoCapture(camera_index, cv2.CAP_DSHOW))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.CAM_H)
    try:
        print(what)
        return wait_for_handover(cap, timeout)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_lekiwi(extra, on_left_the_car):
    """Runs the mission, showing its output. Calls on_left_the_car() once it starts dropping: it is away from the car."""
    mission = ["--grab", "ik"] if "--policy" not in extra and "--grab" not in extra else []
    process = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "mission.py"), *mission, *extra], cwd=HERE,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in process.stdout:
        print(line, end="", flush=True)
        if line.startswith("== FACE_DROP"):
            on_left_the_car()
    return process.wait()


def cycle(args, extra):
    """One delivery. Returns None when it all worked, else what went wrong."""
    if args.car_cam is not None:
        print("== WAIT FOR A CUBE")
        if not watch(args.car_cam, "put the cube on the car", args.wait_timeout):
            return "stopped while waiting for a cube"
        print("== CAR TO THE MEETING POINT")
        if subprocess.call(car_command(args.car_cam, args.goal)):
            return "the car did not arrive"
    print("== HANDOVER")
    if not watch(C.CAM_INDEX, "waiting for the car with the cube", args.handover_timeout):
        return "the LeKiwi camera does not see a still car with a cube"
    if args.check:
        print("car and cube seen: the LeKiwi would start now")
        return None
    car_back = []

    def send_car_home():
        if args.car_cam is not None and not car_back:
            print("== CAR BACK TO ITS STATION")
            car_back.append(subprocess.Popen(car_command(args.car_cam, args.station)))

    print("== LEKIWI")
    failed = run_lekiwi(extra, send_car_home)
    if failed:
        for p in car_back:
            p.terminate()
        return "the LeKiwi mission stopped"
    if car_back and car_back[0].wait():
        return "the car did not get back to its station"
    return None


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--car-cam", type=int, help="OpenCV number of the second camera, which watches the car")
    ap.add_argument("--goal", type=int, default=21, help="meeting point tag")
    ap.add_argument("--station", type=int, default=25, help="tag the car returns to")
    ap.add_argument("--once", action="store_true", help="one delivery, then exit")
    ap.add_argument("--skip-car", action="store_true", help="no car driving: place the car by hand")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--wait-timeout", type=float, default=3600.0)
    ap.add_argument("--handover-timeout", type=float, default=60.0)
    args = ap.parse_args(argv)
    if args.skip_car or args.check:
        args.car_cam = None
    elif args.car_cam is None:
        sys.exit("give --car-cam N, or --skip-car")
    elif args.car_cam == C.CAM_INDEX:
        sys.exit(f"camera {args.car_cam} is the LeKiwi's camera: give the other one")
    count = 0
    while True:
        problem = cycle(args, extra)
        if problem:
            sys.exit(f"relay stopped: {problem}  ({count} deliveries done)")
        count += 1
        if args.once or args.check or args.car_cam is None:
            break
        print(f"== delivery {count} done. Put another cube on the car. (q in the window stops)")


if __name__ == "__main__":
    main()
