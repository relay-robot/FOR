"""Simulation test, no hardware: calibrate, teach, then dock to a cart placed and turned somewhere else, seen by a
side-view camera whose view of the LeKiwi tag is blocked by the arm in some directions.
Run:  .venv/Scripts/python test_sim.py      (takes a few minutes)"""
import math
import os
import tempfile

import config as C
import dock
from dock import Gui, cmd_calibrate, cmd_run, cmd_teach
from sim import SimWorld


def disc_distance(w):
    """Robot centre to the middle of the cart's pink disc (m)."""
    a = math.radians(w.cart[2])
    return math.hypot(w.x - (w.cart[0] + 0.14 * math.cos(a)), w.y - (w.cart[1] + 0.14 * math.sin(a)))


def facing(w):
    """Robot heading minus the direction from the robot to the disc (deg)."""
    a = math.radians(w.cart[2])
    to_disc = math.degrees(math.atan2(w.cart[1] + 0.14 * math.sin(a) - w.y, w.cart[0] + 0.14 * math.cos(a) - w.x))
    return (w.th - to_disc + 180) % 360 - 180


def scenario(name, cart, start, obstacles=(), assumed_focal=None, expect_safety_stop=False):
    dock.CALIB_PATH = os.path.join(tempfile.mkdtemp(), "calib.json")
    if assumed_focal:
        dock.save_calib(cam_f=assumed_focal)
    w = SimWorld(robot=(0.45, 0.8, 200.0), cart=(0.8, 0.3, 0.0))
    cmd_calibrate(w, w)
    w = SimWorld(robot=(0.62, 0.50, 100.0), cart=(0.80, 0.30, 20.0))      # the ACT pose: tag hidden by the arm
    taught_facing = facing(w)
    cmd_teach(w, w)
    w = SimWorld(robot=start, cart=cart, obstacles=obstacles)
    state, note = cmd_run(w, w, Gui(False), max_s=90)
    err_cm = (disc_distance(w) - C.DISC_STANDOFF_M) * 100
    err_deg = (facing(w) - taught_facing + 180) % 360 - 180
    ok = state == "DONE" and abs(err_cm) < 3 and abs(err_deg) < 8
    if expect_safety_stop:                       # a wrong camera calibration must end in a stop, not a wrong dock
        ok = state == "WAIT" and "PAUSED" in note
    print(f"{'PASS' if ok else 'FAIL'}  {name}: state={state}  t={w.t_now:.0f}s  distance err {err_cm:+.1f} cm  "
          f"facing err {err_deg:+.1f} deg  | {note}\n")
    return ok


if __name__ == "__main__":
    assert C.TARGET == "disc", "this test checks the TARGET = 'disc' behaviour"
    results = [
        scenario("cart where it was taught", cart=(0.80, 0.30, 20.0), start=(0.45, 0.95, 250.0)),
        scenario("cart moved and turned", cart=(0.45, 0.35, 100.0), start=(0.85, 0.95, 180.0)),
        scenario("cart far side, obstacle between", cart=(0.90, 0.85, -140.0), start=(0.30, 0.45, -60.0),
                 obstacles=((3, 0.62, 0.62, 15.0),)),
        scenario("focal length assumed 15% wrong -> must stop itself", cart=(0.45, 0.35, 100.0),
                 start=(0.85, 0.95, 180.0), assumed_focal=1500.0, expect_safety_stop=True),
    ]
    print("ALL PASS" if all(results) else "SOME FAILED")
