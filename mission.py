"""
The whole task as a state machine:

  DOCK       drive to the cart and turn into the ACT pose (dock.py run)
  PICK       run the trained policy until the cube is held and the arm is back in the carry pose
  TURN_BACK  turn back so the camera sees the LeKiwi tag again, arm holding the cube
  TO_DROP    drive (without turning) towards the drop tag in the back
  FACE_DROP  turn so the arm points at the drop tag
  DROP       reach out, open the gripper, pull back
  DONE

  python mission.py --policy CHECKPOINT_DIR --wrist-cam N            # all of it
  python mission.py --from TO_DROP                                   # start in the middle (tag must be visible)
  python mission.py --skip-pick                                      # drive and drop without a policy (testing)
Keys: space or q = stop everything.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

import config as C
import dock
from dock import (Gui, PPM, clip, cmd_run, draw_tags, edge_distance, load_calib, make_topdown, open_camera,
                  put_status, see, table_polygon, turn_blind)
from planner import CELL, lookahead, plan
from policy import PickPolicy, open_policy_camera, run_pick
from vision import detect, rot, unit, wrap

STATES = ["DOCK", "PICK", "TURN_BACK", "TO_DROP", "FACE_DROP", "DROP", "PARK", "DONE"]


class Stop(Exception):
    pass


DROP_SEEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drop_seen.json")


def move_arm(robot, cap, target, seconds, settle=0.5):
    """Smooth arm move with the wheels still."""
    start, t0 = robot.read_arm(), robot.now()
    while robot.now() - t0 < seconds + settle:
        s = min(1.0, (robot.now() - t0) / seconds)
        s = s * s * (3 - 2 * s)
        robot.set_arm([a + s * (b - a) for a, b in zip(start, target)])
        robot.drive(0.0, 0.0, 0.0)
        cap.read()


def arm_direction(cal):
    """Where the arm points relative to the LeKiwi's forward axis (map degrees): taken from the ACT pose, in which
    the arm faces the middle of the cart's disc."""
    center, act_yaw, _ = dock.dock_pose(cal)
    disc = np.array(C.DISC_FROM_TAG_M) * PPM
    return wrap(dock.bearing(center, disc) - (act_yaw + cal["heading_offset"]))


def remember_drop(cap, frames=15):
    """Save where the drop, park and cart tags are in the picture. They may be hidden by the robot later."""
    seen = {}
    for _ in range(frames):
        ok, frame = cap.read()
        for tag_id, quad in (detect(frame) if ok else []):
            seen.setdefault(tag_id, []).append(quad)
    if C.CART_ID not in seen:
        return
    saved = json.load(open(DROP_SEEN)) if os.path.exists(DROP_SEEN) else {}
    saved["cart"] = np.median(seen[C.CART_ID], axis=0).tolist()
    for tag_id in (C.DROP_ID, C.PARK_ID):
        if len(seen.get(tag_id, [])) >= 3:
            saved[str(tag_id)] = np.median(seen[tag_id], axis=0).tolist()
            remember_drop.done.add(tag_id)
    with open(DROP_SEEN, "w") as f:
        json.dump(saved, f)
    print("remembered tag positions:", sorted(remember_drop.done))


remember_drop.done = set()


def recall_drop(cap, td, tag_id=C.DROP_ID):
    """A remembered tag. From this run: used as is (fixed camera). From an earlier run: only if the cart tag is still
    at the same place in the picture."""
    if not os.path.exists(DROP_SEEN):
        return None
    saved = json.load(open(DROP_SEEN))
    if str(tag_id) not in saved:
        return None
    quad = np.array(saved[str(tag_id)], np.float32)
    if tag_id in remember_drop.done:
        return td.tag_from_quad(tag_id, quad)
    for _ in range(10):
        ok, frame = cap.read()
        cart = dict(detect(frame)).get(C.CART_ID) if ok else None
        if cart is not None:
            if np.abs(cart.mean(0) - np.mean(saved["cart"], axis=0)).max() > 25:
                print("camera or cart moved since the tag was last seen: not using the remembered position")
                return None
            return td.tag_from_quad(tag_id, quad)
    return None


def wrist_tags(cap, gui, note, frames=8):
    """{id: (column, row, side px)} of tags the wrist camera sees in most frames."""
    seen = {}
    for _ in range(3):
        cap.grab()
    for _ in range(frames):
        ok, frame = cap.read()
        if not ok:
            continue
        for tag_id, quad in detect(frame):
            side = float(np.linalg.norm(quad[0] - quad[1]))
            if side >= C.PLACE_MIN_SIDE_PX:
                seen.setdefault(tag_id, []).append((*quad.mean(0), side))
                cv2.polylines(frame, [quad.astype(np.int32)], True, (0, 255, 0), 2)
        cv2.drawMarker(frame, C.DROP_AIM, (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
        put_status(frame, note)
        if gui.show(frame) in (ord("q"), ord(" ")):
            raise Stop("stopped by key")
    return {i: tuple(np.median(v, axis=0)) for i, v in seen.items() if len(v) >= frames // 3}


def place_tag(tags):
    """The small tag in the box: C.PLACE_ID, or else the largest tag that is not one of the known ones."""
    if C.PLACE_ID is not None:
        return tags.get(C.PLACE_ID)
    known = {C.CART_ID, C.LEKIWI_ID, C.DROP_ID, *C.OBSTACLE_IDS, 1}
    new = [v for i, v in tags.items() if i not in known]
    return max(new, key=lambda v: v[2]) if new else None


def look_pose(pan, reach, grip):
    """Arm pose looking down. pan: base joint. reach: degrees further out (+) or closer (-) than ARM_LOOK, moving
    shoulder and elbow so that the camera keeps looking the same way."""
    base = C.ARM_LOOK
    return [pan, base[1] + reach, base[2] - 1.3 * reach, base[3] + 0.3 * reach, base[4], grip]


def aim_and_find(robot, wrist, gui, grip):
    """Look into the box, find the small tag and move the gripper over it. Returns the aimed pose, or None if the
    small tag is never seen (then nothing is released)."""
    at = np.array([C.ARM_LOOK[0], 0.0])                      # pan, reach
    low, high = np.array([C.ARM_LOOK[0] - 45, -20.0]), np.array([C.ARM_LOOK[0] + 45, 20.0])

    def look(to, note):
        to = np.clip(to, low, high)
        move_arm(robot, wrist, look_pose(to[0], to[1], grip), 0.8)
        return to, wrist_tags(wrist, gui, note)

    found = None
    for pan, reach in ((0, 0), (-15, 0), (15, 0), (0, 10), (0, -10), (-30, 0), (30, 0)):
        at, tags = look((C.ARM_LOOK[0] + pan, reach), "looking for the tag in the box")
        found = place_tag(tags)
        if found is not None:
            break
    if found is None:
        return None
    pixel = np.array(found[:2])
    jacobian = np.zeros((2, 2))                              # pixels per degree of pan / reach, measured
    for axis, step in ((0, 4.0), (1, 4.0)):
        probe = at.copy()
        probe[axis] += step
        probe, tags = look(probe, "measuring")
        moved = place_tag(tags)
        change = probe[axis] - at[axis]
        if moved is not None and abs(change) > 1:
            jacobian[:, axis] = (np.array(moved[:2]) - pixel) / change
    at, tags = look(at, "aiming")
    for _ in range(6):
        found = place_tag(tags)
        if found is None:
            break
        error = np.array(C.DROP_AIM) - np.array(found[:2])
        if np.linalg.norm(error) < 30:
            break
        step = np.linalg.lstsq(jacobian, error, rcond=0.05)[0] if np.abs(jacobian).max() > 1 else np.zeros(2)
        step = np.clip(0.7 * step, -10, 10)
        if np.linalg.norm(step) < 0.5:
            break
        at, tags = look(at + step, f"aiming, {np.linalg.norm(error):.0f} px off")
    found = place_tag(tags)
    if found is not None:
        print(f"over the box tag, {np.linalg.norm(np.array(C.DROP_AIM) - np.array(found[:2])):.0f} px off the aim point")
    return look_pose(at[0], at[1], grip)


def wrist_park(robot, wrist, gui, cal):
    """Park on tag PARK_ID with the wrist camera only (when the still camera cannot): the arm looks down ahead of
    itself, the base turns until the tag is straight ahead of the arm, drives towards it until it is close below, and
    then covers the last bit blind. No table-edge check: speeds are low and the travel is limited."""
    move_arm(robot, wrist, (*C.ARM_LOOK[:5], C.ARM_HOME[5]), C.ARM_MOVE_S)
    side = arm_direction(cal)                              # where the arm points, from the base's forward (clockwise +)
    forward, left = math.cos(math.radians(side)), -math.sin(math.radians(side))
    turned = 0.0
    while wrist_tags(wrist, gui, "looking for the park tag", 5).get(C.PARK_ID) is None:
        if abs(turned) >= 360:
            raise Stop(f"wrist camera does not see tag {C.PARK_ID}")
        turned += turn_blind(wrist, robot, 30.0, cal["odo_scale"])
    driven, lost, t0 = 0.0, 0, robot.now()
    while driven < C.PARK_MAX_TRAVEL_M and robot.now() - t0 < 90:
        tag = wrist_tags(wrist, gui, "driving to the park tag", 4).get(C.PARK_ID)
        if tag is None:
            lost += 1
            if lost > 4:
                raise Stop("lost the park tag in the wrist camera")
            continue
        lost = 0
        column, row = tag[0] - 320.0, tag[1]
        turn = -clip(0.08 * column, 20.0) if abs(column) > 30 else 0.0       # tag right of centre: turn right
        if row > C.PARK_NEAR_ROW and abs(column) < 60:
            break
        speed = 0.0 if abs(column) > 150 else 0.05
        step_t0 = robot.now()
        while robot.now() - step_t0 < 0.5:
            robot.drive(speed * forward, speed * left, turn)
            wrist.grab()
        robot.stop()
        driven += speed * 0.5
    else:
        raise Stop("park tag not reached within the travel limit")
    step_t0 = robot.now()                                  # the tag is just below the gripper: go onto it
    while robot.now() - step_t0 < C.PARK_LAST_M / 0.05:
        robot.drive(0.05 * forward, 0.05 * left, 0.0)
        wrist.grab()
    robot.stop()
    move_arm(robot, wrist, C.ARM_HOME, C.ARM_MOVE_S)
    print("parked (by wrist camera)")


def drive_to_drop(robot, cap, gui, cal, target_id=C.DROP_ID, standoff=C.DROP_STANDOFF_M):
    """Slide towards a tag (drop or park) without turning, stopping `standoff` from it."""
    # reuse the map made while docking: the cart tag may be hidden or out of the picture by now
    td = getattr(make_topdown, "last", None) or make_topdown(cap)
    k, tag = see(cap, td, C.LEKIWI_ID), see(cap, td, target_id)
    if tag is None:
        tag = recall_drop(cap, td, target_id)
        if tag is not None:
            print(f"tag {target_id} hidden: using where it was seen before")
    if k is None or tag is None:
        raise Stop(f"need both tags: LeKiwi {'ok' if k else 'MISSING'}, target (ID {target_id}) {'ok' if tag else 'MISSING'}")
    ok, frame = cap.read()
    tags = td.update(frame)
    cart = see(cap, td, C.CART_ID) or getattr(robot, "last_cart", None)
    center, yaw_hold = dock.center_of(k, cal), k["angle"]
    heading = wrap(k["angle"] + cal["heading_offset"])
    away = center - tag["xy"]
    goal = tag["xy"] + away / (np.linalg.norm(away) + 1e-9) * standoff * PPM
    cart_disc = cart["xy"] + rot(np.array(C.DISC_FROM_TAG_M) * PPM, cart["angle"]) if cart else None
    body = C.EDGE_STOP_M * PPM
    z = tags.get(C.LEKIWI_ID, {}).get("z", 0.0)
    keep_in = [(center, body), (goal, body), (tag["xy"], body)]
    table = table_polygon(td, frame, z, keep_in)
    wps, _, _, status = plan((C.MAP_PX, C.MAP_PX), tags, center, goal, cart_disc, C.CART_KEEPOUT_M * PPM,
                             max(1, math.ceil(C.ROBOT_RADIUS_M * PPM / CELL)), C.CORRIDOR_M * PPM, C.AROUND_M * PPM,
                             table, max(1, round(C.EDGE_STOP_M * PPM / CELL)))
    if status != "ok":
        raise Stop(f"no path to the drop tag: {status}")
    print(f"drop spot {np.linalg.norm(goal - center) / PPM * 100:.0f} cm away")
    edge_start = edge_distance(table, center) if table is not None else 0.0
    seen_at, t0 = robot.now(), robot.now()
    while robot.now() - t0 < 60:
        ok, frame = cap.read()
        if not ok:
            raise Stop("camera lost")
        k = td.update(frame).get(C.LEKIWI_ID)
        if k is None:
            if robot.now() - seen_at > C.LOST_TIMEOUT_S:
                robot.stop()
            continue
        seen_at = robot.now()
        center = dock.center_of(k, cal)
        heading = wrap(k["angle"] + cal["heading_offset"])
        dist = float(np.linalg.norm(goal - center)) / PPM
        if dist <= 2 * C.DOCK_TOL_M:
            robot.stop()
            return center, heading, tag["xy"]
        if table is not None and dist > C.FINE_M:
            edge = edge_distance(table, center)
            if edge < C.EDGE_STOP_M * PPM and edge < edge_start - 0.01 * PPM:
                raise Stop("too close to the table edge")
        target = goal if dist < C.FINE_M else lookahead(wps, center, C.LOOKAHEAD_M * PPM)[0]
        error = (target - center) / PPM
        speed = clip(max(C.KP_POS * dist, 0.015), C.V_APPROACH if dist < C.FINE_M else C.V_DRIVE)
        velocity = error / (np.linalg.norm(error) + 1e-9) * speed
        yaw_error = wrap(yaw_hold - k["angle"])
        turn = -clip(C.KP_YAW * yaw_error, C.W_MAX) if abs(yaw_error) > 1.5 else 0.0
        forward = unit(heading)
        left = np.array([forward[1], -forward[0]])
        robot.drive(float(velocity @ forward), float(velocity @ left), turn)
        view = td.view(frame)
        if table is not None:
            cv2.polylines(view, [table.astype(np.int32)], True, (0, 0, 255), 2)
        cv2.polylines(view, [np.array(wps, np.int32)], False, (255, 0, 255), 2)
        draw_tags(view, td.update(frame))
        cv2.drawMarker(view, tuple(goal.astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
        put_status(view, f"TO_DROP  {dist * 100:.0f} cm")
        if gui.show(view) in (ord("q"), ord(" ")):
            raise Stop("stopped by key")
    raise Stop("drive to the drop tag timed out")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", help="pretrained_model folder of the trained Wren or ACT policy")
    ap.add_argument("--wrist-cam", type=int, default=C.WRIST_CAM, help="OpenCV index of the wrist camera")
    ap.add_argument("--top-cam", type=int, default=C.POLICY_TOP_CAM, help="OpenCV index of the policy's top camera (RealSense)")
    ap.add_argument("--from", dest="start", choices=STATES[:-1], default="DOCK")
    ap.add_argument("--skip-pick", action="store_true")
    ap.add_argument("--grab", choices=["policy", "ik"], default="policy", help="ik: scripted grab, no neural network")
    ap.add_argument("--no-drop", action="store_true", help="stop facing the drop tag, arm not moved")
    args = ap.parse_args()
    cal = load_calib()
    pick = None
    if not args.skip_pick and args.grab == "policy" and STATES.index(args.start) <= STATES.index("PICK"):
        if not args.policy or args.wrist_cam is None:
            sys.exit("need --policy and --wrist-cam (or --skip-pick)")
        if args.top_cam is None:
            sys.exit(f"the policy's top camera '{C.POLICY_TOP_NAME}' is not plugged in. Nothing moved.")
        for name, index in (("top", args.top_cam), ("wrist", args.wrist_cam)):
            try:
                open_policy_camera(index).release()
            except RuntimeError as e:
                sys.exit(f"{name} camera: {e}. Nothing moved.")
        print("loading policy...")
        pick = PickPolicy(args.policy)               # load before anything moves

    from robot import RealRobot
    robot, cap, gui = RealRobot(), None, Gui(True)
    state, flip, face_turn = args.start, None, None
    failed = False
    try:
        if state != "DOCK":
            cap = open_camera()
            remember_drop(cap)
        while state != "DONE":
            print(f"== {state}")
            if state == "DOCK":
                cap = cap or open_camera()
                remember_drop(cap)
                result, note = cmd_run(cap, robot, gui, max_s=180)
                if result != "DONE":
                    raise Stop(f"docking did not finish: {note}")
                flip, state = robot.last_flip, "PICK"
            elif state == "PICK":
                if args.grab == "ik" and not args.skip_pick:
                    from grab import run_grab
                    if cap is not None:
                        cap.release()
                        cap = None
                    wrist = open_policy_camera(args.wrist_cam)
                    try:
                        if not run_grab(robot, wrist, gui):
                            raise Stop("scripted grab did not get the cube")
                    finally:
                        wrist.release()
                elif pick:
                    if cap is not None:
                        cap.release()                # the policy needs the still camera at 640x480
                        cap = None
                    caps = {"top": open_policy_camera(args.top_cam), "wrist": open_policy_camera(args.wrist_cam)}
                    try:
                        move_arm(robot, caps["top"], C.ARM_POLICY_START, C.ARM_MOVE_S)
                        done = run_pick(robot, pick, caps, gui)
                    finally:
                        for c in caps.values():
                            c.release()
                    if not done:
                        raise Stop("pick not finished: the arm keeps holding where it is")
                    print("cube in the gripper")
                state = "TURN_BACK"
            elif state == "TURN_BACK":
                cap = cap or open_camera()
                # keep the gripper exactly as it is (holding the cube) for everything from here to the drop
                carrying = pick is not None or (args.grab == "ik" and not args.skip_pick)
                grip = min(robot.arm_target[5], C.GRIP_CLOSED_CMD) if carrying else C.ARM_READY[5]
                move_arm(robot, cap, (*C.ARM_CARRY[:5], grip) if carrying else C.ARM_HOME, C.ARM_MOVE_S)
                if flip is None:
                    raise Stop("unknown docking turn: start from DOCK, or from TO_DROP with the LeKiwi tag visible")
                turn_blind(cap, robot, -flip, cal["odo_scale"])
                state = "TO_DROP"
            elif state == "TO_DROP":
                cap = cap or open_camera()
                center, heading, tag_xy = drive_to_drop(robot, cap, gui, cal)
                state = "FACE_DROP"
            elif state == "FACE_DROP":
                error = wrap(dock.bearing(center, tag_xy) - (heading + arm_direction(cal)))
                face_turn = turn_blind(cap, robot, -error, cal["odo_scale"])
                state = "DONE" if args.no_drop else "DROP"
            elif state == "DROP":
                grip = robot.arm_target[5]
                wrist = open_policy_camera(args.wrist_cam)
                try:
                    aimed = aim_and_find(robot, wrist, gui, grip)
                    if aimed is None:
                        raise Stop("wrist camera never saw the small tag in the box: nothing released")
                    move_arm(robot, wrist, (*aimed[:5], C.GRIP_OPEN), 1.0)
                    move_arm(robot, wrist, (*C.ARM_CARRY[:5], C.GRIP_OPEN), C.ARM_MOVE_S)
                finally:
                    wrist.release()
                state = "PARK"
            elif state == "PARK":
                move_arm(robot, cap, (*C.ARM_HOME[:5], C.ARM_HOME[5]), C.ARM_MOVE_S)      # arm tucked before driving
                if face_turn:
                    turn_blind(cap, robot, -face_turn, cal["odo_scale"])               # tag visible again
                try:
                    drive_to_drop(robot, cap, gui, cal, C.PARK_ID, C.PARK_STANDOFF_M)
                    print("parked")
                except (Stop, SystemExit) as why:
                    if "key" in str(why):
                        raise
                    print("still camera cannot do it:", why, "-> using the wrist camera")
                    robot.stop()
                    wrist = open_policy_camera(args.wrist_cam)
                    try:
                        wrist_park(robot, wrist, gui, cal)
                    finally:
                        wrist.release()
                state = "DONE"
        print("== DONE")
    except Stop as why:
        failed = True
        print("STOPPED in", state, "-", why)
    except KeyboardInterrupt:
        failed = True
        print("interrupted in", state)
    finally:
        robot.close()                                # wheels off, arm keeps holding
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
