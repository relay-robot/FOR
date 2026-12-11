"""
LeKiwi -> pink cart docking, using one fixed camera that sees both tags.

  python dock.py view        bird's-eye map + detected tags, nothing moves
  python dock.py camcal      measure the camera's focal length: wave a flat tag around for 30 s, nothing moves
  python dock.py calibrate   short jog (5 cm backward, 45 deg turn, then back): tag direction, turning centre, wheel scale
  python dock.py teach       put the LeKiwi in the ACT pose first. It turns on the spot until its tag shows, saves
                             the ACT pose relative to the cart tag, and turns back
  python dock.py run         wait for the cart to stop, slide to the taught spot without turning (so the tag stays visible),
                             turn into the ACT pose, arm to the ACT start pose
  python dock.py relax       switch ALL motors off (the arm goes limp: hold it)

Add --sim to use the built-in simulation instead of the camera and robot.
Keys in the window: space = stop and pause, g = go, q = quit.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

import config as C
from planner import CELL, lookahead, plan, seg_dist
from vision import TopDown, calibrate_focal, camera_matrix, detect, find_table, rot, unit, wrap

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB_PATH = os.path.join(HERE, C.CALIB_FILE)
PPM = C.MAP_PPM                      # map pixels per metre


def load_calib():
    if os.path.exists(CALIB_PATH):
        with open(CALIB_PATH) as f:
            return json.load(f)
    return {}


def save_calib(**values):
    data = load_calib()
    data.update(values)
    with open(CALIB_PATH, "w") as f:
        json.dump(data, f, indent=2)
    print("saved", CALIB_PATH, values)


def open_camera():
    cap = cv2.VideoCapture(C.CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit(f"cannot open camera {C.CAM_INDEX} (change CAM_INDEX in config.py)")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.CAM_H)
    for _ in range(15):                        # let the exposure settle
        cap.read()
    return cap


def make_topdown(cap, focal=None):
    """Reads frames until the cart tag and the LeKiwi tag, seen together, have fixed the map frame."""
    cal = load_calib()
    td = None
    for _ in range(150):
        ok, frame = cap.read()
        if not ok:
            break
        if td is None:
            h, w = frame.shape[:2]
            td = TopDown(camera_matrix(w, h, focal or cal.get("cam_f", C.CAM_F), C.CAM_W), cal.get("cam_k1", C.CAM_K1))
        td.update(frame)
        if td.ready:
            make_topdown.last = td          # the camera is fixed: later steps of a mission reuse this map
            return td
    sys.exit(f"need the cart tag (ID {C.CART_ID}) and the LeKiwi tag (ID {C.LEKIWI_ID}) in view together at the "
             "start: they fix the map")


def table_polygon(td, frame, lekiwi_z, keep_in=()):
    """Table top as a convex polygon in map pixels, or None if it cannot be found in the picture.
    lekiwi_z: height of the LeKiwi tag in the map (the table is LEKIWI_TAG_HEIGHT_M below it).
    keep_in: (centre, radius px) discs that are known to stand on the table; the polygon is widened to hold them,
    because the far end of the table is often outside the picture or hidden."""
    outline = find_table(frame)
    if outline is None:
        return None
    pts = [td.image_to_map(outline, lekiwi_z - C.LEKIWI_TAG_HEIGHT_M)]
    for centre, radius in keep_in:
        pts.append(np.array([centre + unit(a) * radius for a in range(0, 360, 30)]))
    return cv2.convexHull(np.vstack(pts).astype(np.float32))[:, 0]


def edge_distance(table, xy):
    """Distance in map pixels from xy to the table edge; negative when xy is off the table."""
    return cv2.pointPolygonTest(table.astype(np.float32), (float(xy[0]), float(xy[1])), True)


def clip(v, lim):
    return max(-lim, min(lim, v))


def draw_tags(view, tags):
    for tid, t in tags.items():
        color = (255, 0, 255) if tid == C.CART_ID else (0, 255, 255) if tid == C.LEKIWI_ID else (0, 200, 0)
        cv2.polylines(view, [t["quad"].astype(np.int32)], True, color, 2)
        tip = t["xy"] + unit(t["angle"]) * t["side"]
        cv2.arrowedLine(view, tuple(t["xy"].astype(int)), tuple(tip.astype(int)), color, 2, tipLength=0.3)
        name = "CART" if tid == C.CART_ID else "LEKIWI" if tid == C.LEKIWI_ID else str(tid)
        cv2.putText(view, name, tuple((t["xy"] + (8, -8)).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def put_status(view, text):
    cv2.putText(view, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
    cv2.putText(view, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


class Gui:
    def __init__(self, enabled, save=None):
        self.enabled, self.save = enabled, save

    def show(self, view):
        """Returns the pressed key (or -1)."""
        if self.save:
            cv2.imwrite(self.save, view)
        if not self.enabled:
            return -1
        cv2.imshow("lekiwi dock", view)
        key = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty("lekiwi dock", cv2.WND_PROP_VISIBLE) < 1:
            return ord("q")
        return key


# --------------------------------------------------------------------------------------------------------------
def cmd_view(cap, gui):
    td = make_topdown(cap)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        tags = td.update(frame)
        view = td.view(frame)
        table = table_polygon(td, frame, tags[C.LEKIWI_ID]["z"]) if C.LEKIWI_ID in tags else None
        if table is not None:
            cv2.polylines(view, [table.astype(np.int32)], True, (0, 0, 255), 2)       # red = table edge
        draw_tags(view, tags)
        missing = [n for n, i in (("CART", C.CART_ID), ("LEKIWI", C.LEKIWI_ID)) if i not in tags]
        put_status(view, f"tags {sorted(tags)}" + (f"  MISSING {missing}" if missing else "  ok"))
        if gui.show(view) == ord("q") or not gui.enabled:
            for i, t in sorted(tags.items()):
                p = (t["xy"] - C.MAP_PX / 2) / PPM * 100
                print(f"tag {i}: x {p[0]:+.1f} cm  y {p[1]:+.1f} cm  height {t['z'] * 100:+.1f} cm  angle {t['angle']:+.0f} deg")
            if table is not None:
                print("table edge found; LeKiwi tag is", round(edge_distance(table, tags[C.LEKIWI_ID]["xy"]) / PPM * 100),
                      "cm inside it" if C.LEKIWI_ID in tags else "")
            else:
                print("TABLE EDGE NOT FOUND")
            break


def cmd_camcal(cap, gui, seconds=30.0):
    """Collects tag views at many tilts and positions, then solves for the focal length."""
    views, last = [], {}
    ok, frame = cap.read()
    h, w = frame.shape[:2]
    t0 = cv2.getTickCount()
    while (cv2.getTickCount() - t0) / cv2.getTickFrequency() < seconds and len(views) < 200:
        ok, frame = cap.read()
        if not ok:
            break
        for tag_id, quad in detect(frame):
            if tag_id not in last or np.abs(quad - last[tag_id]).max() > 0.03 * w:      # only views that differ
                last[tag_id] = quad
                views.append(quad)
        small = cv2.resize(frame, (960, 540))
        put_status(small, f"views {len(views)}: tilt and move a tag through the whole image")
        if gui.show(small) == ord("q"):
            break
    if len(views) < 25:
        sys.exit(f"only {len(views)} different views: need 25 or more")
    f, k1, rms = calibrate_focal(views, w, h)
    print(f"{len(views)} views: focal {f:.0f} px at width {w}, k1 {k1:+.3f}, rms {rms:.2f} px")
    if not (0.4 * w < f < 2.5 * w) or rms > 2.0:
        sys.exit("result looks wrong, not saved: use more tilted views")
    save_calib(cam_f=round(f * C.CAM_W / w, 1), cam_k1=round(k1, 4))


def see(cap, td, tag_id, frames=8):
    """Median pose of one tag over a few frames (robot must be still). None if not seen."""
    xs, angles = [], []
    for _ in range(frames):
        ok, frame = cap.read()
        t = td.update(frame).get(tag_id) if ok else None
        if t is not None:
            xs.append(t["xy"]); angles.append(t["angle"])
    if len(xs) < frames // 2:
        return None
    ref = angles[0]
    return dict(xy=np.median(xs, axis=0), angle=wrap(ref + float(np.median([wrap(a - ref) for a in angles]))))


def run_for(cap, robot, seconds, vx=0.0, vy=0.0, wz=0.0):
    t0 = robot.now()
    while robot.now() - t0 < seconds:
        robot.drive(vx, vy, wz)
        cap.read()
    robot.stop()
    t0 = robot.now()
    while robot.now() - t0 < 0.6:              # let it settle
        cap.read()


def turn_blind(cap, robot, angle_deg, scale=1.0):
    """Turn on the spot by angle_deg (counter-clockwise positive) without the camera: integrates the turn rate
    measured from the wheel speeds (times `scale`). Returns the measured angle. Not interruptible from the keyboard."""
    done, last, sign = 0.0, robot.now(), math.copysign(1.0, angle_deg)
    while abs(angle_deg) - abs(done) > 0.5:
        left = abs(angle_deg) - abs(done)
        robot.drive(0.0, 0.0, sign * clip(max(8.0, 2.0 * left), C.W_TURN))
        cap.read()
        rate, now = robot.read_turn_rate(), robot.now()
        if rate is not None:
            done += rate * scale * (now - last)
        last = now
    robot.stop()
    t0 = robot.now()
    while robot.now() - t0 < 0.8:              # let it settle
        cap.read()
    return done


def rot_matrix(angle_deg):
    r = math.radians(angle_deg)
    return np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])


def center_of(k, cal):
    """The LeKiwi's turning centre, from its tag pose (map pixels)."""
    return k["xy"] + rot(np.array(cal["center_off"]) * PPM, k["angle"])


def bearing(a, b):
    """Map angle (deg) of the direction from a to b."""
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def cmd_calibrate(cap, robot):
    """Jog 5 cm BACKWARD (away from the arm side), turn 45 deg left, then undo both. Finds: which way the tag points
    on the robot, where the turning centre is under the tag, and how far off the wheel turn measurement is."""
    td = make_topdown(cap)
    a = see(cap, td, C.LEKIWI_ID)
    if a is None:
        sys.exit(f"LeKiwi tag (ID {C.LEKIWI_ID}) not seen")
    run_for(cap, robot, 0.85, vx=-0.06)
    b = see(cap, td, C.LEKIWI_ID)
    odo = turn_blind(cap, robot, 45.0)
    c = see(cap, td, C.LEKIWI_ID)
    turn_blind(cap, robot, -45.0)
    run_for(cap, robot, 0.85, vx=0.06)
    if b is None or c is None:
        sys.exit("lost the LeKiwi tag during the jog. Nothing saved.")
    move = a["xy"] - b["xy"]                     # forward = opposite of the backward jog
    turn = -wrap(c["angle"] - b["angle"])        # counter-clockwise positive, seen by the camera
    print(f"moved {np.linalg.norm(move) / PPM * 100:.1f} cm (commanded 5), turned {turn:+.1f} deg by camera, "
          f"{odo:+.1f} deg by wheels")
    if np.linalg.norm(move) < 0.02 * PPM or abs(turn) < 15:
        sys.exit("robot barely moved: check power / wheels. Nothing saved.")
    if turn < 0:
        sys.exit("robot turned the wrong way for a left-turn command: wheel motors 7/8/9 in another order? Nothing saved.")
    off = np.linalg.solve(rot_matrix(b["angle"]) - rot_matrix(c["angle"]), c["xy"] - b["xy"]) / PPM
    save_calib(heading_offset=round(wrap(bearing(b["xy"], a["xy"]) - a["angle"]), 1),
               center_off=[round(float(v), 4) for v in off], odo_scale=round(turn / odo, 3))


def cmd_teach(cap, robot):
    """Start with the LeKiwi in the final ACT pose (its tag may be hidden by the arm). Turns on the spot in steps
    until the tag shows, saves what it sees, then turns back to where it started. Needs no earlier calibration."""
    def shows():
        """LeKiwi tag found in at least 6 of 10 frames (plain detection: the map needs this tag before it exists)."""
        return sum(C.LEKIWI_ID in dict(detect(cap.read()[1])) for _ in range(10)) >= 6

    total = 0.0
    while not shows() and abs(total) < 330:
        total += turn_blind(cap, robot, C.TEACH_STEP_DEG)
    if not shows():
        if abs(total) > 0.5:
            turn_blind(cap, robot, -total)
        sys.exit("LeKiwi tag never seen in a full turn. Turned back. Nothing saved.")
    td = make_topdown(cap)
    k = see(cap, td, C.LEKIWI_ID, 10)
    if k is not None and abs(total) < 300:       # one more step, so that it is not at the very edge of being visible
        extra = turn_blind(cap, robot, C.TEACH_STEP_DEG)
        k2 = see(cap, td, C.LEKIWI_ID, 10)
        if k2 is not None:
            total, k = total + extra, k2
        else:
            turn_blind(cap, robot, -extra)
            k = see(cap, td, C.LEKIWI_ID, 10)
    c = see(cap, td, C.CART_ID, 15)
    if abs(total) > 0.5:
        turn_blind(cap, robot, -total)
    print(f"turned {total:+.1f} deg (wheel measurement) to show the tag, then back")
    if k is None or c is None:
        sys.exit(f"LeKiwi tag {'ok' if k else 'NEVER SEEN'}, cart tag {'ok' if c else 'NOT SEEN'}. Nothing saved.")
    # raw observation, in the cart tag's frame; turned into the dock pose once `calibrate` has run (see dock_pose)
    save_calib(teach=dict(tag_rel=[round(float(v), 2) for v in rot(k["xy"] - c["xy"], -c["angle"])],
                          tag_yaw=round(wrap(k["angle"] - c["angle"]), 1), turned=round(total, 1),
                          cam_rel=[round(float(v), 1) for v in rot(td.camera_xy - c["xy"], -c["angle"])]))
    print(f"taught: LeKiwi tag {np.linalg.norm(k['xy'] - c['xy']) / PPM * 100:.1f} cm from the cart tag")


def dock_pose(cal):
    """From the teach observation and the calibration: (centre in the cart tag's frame in map pixels, tag angle in
    the ACT pose relative to the cart tag, tag angle relative to the direction towards the camera while driving)."""
    t = cal["teach"]
    center = np.array(t["tag_rel"]) + rot(np.array(cal["center_off"]) * PPM, t["tag_yaw"])
    act_yaw = wrap(t["tag_yaw"] + t["turned"] * cal["odo_scale"])
    facing = wrap(t["tag_yaw"] - bearing(center, np.array(t["cam_rel"])))
    return center, act_yaw, facing


# --------------------------------------------------------------------------------------------------------------
def cmd_run(cap, robot, gui, max_s=None):
    cal = load_calib()
    for key, how in (("heading_offset", "calibrate"), ("center_off", "calibrate"), ("odo_scale", "calibrate"),
                     ("teach", "teach")):
        if key not in cal:
            sys.exit(f"'{key}' missing in {C.CALIB_FILE}: run `python dock.py {how}` first")
    dock_rel, dock_yaw, facing = dock_pose(cal)
    # Arm to its home pose first, slowly, wheels stopped. It is then held there for the whole drive and the flip,
    # so it cannot swing into anything on the way.
    arm_from, t0 = robot.read_arm(), robot.now()
    if max(abs(a - b) for a, b in zip(arm_from, C.ARM_HOME)) > 1.0:
        print("arm to home pose")
        while robot.now() - t0 < C.ARM_MOVE_S + 0.5:
            s = min(1.0, (robot.now() - t0) / C.ARM_MOVE_S)
            s = s * s * (3 - 2 * s)
            robot.set_arm([a + s * (b - a) for a, b in zip(arm_from, C.ARM_HOME)])
            robot.drive(0.0, 0.0, 0.0)
            cap.read()
    td = make_topdown(cap)
    state, paused = "WAIT", False
    cart = lock = anchor = None            # live cart pose, pose locked for this run, reference for "is it still"
    still_since = last_seen = hold_since = None
    wps, inflated, start_xy, center, yaw_hold, table, edge_start = None, None, None, None, None, None, 0.0
    arm_from, arm_t0 = None, None
    z_ref, bad_z, last_fail = None, 0, None
    run_goal = run_act = run_disc = None
    note = ""
    t_start = robot.now()

    def disc_centre(frame, c):
        """Centre of the cart's pink round top (where the cube sits), in map pixels. Found by colour near the cart
        tag; if that fails, a fixed offset from the tag is used."""
        view = td.view(frame)
        hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
        pink = cv2.inRange(hsv, (140, 15, 170), (180, 110, 255)) | cv2.inRange(hsv, (0, 15, 170), (12, 110, 255))
        pink = cv2.morphologyEx(pink, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        for cnt in sorted(cv2.findContours(pink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                          key=cv2.contourArea, reverse=True)[:3]:
            (x, y), r = cv2.minEnclosingCircle(cnt)
            if 0.06 * PPM < r < 0.17 * PPM and np.linalg.norm(np.array([x, y]) - c["xy"]) < 0.35 * PPM and \
                    cv2.contourArea(cnt) > 0.6 * math.pi * r * r:
                return np.array([x, y]), True
        return c["xy"] + rot(np.array(C.DISC_FROM_TAG_M) * PPM, c["angle"]), False

    def targets(c, start, frame):
        """Where the LeKiwi's centre must end up (map pixels) and its tag angle in the ACT pose.
        TARGET = "disc": DISC_STANDOFF_M from the middle of the pink disc, on the side the LeKiwi is already on.
        TARGET = "tag":  TAG_STANDOFF_M from the middle of the cart's ArUco tag, same idea, keeping clear of the disc.
        Either way it ends turned towards that point the same way as it was in the taught pose."""
        disc, seen = disc_centre(frame, c)
        if C.TARGET == "disc":
            taught = dock_rel - rot(disc - c["xy"], -c["angle"])          # disc middle -> taught LeKiwi centre
            turn = wrap(dock_yaw - bearing(taught, (0, 0)))
            side = (start - disc) / (np.linalg.norm(start - disc) + 1e-9)
            goal = disc + side * C.DISC_STANDOFF_M * PPM
            return goal, wrap(bearing(goal, disc) + turn), disc, seen
        turn = wrap(dock_yaw - bearing(dock_rel, (0, 0)))                 # taught tag angle minus direction to the cart tag
        reach = C.TAG_STANDOFF_M * PPM
        clear = (C.DISC_RADIUS_M + 0.125 + 0.03) * PPM                    # disc + wheel circle + 3 cm
        to_start = bearing(c["xy"], start)
        goal = c["xy"] + unit(to_start) * reach
        for off in sorted(range(-180, 180, 10), key=abs):                 # nearest direction that clears the disc
            p = c["xy"] + unit(to_start + off) * reach
            if np.linalg.norm(p - disc) >= clear:
                goal = p
                break
        return goal, wrap(bearing(goal, c["xy"]) + turn), disc, seen

    def yaw_cmd(err):
        """Map heading error (deg, clockwise positive) -> turn command (deg/s, counter-clockwise positive)."""
        return -clip(C.KP_YAW * err, C.W_MAX)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = robot.now()
            tags = td.update(frame)
            k, c = tags.get(C.LEKIWI_ID), tags.get(C.CART_ID)
            # The table is flat, so the LeKiwi tag's height over the map plane must stay the same wherever it drives.
            # If it changes, the 3D poses cannot be trusted (wrong focal length, camera moved, bad detection): stop.
            if k is not None:
                if state == "WAIT":
                    z_ref = k["z"] if z_ref is None else 0.9 * z_ref + 0.1 * k["z"]
                elif abs(k["z"] - z_ref) > C.HEIGHT_JUMP_M:
                    bad_z += 1
                    if bad_z >= 5 and state == "DRIVE":
                        robot.stop()
                        print(f"LeKiwi tag height went from {z_ref * 100:.1f} to {k['z'] * 100:.1f} cm: poses not "
                              "trustworthy -> stopped. Run camcal, check the tag sizes, check the camera did not move.")
                        state, lock, wps, paused = "WAIT", None, None, True
                    k = None                                     # do not steer on this reading
                else:
                    bad_z = 0
            if c is not None:
                cart = c
                if anchor is None or np.linalg.norm(c["xy"] - anchor["xy"]) > C.CART_STILL_M * PPM:
                    anchor, still_since = c, now
            if k is not None:
                last_seen = now
                heading = wrap(k["angle"] + cal["heading_offset"])
                center = center_of(k, cal)
            cmd = (0.0, 0.0, 0.0)

            # cart moved after we locked on to it -> start over
            if lock is not None and c is not None and np.linalg.norm(c["xy"] - lock["xy"]) > C.CART_MOVED_M * PPM:
                print("cart moved -> start over")
                state, lock, wps, anchor = "WAIT", None, None, None
            # too close to the table edge, and closer than where it started, and not at the goal -> stop and pause
            if state == "DRIVE" and k is not None and table is not None:
                edge = edge_distance(table, center)
                if edge < C.EDGE_STOP_M * PPM and edge < edge_start - 0.01 * PPM and \
                        np.linalg.norm(run_goal - center) > C.FINE_M * PPM:
                    robot.stop()
                    print(f"LeKiwi centre {edge / PPM * 100:.0f} cm from the table edge -> stopped. Move it, then press g.")
                    state, lock, wps, paused = "WAIT", None, None, True
            # (no table outline) left the allowed area -> stop and pause
            if state == "DRIVE" and k is not None and table is None and \
                    seg_dist(center, start_xy, run_goal) > (C.CORRIDOR_M + 0.05) * PPM and \
                    np.linalg.norm(center - lock["xy"]) > \
                    (C.CART_KEEPOUT_M + C.ROBOT_RADIUS_M + 0.04 + C.AROUND_M + 0.05) * PPM:
                print("LeKiwi left the allowed area -> stopped. Press g to plan again from here.")
                state, lock, wps, paused = "WAIT", None, None, True

            if state == "WAIT":
                still = 0.0 if still_since is None or c is None else now - still_since
                if paused:
                    note = "PAUSED - g to go"
                elif k is None or c is None:
                    note = "need tags: " + ", ".join(n for n, t in (("LEKIWI", k), ("CART", c)) if t is None)
                elif still < C.CART_SETTLE_S:
                    note = f"cart settling {still:.1f}/{C.CART_SETTLE_S:.0f}s"
                else:
                    goal, act, disc, disc_seen = targets(cart, center, frame)
                    keep = min(C.CART_KEEPOUT_M * PPM, 0.6 * np.linalg.norm(goal - disc))
                    body = C.EDGE_STOP_M * PPM          # widen the outline only as far as the wheels reach, so it
                                                        # cannot drive outwards past where it already stands
                    table = table_polygon(td, frame, z_ref, [(center, body), (goal, body), (disc, body)])
                    edge_cells = max(1, round(C.EDGE_STOP_M * PPM / CELL))
                    wps, _, inflated, st = plan((C.MAP_PX, C.MAP_PX), tags, center, goal, disc, keep,
                                                max(1, math.ceil(C.ROBOT_RADIUS_M * PPM / CELL)), C.CORRIDOR_M * PPM,
                                                C.AROUND_M * PPM, table, edge_cells)
                    how = "planned path"
                    if st != "ok" and table is not None and edge_distance(table, goal) > 0 and \
                            seg_dist(disc, center, goal) >= min(keep, np.linalg.norm(goal - disc)) - 2:
                        # No way through the safety margins, but the table is convex: a straight line between two
                        # points on it never comes closer to an edge than its ends do. It also clears the cart.
                        why, wps, st, how = st, [tuple(center), tuple(goal)], "ok", "straight line"
                        print(f"planner: {why} -> using the straight line (stays on the table, clears the cart)")
                    if st != "ok" and st != last_fail:
                        last_fail = st
                        print(f"plan failed: {st}. start {edge_distance(table, center) / PPM * 100:.0f} cm and goal "
                              f"{edge_distance(table, goal) / PPM * 100:.0f} cm inside the table edge, goal "
                              f"{np.linalg.norm(goal - disc) / PPM * 100:.0f} cm from the middle of the pink disc"
                              if table is not None else f"plan failed: {st}")
                    edge_start = edge_distance(table, center) if table is not None else 0.0
                    if st == "ok":
                        lock, state, start_xy, hold_since = cart, "DRIVE", center.copy(), None
                        run_goal, run_act, run_disc = goal, act, disc
                        robot.last_cart = cart                   # where the cart is, for the drive away later
                        yaw_hold = k["angle"]             # keep the direction it starts in: the tag is visible there
                        print(f"goal {np.linalg.norm(goal - center) / PPM * 100:.0f} cm away, {how}, "
                              + ("table edge found" if table is not None else "TABLE EDGE NOT FOUND: corridor limit only")
                              + (f"; stopping {np.linalg.norm(goal - disc) / PPM * 100:.0f} cm from the middle of the pink disc "
                                 f"({'found by colour' if disc_seen else 'NOT found by colour: fixed offset from the tag'})"
                                 if C.TARGET == "disc" else
                                 f"; stopping {np.linalg.norm(goal - cart['xy']) / PPM * 100:.0f} cm from the cart tag"))
                    else:
                        note = "plan failed: " + st

            elif k is None:
                lost = now - last_seen > C.LOST_TIMEOUT_S
                note = f"{state}: LeKiwi tag not seen" + (" -> stopped" if lost else "")
                if state == "DRIVE" and not lost:
                    cmd = None                                   # brief dropout: keep the last command

            elif state == "DRIVE":
                # Slide along the path in any direction (the base is omnidirectional) WITHOUT turning: the body keeps
                # the direction it had at the start, where the camera could see its tag. Point its back at the cart
                # and it simply reverses to it.
                goal, act = run_goal, run_act
                dist = float(np.linalg.norm(goal - center)) / PPM
                tgt = goal if dist < C.FINE_M else lookahead(wps, center, C.LOOKAHEAD_M * PPM)[0]
                e = (tgt - center) / PPM
                speed = clip(max(C.KP_POS * dist, 0.015), C.V_APPROACH if dist < C.FINE_M else C.V_DRIVE)
                v_map = e / (np.linalg.norm(e) + 1e-9) * speed
                yaw_err = wrap(yaw_hold - k["angle"])
                w = yaw_cmd(yaw_err) if abs(yaw_err) > 1.5 else 0.0
                if abs(yaw_err) > C.YAW_FIRST_DEG or dist <= 0.6 * C.DOCK_TOL_M:
                    v_map = np.zeros(2)
                fwd = unit(heading)
                left = np.array([fwd[1], -fwd[0]])
                cmd = (float(v_map @ fwd), float(v_map @ left), w)
                inside = dist <= C.DOCK_TOL_M and abs(yaw_err) <= 8
                hold_since = (hold_since or now) if inside else None
                note = f"DRIVE  {dist * 100:.1f} cm to go  yaw err {yaw_err:+.0f} deg"
                if inside and now - hold_since >= C.DOCK_HOLD_S:
                    robot.stop()
                    cmd = (0.0, 0.0, 0.0)
                    flip = -wrap(act - k["angle"])                # counter-clockwise positive
                    print(f"in position ({dist * 100:.1f} cm off). Turning {flip:+.0f} deg into the ACT pose, no camera.")
                    turned = turn_blind(cap, robot, flip, cal["odo_scale"])
                    robot.last_flip = turned                      # mission.py turns back by this after the pick
                    now = robot.now()
                    state, arm_from, arm_t0 = "ARM", robot.read_arm(), now
                    print(f"turned {turned:+.1f} deg (wheel measurement)")

            if state == "ARM":
                s = min(1.0, (now - arm_t0) / C.ARM_MOVE_S)
                s = s * s * (3 - 2 * s)                                           # smooth start and stop
                robot.set_arm([a + s * (b - a) for a, b in zip(arm_from, C.ARM_READY)])
                note = f"ARM  {s * 100:.0f}%"
                if s >= 1.0 and max(abs(a - b) for a, b in zip(robot.read_arm()[:5], C.ARM_READY[:5])) < 4.0:
                    state = "DONE"
                    print("arm in the ACT start pose. READY.")
            elif state == "DONE":
                note = "DOCKED - ready for ACT.  q = quit (arm keeps holding)"

            if cmd is not None:
                robot.drive(*cmd)

            key = -1
            if gui.enabled or gui.save:               # drawing costs time: skip it when nobody looks
                view = td.view(frame)
                if inflated is not None and state == "DRIVE":
                    big = cv2.resize(inflated, (inflated.shape[1] * CELL, inflated.shape[0] * CELL), interpolation=cv2.INTER_NEAREST)
                    roi = view[:big.shape[0], :big.shape[1]]
                    roi[big == 1] = (roi[big == 1] * 0.5 + np.array([0, 82, 127])).astype(np.uint8)
                if wps and state == "DRIVE":
                    cv2.polylines(view, [np.array(wps, np.int32)], False, (255, 0, 255), 2)
                if table is not None:
                    cv2.polylines(view, [table.astype(np.int32)], True, (0, 0, 255), 2)
                draw_tags(view, tags)
                if k is not None:
                    cv2.circle(view, tuple(center.astype(int)), int(C.ROBOT_RADIUS_M * PPM), (0, 255, 255), 1)
                if run_goal is not None:
                    cv2.drawMarker(view, tuple(run_goal.astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
                    cv2.circle(view, tuple(run_disc.astype(int)), 5, (0, 255, 0), -1)
                put_status(view, note)
                key = gui.show(view)
            if key == ord("q"):
                break
            if key == ord(" "):
                robot.stop()
                paused, state, lock, wps = True, "WAIT", None, None
                print("stopped (g to go)")
            if key == ord("g"):
                paused = False
            if max_s is not None and (state == "DONE" or now - t_start > max_s):
                return state, note
    finally:
        robot.stop()
    return state, note


# --------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["view", "camcal", "calibrate", "teach", "run", "relax"])
    ap.add_argument("--sim", action="store_true", help="simulated camera and robot")
    ap.add_argument("--no-gui", action="store_true", help="no window (view: print the tags once and exit)")
    ap.add_argument("--save", help="also write each displayed image to this file")
    ap.add_argument("--max-s", type=float, help="run: exit when docked, or after this many seconds")
    args = ap.parse_args()
    gui = Gui(not args.no_gui, args.save)

    if args.sim:
        from sim import SimWorld
        cap = robot = SimWorld()
    else:
        cap = open_camera() if args.command != "relax" else None
        robot = None
        if args.command in ("calibrate", "teach", "run", "relax"):
            from robot import RealRobot
            robot = RealRobot()
    try:
        if args.command == "view":
            cmd_view(cap, gui)
        elif args.command == "camcal":
            cmd_camcal(cap, gui)
        elif args.command == "calibrate":
            cmd_calibrate(cap, robot)
        elif args.command == "teach":
            cmd_teach(cap, robot)
        elif args.command == "run":
            print("result:", cmd_run(cap, robot, gui, args.max_s))
    finally:
        if robot is not None:
            robot.close(relax=args.command == "relax")
        if cap is not None:
            cap.release()
        if gui.enabled:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
