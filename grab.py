"""
Scripted grab of the red cube: no neural network. Wrist camera + inverse kinematics.

The arm looks down, moves until the cube is where it was in the wrist picture of the demos at the same height,
steps down, closes. Works wherever the base is parked, as long as the cube is in reach and in view.

  python grab.py                  grab now (arm moves), from wherever the LeKiwi stands
  python grab.py learn DATASET    rebuild grab_targets.json from a LeRobot dataset folder (done once)
"""
import glob
import json
import math
import os
import sys
import time

import cv2
import numpy as np

import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
TARGETS = os.path.join(HERE, "grab_targets.json")
L1, L2, L3 = 0.1126, 0.1349, 0.16          # approx SO-101: upper arm, forearm, wrist to fingertips (m)
PITCH = 90.0                               # gripper pointing down
PAN_LIMITS, REACH_LIMITS = (-65.0, 35.0), (0.04, 0.23)
HEIGHT_TOP = -0.01                         # fingertip height relative to the shoulder (m) at the first look
OPEN, CLOSE = 38.0, 2.0


def fk(lift, elbow, wflex):
    a1 = math.radians(lift)
    a2 = a1 + math.radians(elbow)
    a3 = a2 + math.radians(wflex)
    return (L1 * math.sin(a1) + L2 * math.cos(a2) + L3 * math.cos(a3),
            L1 * math.cos(a1) - L2 * math.sin(a2) - L3 * math.sin(a3))


def _ik_at(reach, height, pitch, guess):
    q = np.array(guess, float)

    def pose(q):
        return np.array([q[0], q[1], min(88.0, max(-88.0, pitch - q[0] - q[1]))])

    for _ in range(60):
        err = np.array(fk(*pose(q))) - (reach, height)
        if np.abs(err).max() < 1e-4:
            break
        jac = np.column_stack([(np.array(fk(*pose(q + d))) - fk(*pose(q))) / 0.5 for d in np.eye(2) * 0.5])
        q = q - np.clip(np.linalg.lstsq(jac, err, rcond=1e-3)[0], -8, 8)
        q = np.clip(q, (-95, -95), (60, 95))
    return pose(q), float(np.abs(np.array(fk(*pose(q))) - (reach, height)).max())


def ik(reach, height, guess=(0.0, 20.0)):
    """(shoulder_lift, elbow, wrist_flex) in degrees for fingertips at (reach, height). The gripper points straight
    down (PITCH) when it can; otherwise the nearest pitch that reaches the point."""
    best = None
    for offset in (0, -8, 8, -16, 16, -24, 24, -32):
        q, error = _ik_at(reach, height, PITCH + offset, guess)
        if error < 0.002:
            return q
        if best is None or error < best[1]:
            best = (q, error)
    return best[0]


def cube_angle(frame):
    """How the cube's edges are turned in the picture (degrees, 0..90), or None."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 150, 70), (9, 255, 255)) | cv2.inRange(hsv, (170, 150, 70), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours or cv2.contourArea(max(contours, key=cv2.contourArea)) < 600:
        return None
    return cv2.minAreaRect(max(contours, key=cv2.contourArea))[2] % 90.0


def turn90(a):
    """Difference between two edge angles of a square: -45..45."""
    return (a + 45.0) % 90.0 - 45.0


def find_cube(frame):
    """(column, row, area) of the red cube, or None. The gripper is black, the cart pink, so red is enough."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 150, 70), (9, 255, 255)) | cv2.inRange(hsv, (170, 150, 70), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < 600:
        return None
    m = cv2.moments(best)
    return m["m10"] / m["m00"], m["m01"] / m["m00"], cv2.contourArea(best)


def learn(root):
    """Where the cube appears in the wrist picture at each fingertip height, in the last part of each demo approach."""
    import av
    import pyarrow.parquet as pq
    rows = pq.read_table(glob.glob(root + "/data/**/*.parquet", recursive=True)[0]).to_pylist()
    rows.sort(key=lambda r: r["index"])
    eps = {}
    for r in rows:
        eps.setdefault(r["episode_index"], []).append(r)
    wanted, grasp_heights, at_grasp, areas, angles = {}, [], set(), [], []
    for frames in eps.values():
        g = [r["action"][5] for r in frames]
        top = int(np.argmax(g))
        mid = (g[top] + min(g[top:])) / 2
        k = next(i for i in range(top, len(g)) if g[i] < mid)
        grasp_heights.append(fk(*frames[k]["observation.state"][1:4])[1])
        for i in range(max(0, k - 120), k, 4):
            wanted[frames[i]["index"]] = frames[i]["observation.state"]
        wanted[frames[k]["index"]] = frames[k]["observation.state"]
        at_grasp.add(frames[k]["index"])
    samples, offset = [], 0
    for path in sorted(glob.glob(f"{root}/videos/observation.images.wrist/**/*.mp4", recursive=True)):
        with av.open(path) as container:
            for i, frame in enumerate(container.decode(video=0)):
                state = wanted.get(offset + i)
                if state is not None:
                    cube = find_cube(frame.to_ndarray(format="bgr24"))
                    pitch = state[1] + state[2] + state[3]
                    if cube and offset + i in at_grasp:
                        areas.append(cube[2])
                        angles.append(cube_angle(frame.to_ndarray(format="bgr24")))
                    if cube and 65 < pitch < 115:
                        samples.append((fk(*state[1:4])[1], cube[0], cube[1]))
            offset += i + 1
    s = np.array(samples)
    grasp = float(np.median(grasp_heights))
    table = []
    for h in np.arange(grasp, HEIGHT_TOP + 0.001, 0.015):
        near = s[np.abs(s[:, 0] - h) < 0.012]
        if len(near) >= 15:
            table.append([round(float(h), 4), round(float(np.median(near[:, 1]))), round(float(np.median(near[:, 2])))])
    area = float(np.median(areas))
    wave = np.exp(1j * np.radians(np.array(angles) * 4))                  # average of angles that repeat every 90
    angle = float(np.degrees(np.angle(wave.mean())) / 4 % 90)
    print(f"cube edge angle at the grabs {angle:.0f} deg (agreement {abs(wave.mean()):.2f})")
    json.dump({"grasp_height": round(grasp, 4), "grasp_area": round(area), "grasp_angle": round(angle, 1),
               "targets": table}, open(TARGETS, "w"), indent=1)
    print(f"cube area when the demos grabbed: {area:.0f} px")
    print(f"{len(s)} samples; grasp height {grasp * 100:.1f} cm; (height m, column, row): {table}")


def run_grab(robot, wrist, gui):
    """Returns True with the cube in the gripper, arm in the carry pose."""
    from mission import move_arm
    from policy import holding
    data = json.load(open(TARGETS))
    table = np.array(data["targets"])

    def target(height):
        return np.array([np.interp(height, table[:, 0], table[:, 1]), np.interp(height, table[:, 0], table[:, 2])])

    pan, reach, height = -22.0, 0.14, HEIGHT_TOP
    roll, image_turn = -90.0, 0.0          # wrist rotation, and how far that has turned the wrist picture
    log_dir = os.path.join(HERE, "logs", time.strftime("grab_%H%M%S"))
    os.makedirs(log_dir, exist_ok=True)
    shots = [0]
    print("recording to", log_dir)

    def go(seconds=0.35):
        q = ik(reach, height)
        move_arm(robot, wrist, [pan, q[0], q[1], q[2], roll, OPEN], seconds, settle=0.15)

    def look():
        for _ in range(3):
            wrist.grab()
        ok, frame = wrist.read()
        cube = find_cube(frame) if ok else None
        view = frame.copy()
        want = target(height)
        cv2.drawMarker(view, (int(want[0]), int(want[1])), (0, 255, 255), cv2.MARKER_CROSS, 30, 2)
        if cube:
            cv2.circle(view, (int(cube[0]), int(cube[1])), 8, (0, 255, 0), 2)
        cv2.putText(view, f"IK GRAB  height {height * 100:.1f}  reach {reach * 100:.1f}  pan {pan:.0f}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        shots[0] += 1
        cv2.imwrite(os.path.join(log_dir, f"{shots[0]:03d}_h{height * 100:+.1f}_r{reach * 100:.1f}_p{pan:+.0f}.jpg"), view)
        if gui.show(view) in (ord("q"), ord(" ")):
            raise KeyboardInterrupt
        return cube

    def centre(tries, tolerance):
        """Moves pan and reach until the cube sits at the target pixel for the current height."""
        nonlocal pan, reach
        lost = 0
        for _ in range(tries):
            cube = look()
            if cube is None:
                lost += 1
                if lost > 3:
                    return False
                continue
            du, dv = np.array(cube[:2]) - target(height)
            if abs(du) < tolerance and abs(dv) < tolerance:
                return True
            print(f"  h {height * 100:+.1f}: cube is {du:+.0f} px sideways, {dv:+.0f} px vertical from the target")
            # picture right = pan right (+), picture up = further from the base (undo the turn of the wrist first)
            c, sn = math.cos(math.radians(-image_turn)), math.sin(math.radians(-image_turn))
            du, dv = c * du - sn * dv, sn * du + c * dv
            pan = float(np.clip(pan + np.clip(0.035 * du, -5, 5), *PAN_LIMITS))
            reach = float(np.clip(reach - np.clip(0.00012 * dv, -0.015, 0.015), *REACH_LIMITS))
            go()
        return True                                           # close enough to carry on; the cube was seen

    go(2.0)
    if look() is None:                                        # the wrist camera does not see it: ask the RealSense
        from rs_guide import guide

        def move(p, r, h, grip, seconds):
            q = ik(r, h)
            move_arm(robot, wrist, [p, q[0], q[1], q[2], roll, grip], seconds, settle=0.2)

        try:
            aim = guide(move, gui, pan, reach, height, (PAN_LIMITS, REACH_LIMITS))
        except RuntimeError as e:                             # no RealSense / no frames: fall back to searching
            print("RealSense:", e)
            aim = None
        if aim:
            pan, reach = aim
    if look() is None:                                        # search for it
        for pan, reach in ((-35, 0.14), (-8, 0.14), (-22, 0.19), (-22, 0.09), (-45, 0.17), (5, 0.17)):
            go(0.8)
            if look() is not None:
                break
        else:
            print("grab: no red cube in view")
            return False
    for height in np.arange(HEIGHT_TOP, data["grasp_height"], -0.015):
        go(0.4)
        if not centre(10, 28) and height > data["grasp_height"] + 0.035:
            print("grab: lost sight of the cube")
            return False
    def edge():
        angles = []
        for _ in range(3):
            for _ in range(3):
                wrist.grab()
            ok, frame = wrist.read()
            a = cube_angle(frame) if ok else None
            if a is not None:
                angles.append(a)
        return None if len(angles) < 2 else angles[0] + float(np.median([turn90(a - angles[0]) for a in angles]))

    def align_wrist():
        """Rotates the wrist so that the cube's edges sit as they did when the demos grabbed it."""
        nonlocal roll, image_turn
        before = edge()
        if before is None or abs(turn90(before - data["grasp_angle"])) < 7:
            return
        roll = -90.0 + 14.0
        go(0.5)
        centre(8, 40)
        after = edge()
        gain = 0.0 if after is None else turn90(after - before) / 14.0          # picture degrees per wrist degree
        if abs(gain) < 0.4:
            roll = -90.0
        else:
            roll = float(np.clip(-90.0 - turn90(before - data["grasp_angle"]) / gain, -135.0, -45.0))
        image_turn = gain * (roll + 90.0)
        print(f"  wrist rotated to {roll:.0f} to line up with the cube")
        go(0.5)

    height = HEIGHT_TOP - 0.03
    go(0.5)
    centre(12, 30)
    align_wrist()
    # Last part: small steps down, re-centring after each, until the cube looks as big as when the demos grabbed it.
    # The picture decides the height, so a calibration that reads a bit differently does not matter.
    height = data["grasp_height"] + 0.007
    lowest = data["grasp_height"] - 0.035
    while True:
        go(0.35)
        centre(20, 16)
        cube = look()
        size = 0.0 if cube is None else cube[2] / data["grasp_area"]
        q = ik(reach, height)
        blocked = abs(robot.read_arm()[1] - q[0]) > 7.0          # the arm cannot follow: it is touching something
        print(f"  h {height * 100:+.1f}: cube is {size * 100:.0f}% of its size at the demo grabs")
        if size >= C.GRAB_SIZE or height <= lowest or blocked or cube is None:
            break
        height -= 0.006
    height += C.GRAB_HEIGHT_OFFSET
    pan += C.GRAB_PAN_OFFSET
    reach += C.GRAB_REACH_OFFSET
    if C.GRAB_PAN_OFFSET or C.GRAB_REACH_OFFSET or C.GRAB_HEIGHT_OFFSET:
        go(0.4)
    q = ik(reach, height)
    move_arm(robot, wrist, [pan, q[0], q[1], q[2], roll, CLOSE], 1.0, settle=1.2)
    height = HEIGHT_TOP
    q = ik(reach, height)
    move_arm(robot, wrist, [pan, q[0], q[1], q[2], roll, CLOSE], 1.5, settle=0.5)
    state = robot.read_arm()
    got = holding(state, [0, 0, 0, 0, 0, CLOSE])
    print(f"grab: gripper at {state[5]:.0f} -> {'holding the cube' if got else 'EMPTY'}")
    return got


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "learn":
        learn(sys.argv[2])
        sys.exit()
    from dock import Gui
    from policy import open_policy_camera
    from robot import RealRobot
    cap = open_policy_camera(C.WRIST_CAM)
    robot, gui = RealRobot(), Gui(True)
    try:
        print("result:", "got it" if run_grab(robot, cap, gui) else "no cube")
    except KeyboardInterrupt:
        print("stopped")
    finally:
        robot.close()
        cap.release()
        cv2.destroyAllWindows()
