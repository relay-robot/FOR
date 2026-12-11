"""All settings for LeKiwi -> pink cart docking. Tune here only."""

import os

# ---- Tags (dictionary DICT_4X4_50, same as the pink cart's path planner) ----
CART_ID = 11                 # tag on the pink car
LEKIWI_ID = 12               # tag on top of the LeKiwi
OBSTACLE_IDS = (31, 32, 33)  # obstacle tags
PARK_ID = 24                 # tag where the LeKiwi parks after dropping the cube
PARK_STANDOFF_M = 0.0        # 0 = its centre goes onto the tag
DROP_ID = 22                 # tag standing behind the box
# Printed side length of the black square, in metres. MEASURE BOTH WITH A RULER: a wrong ratio shifts the dock pose.
TAG_SIZE_M = {CART_ID: 0.090, LEKIWI_ID: 0.090}   # as printed by make_tags.py
DEFAULT_TAG_M = 0.12         # every other tag
REFERENCE_ID = 41            # reference tag for camera 1; camera 2 uses 42 (distance measured by tape)
REFERENCE2_ID = 42
TAG_SIZE_M[REFERENCE2_ID] = 0.15
TAG_SIZE_M[REFERENCE_ID] = 0.15
OBSTACLE_SCALE = 1.2         # obstacle = tag square enlarged by this factor

# ---- Camera (fixed, looks at the scene from any angle; must not move during a run) ----
def _camera_index(name, fallback):
    """Camera number for a device name. Numbers change when cameras are replugged, names do not. The order of
    ffmpeg's DirectShow list is the order OpenCV (CAP_DSHOW) numbers them in."""
    import subprocess
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "dshow", "-list_devices", "true", "-i", "dummy"],
                             capture_output=True, text=True, errors="ignore", timeout=20).stderr
    except (OSError, subprocess.TimeoutExpired):
        return fallback
    names = [line.split('"')[1] for line in out.splitlines() if line.rstrip().endswith("(video)")]
    if name in names:
        return names.index(name)
    if fallback is not None:
        print(f"WARNING: camera '{name}' not found (cameras: {names}); using number {fallback}")
    return fallback


TOP_CAMERA_NAME = "USB Camera"          # the still camera
WRIST_CAMERA_NAME = "USB2.0_CAM1"       # the camera on the arm
CAM_INDEX = _camera_index(TOP_CAMERA_NAME, 0)
# The policy's "top" view was recorded with a DIFFERENT camera from the tag camera: a low view across the cart.
POLICY_TOP_NAME = "Intel(R) RealSense(TM) Depth Camera 435i RGB"
POLICY_TOP_CAM = _camera_index(POLICY_TOP_NAME, None)      # None = not plugged in; never replaced by another camera
CAM_W, CAM_H = 1920, 1080
CAM_F = 1300.0               # focal length in pixels at CAM_W. `python dock.py camcal` measures and saves it.
CAM_K1 = 0.0                 # radial distortion, also set by camcal

# ---- Bird's-eye map (built from the tags' 3D poses; origin = where the cart tag was first seen) ----
MAP_PX = 720                 # map is MAP_PX x MAP_PX pixels
MAP_PPM = 300.0              # pixels per metre  -> 2.4 m x 2.4 m
CELL = 10                    # planning cell in map pixels (3.3 cm)

# ---- Robot ----
PORT = "COM3"
ROBOT_ID = "lekiwi"          # calibration name
WHEEL_DIAMETER_M = 0.085     # real wheels; LeRobot assumes 0.10 (same correction as robot_node.py)
ROBOT_RADIUS_M = 0.17        # keep-out radius of the LeKiwi for planning
CART_KEEPOUT_M = 0.13        # hard obstacle radius around the middle of the cart's pink disc
DISC_FROM_TAG_M = (-0.185, 0.060)   # middle of the pink disc in the cart tag's frame; used only when the disc is
                             # not found by colour (estimated from a picture)
LEKIWI_TAG_HEIGHT_M = 0.103  # LeKiwi tag above the table top (measured by the camera: table -7.7 cm, tag +2.6 cm)
EDGE_STOP_M = 0.135          # stop if the LeKiwi centre gets this close to the table edge (wheels are 12.5 cm out)
# Used only when the table outline cannot be found in the picture:
CORRIDOR_M = 0.30            # the LeKiwi tag may not leave this distance from the straight line start -> pre-dock
                             # (there is NO table-edge detection: this is the only thing keeping it on the table)
AROUND_M = 0.12              # it may also go round the cart, this far outside the pre-dock distance

# ---- Speeds (kept low on purpose) ----
V_DRIVE = 0.06               # m/s on the path
V_APPROACH = 0.05            # m/s in the final approach
W_MAX = 35.0                 # deg/s
KP_YAW = 1.5                 # deg/s per deg of heading error
KP_POS = 1.2                 # m/s per m of position error (final approach)
YAW_FIRST_DEG = 40           # heading error above this: stand still and rotate first
FINE_M = 0.10                # this close to the goal: straight line, slow
LOOKAHEAD_M = 0.15

# ---- Docking ----
TARGET = "disc"              # "disc" = go to the middle of the cart's pink disc, "tag" = go to the cart's ArUco tag
DISC_STANDOFF_M = 0.33       # "disc": the LeKiwi centre stops this far from the middle of the disc
                             # (disc 11 cm + wheels 12.5 cm + 3.5 cm spare). Smaller = closer; under 0.24 it touches.
TAG_STANDOFF_M = 0.24        # the LeKiwi centre stops this far from the middle of the cart's tag
                             # (wheels reach 12.5 cm, the tag card about 7 cm: 4 cm spare). Smaller = closer.
DISC_RADIUS_M = 0.11         # the cart's pink disc; the LeKiwi keeps its wheels 3 cm clear of it
YAW_TOL_DEG = 3.0
DOCK_TOL_M = 0.012
DOCK_HOLD_S = 0.5            # must stay inside the tolerances this long
CART_SETTLE_S = 2.0          # cart must be still this long before the LeKiwi starts
CART_STILL_M = 0.015         # ... moving less than this
CART_MOVED_M = 0.05          # cart moved more than this during a run: stop and start over
LOST_TIMEOUT_S = 0.6         # LeKiwi tag unseen this long: stop (0.6: the wires on the tag make it drop out often)
HEIGHT_JUMP_M = 0.08         # LeKiwi tag height over the table changed this much: the 3D poses are wrong -> stop

# ---- Final turn without the camera (the arm hides the LeKiwi tag in the ACT pose) ----
# The LeKiwi slides to its final position sideways, always keeping the side with the tag towards the camera.
# Only then it turns on the spot into the ACT pose, measuring the turn with its wheel speeds.
W_TURN = 30.0                # deg/s
TEACH_STEP_DEG = -30.0       # teach: turn in steps of this size until the tag shows (counter-clockwise positive)

# ---- Arm ----
# Median first frame of the 48 demos in pick_A_wrist_clean (deg; gripper 0-100).
ARM_READY = (-21.0, -97.0, 56.0, 88.0, -87.7, 25.0)
ARM_HOME = ARM_READY         # the arm is put here before anything drives and held there the whole run
ARM_MOVE_S = 3.0             # time to reach ARM_READY
ARM_MAX_STEP_DEG = 5.0       # largest joint step per command

CALIB_FILE = "dock_calib.json"   # written by camcal, calibrate and teach

# ---- Pick policy and drop (mission.py) ----
WREN_REPO = os.environ.get("WREN_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "wren_train", "wren"))
WRIST_CAM = _camera_index(WRIST_CAMERA_NAME, 1)
POLICY_TASK = "Pick up the cube from the cart and hold it in the carry pose"
RTC_PINNED_STEPS = 4         # Wren: steps of the old plan that the new one must keep (trained for up to 4)
SUBSTEPS = 3                 # arm targets sent per policy step, interpolated
POLICY_EXEC_STEPS = (30, 5)  # actions run before looking again: (ACT at 30 Hz, Wren at 10 Hz)
# From pick_A_2cam_clean (medians over 57 demos).
ARM_POLICY_START = (-26.9, -81.7, 44.0, 88.0, -90.8, 35.3)
ARM_CARRY = (-26.1, -81.7, 43.7, 88.0, -90.7, 14.0)
GRIP_CLOSED_CMD = 8.0        # commanded gripper below this = told to close
GRIP_GAP = 5.0               # ... and the fingers stay this much more open than told = something is in them
GRIP_HOLD_MIN = 8.0
GRIP_OPEN = 40.0
CARRY_TOL_DEG = 12.0
PICK_MIN_S = 5.0
PICK_TIMEOUT_S = 60.0
DROP_STANDOFF_M = 0.30       # LeKiwi centre to the drop tag when releasing
PLACE_ID = 23                # ID of the tag inside the box (seen only by the wrist camera)
PLACE_MIN_SIDE_PX = 18       # smaller detections are noise
DROP_AIM = (405, 250)         # point in the 640x480 wrist picture where the box tag is brought before releasing
ARM_LOOK = (-15.1, 4.7, 21.9, 71.1, -87.3, 24.7)   # arm looking down into the box (read from the arm, posed by hand)

# ---- Scripted grab (grab.py) ----
GRAB_SIZE = 0.9              # go down until the cube looks this big, compared with the demo grabs (higher = lower)
# corrections applied just before closing:
GRAB_PAN_OFFSET = 0.0        # degrees; + = further right
GRAB_REACH_OFFSET = 0.0      # metres; + = further from the base
GRAB_HEIGHT_OFFSET = 0.0     # metres; - = lower

# ---- Parking with the wrist camera (fallback) ----
PARK_NEAR_ROW = 330          # tag this low in the 480-row wrist picture = just below the gripper
PARK_LAST_M = 0.18           # then drive this much further so that the LeKiwi is over it
PARK_MAX_TRAVEL_M = 0.8

# ---- Relay (relay.py) ----
CUBE_NEAR_TAG = 4.0          # the red cube counts as "on the car" within this many tag widths of the car's tag
