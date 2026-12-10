"""All settings for LeKiwi -> pink cart docking. Tune here only."""

# ---- Tags (dictionary DICT_4X4_50, same as the pink cart's path planner) ----
CART_ID = 10                 # tag on the pink cart
LEKIWI_ID = 2                # tag on top of the LeKiwi
OBSTACLE_IDS = (0, 3, 4)     # obstacle tags
# Printed side length of the black square, in metres. MEASURE BOTH WITH A RULER: a wrong ratio shifts the dock pose.
TAG_SIZE_M = {CART_ID: 0.090, LEKIWI_ID: 0.090}   # ESTIMATED from the table width, not measured
DEFAULT_TAG_M = 0.12         # every other tag
OBSTACLE_SCALE = 1.2         # obstacle = tag square enlarged by this factor

# ---- Camera (fixed, looks at the scene from any angle; must not move during a run) ----
CAM_INDEX = 1                # 0 = laptop camera, 1 = USB camera, 2 = OBS virtual camera (on this PC)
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
HEIGHT_JUMP_M = 0.04         # LeKiwi tag height over the table changed this much: the 3D poses are wrong -> stop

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
