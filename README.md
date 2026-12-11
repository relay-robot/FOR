# lekiwi_dock

Drives a LeKiwi (omni base + SO-101 arm) to the pink cart, wherever the cart stops, and leaves it in the
pose the ACT pick policy starts from. One fixed USB camera watches both robots' ArUco tags.

Status (2026-12-10): works on the real robot for the tested cases. See "Known limits".

## What it does

1. Waits until the cart's tag (ID 10) has been still for 2 s.
2. Finds the table top in the picture; everything off the table is a wall for the planner.
3. Slides the LeKiwi (tag ID 2) to a spot `DISC_STANDOFF_M` from the middle of the cart's pink disc, on the
   side the LeKiwi already stands. It does **not** turn while driving, so the arm never hides its tag.
4. Turns on the spot into the taught ACT pose. The tag is hidden by the arm there, so this turn is measured
   with the wheel speeds, not the camera.
5. The arm is put in its home pose (= ACT start pose) before driving and held there.

## Setup

Needs Windows, [uv](https://docs.astral.sh/uv/), the LeKiwi on USB (`COM3`) with calibration id `lekiwi`
(file in `~/.cache/huggingface/lerobot/calibration/robots/lekiwi/`), and the USB camera.

```
powershell -ExecutionPolicy Bypass -File setup_env.ps1
```

## Use

```
.venv\Scripts\python dock.py view        # bird's-eye map, tags, table edge. Nothing moves.
.venv\Scripts\python dock.py run         # the docking. Keys: space = stop, g = go, q = quit
.venv\Scripts\python dock.py relax       # all motors off (the arm goes limp: hold it)
```

Before `run`: LeKiwi tag and cart tag both visible, LeKiwi's back (single wheel, tag side) roughly towards
the cart, no other program using the camera or `COM3`.

### One-time steps (results are saved in `dock_calib.json`)

```
.venv\Scripts\python dock.py calibrate   # 5 cm back, 45 deg turn, and back
.venv\Scripts\python dock.py teach       # LeKiwi placed by hand in the ACT pose first
.venv\Scripts\python dock.py camcal      # optional: wave a flat tag for 30 s to measure the focal length
```

Redo `calibrate` if the tag is moved on the LeKiwi. Redo `teach` to change the final pose.
The camera may be moved between runs, not during one.

## Settings (`config.py`)

| Setting | Meaning |
|---|---|
| `TARGET` | `"disc"`: go to the middle of the pink disc. `"tag"`: go to the cart's ArUco tag. |
| `DISC_STANDOFF_M` | Distance LeKiwi centre to disc middle at the end. Under 0.24 it touches the cart. |
| `TAG_STANDOFF_M` | Same, for `TARGET = "tag"`. |
| `TAG_SIZE_M` | Printed tag sizes. Currently estimated (9 cm), not measured. |
| `CAM_INDEX` | 1 = the USB camera on this PC. |
| `V_DRIVE`, `V_APPROACH` | Speeds, kept low. |
| `EDGE_STOP_M` | Stop if the LeKiwi centre gets this close to a table edge. |

## Files

| File | What |
|---|---|
| `dock.py` | Commands and the run loop. |
| `vision.py` | Tags to 3D poses to a bird's-eye map; table-top detection. |
| `planner.py` | Grid map, A*, path straightening (after `path_planning_robot/planner.py`). |
| `robot.py` | LeKiwi on the serial bus through LeRobot. |
| `sim.py`, `test_sim.py` | Simulated camera and robot; end-to-end test without hardware. |
| `dock_calib.json` | Saved calibration and taught pose of this robot. |

## Safety

- If the program or the PC freezes, the wheels keep their last speed. Only the power switch stops them.
- The final turn cannot be stopped from the keyboard and has no table-edge check.
- Within 10 cm of the goal the table-edge stop is off (the taught pose may be near an edge).
- Table detection is by colour (grey top, wood edge strip). If it prints `TABLE EDGE NOT FOUND`, only a
  30 cm corridor around the straight line limits the robot.
- The cables wrap by the turn angle on every run.

## Known limits

- Focal length and tag sizes are estimates. A height check stops the run if the 3D poses stop making sense.
- The cart's tag card slopes, so the map's level is taken from the LeKiwi tag: both tags must be visible
  together when a command starts.
- A wire across the LeKiwi tag is tolerated by a second detection pass; a covered tag is not.
- Starting the ACT policy after docking is not included.

## Relay: car and LeKiwi together

`relay.py` drives the pink car to tag 21 (`car_drive.py`, using the car's own planner in `../path_planning_robot`),
waits until the LeKiwi's camera sees the car standing still with the red cube, then starts the mission.

```
.venv\Scripts\python relay.py --car-cam N          # N = the second camera
.venv\Scripts\python relay.py --skip-car --check   # only test the hand-over, nothing moves
```

Tags (print with `make_tags.py`): 11 car, 12 LeKiwi, 21 meeting point, 22 box, 23 inside the box, 24 parking,
31-33 obstacles, 41/42 camera references. The car must be on the `rccar` 2.4 GHz hotspot.
