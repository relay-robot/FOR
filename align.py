"""Line the real set-up up with how it was during recording. Live picture blended over a training frame. q = quit.

  python align.py          top camera: move the CAMERA until cup, window sill and pink disc coincide
  python align.py wrist    puts the arm in the policy's start pose (it MOVES), leaves the wheels free; then push the
                           LEKIWI (or the cart) by hand until the cube and cart coincide
"""
import sys

import cv2

import config as C
from policy import open_policy_camera

wrist = len(sys.argv) > 1 and sys.argv[1] == "wrist"
index = C.WRIST_CAM if wrist else C.POLICY_TOP_CAM
if index is None:
    sys.exit("that camera is not plugged in")
reference = cv2.resize(cv2.imread("wrist_reference.png" if wrist else "top_reference.png"), (640, 480))
cap = open_policy_camera(index)
if wrist:
    from mission import move_arm
    from robot import RealRobot
    robot = RealRobot()
    try:
        move_arm(robot, cap, C.ARM_POLICY_START, C.ARM_MOVE_S)
    finally:
        robot.close()                      # wheels free, the arm keeps holding the pose
while True:
    ok, frame = cap.read()
    if not ok:
        break
    view = cv2.addWeighted(frame, 0.5, reference, 0.5, 0)
    cv2.putText(view, "push the LeKiwi until the doubles merge (cube, pink disc). q = quit" if wrist else
                "move the camera until the doubles merge (cup, window sill, pink disc). q = quit", (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.imshow("align", cv2.resize(view, (960, 720)))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
