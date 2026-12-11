"""LeKiwi on the serial bus: base velocity commands, arm hold / move. Motors 1-6 arm, 7-9 wheels."""
import logging
import time

from config import ARM_MAX_STEP_DEG, PORT, ROBOT_ID, WHEEL_DIAMETER_M

logging.getLogger("lerobot.robots.utils").setLevel(logging.ERROR)   # "goal position clamped" spam

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
_WHEEL_SCALE = WHEEL_DIAMETER_M / 0.10      # LeRobot assumes 0.10 m wheels


class RealRobot:
    def __init__(self, port=PORT, robot_id=ROBOT_ID):
        from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig
        self.r = LeKiwi(LeKiwiConfig(port=port, id=robot_id, cameras={}, max_relative_target=ARM_MAX_STEP_DEG,
                                     disable_torque_on_disconnect=False))
        if not self.r.calibration:
            raise RuntimeError(f"No calibration file at {self.r.calibration_fpath}")
        self.r.connect(calibrate=False)          # motors on: the arm now holds its pose
        if not self._retry(lambda: self.r.is_calibrated):
            self.close(relax=True)
            raise RuntimeError("Calibration file does not match the values stored in the motors.")
        self.arm_target = self._retry(self.read_arm)
        print("MOTORS ARE ON. Keep a hand on the power switch.")

    @staticmethod
    def _retry(action, tries=5):
        """The servo bus now and then drops a reply ("There is no status packet!"): try again a few times."""
        for n in range(tries):
            try:
                return action()
            except ConnectionError:
                if n == tries - 1:
                    raise
                time.sleep(0.05)

    def now(self):
        return time.time()

    def read_arm(self):
        obs = self.r.get_observation()
        return [float(obs[f"arm_{j}.pos"]) for j in JOINTS]

    def set_arm(self, target):
        self.arm_target = [float(v) for v in target]

    def read_turn_rate(self):
        """Measured turn rate from the wheel speeds (deg/s, counter-clockwise positive). None on a bus error."""
        try:
            return float(self.r.get_observation()["theta.vel"]) * _WHEEL_SCALE
        except ConnectionError:
            return None

    def drive(self, vx, vy, wz):
        """vx forward m/s, vy left m/s, wz counter-clockwise deg/s. Also re-sends the arm target."""
        action = {f"arm_{j}.pos": v for j, v in zip(JOINTS, self.arm_target)}
        action["x.vel"], action["y.vel"], action["theta.vel"] = vx / _WHEEL_SCALE, vy / _WHEEL_SCALE, wz / _WHEEL_SCALE
        try:
            self.r.send_action(action)
        except ConnectionError as e:             # the servo bus sometimes drops one reply: skip this step
            print("servo bus error, step skipped:", e)

    def stop(self):
        for _ in range(3):
            try:
                self.r.stop_base()
                return
            except ConnectionError:
                time.sleep(0.02)

    def close(self, relax=False):
        """Stop the wheels and free the port. relax=False: the arm keeps holding its pose."""
        try:
            self.stop()
            self._retry(lambda: self.r.bus.disable_torque(None if relax else self.r.base_motors, num_retry=5))
        finally:
            self.r.bus.disconnect(False)
