"""Runs a trained pick policy (Wren or ACT) on the real arm, and decides when the pick is done."""
import json
import logging
import os
import sys
import time

import cv2
import numpy as np

import config as C


def load_all_weights(policy, checkpoint):
    """Loads every weight, or fails. LeRobot's own loader only warns when names do not match, and the model then
    runs with missing weights. Wren checkpoints are written with transformers 4, whose DINOv2 attention layers
    have other names than in transformers 5."""
    from safetensors.torch import load_file
    weights = load_file(os.path.join(checkpoint, "model.safetensors"))
    wanted = set(policy.state_dict())
    if set(weights) != wanted:
        for old, new in ((".attention.attention.query.", ".attention.q_proj."),
                         (".attention.attention.key.", ".attention.k_proj."),
                         (".attention.attention.value.", ".attention.v_proj."),
                         (".attention.output.dense.", ".attention.o_proj.")):
            weights = {k.replace(old, new): v for k, v in weights.items()}
    policy.load_state_dict(weights, strict=True)


class PickPolicy:
    def __init__(self, checkpoint):
        import torch
        sys.path.insert(0, C.WREN_REPO)
        try:
            import so101_policy  # noqa: F401  registers the Wren policy type
        except ImportError:
            pass
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = PreTrainedConfig.from_pretrained(checkpoint)
        cfg.device = self.device
        self.type = cfg.type
        # LeRobot warns about "missing / unexpected keys" here (renamed layers); load_all_weights then loads every one.
        logging.disable(logging.WARNING)
        self.policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg).to(self.device).eval()
        logging.disable(logging.NOTSET)
        load_all_weights(self.policy, checkpoint)
        override = {"device_processor": {"device": self.device}}
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=checkpoint,
                                                       preprocessor_overrides=override)
        # policy camera key -> "top" or "wrist"
        self.cameras = {}
        for key in self.policy.config.input_features:
            if key.startswith("observation.images."):
                name = key.rsplit(".", 1)[-1]
                self.cameras[key] = {"camera1": "top", "camera2": "wrist"}.get(name, name)
        # Wren predicts 10 steps per second, ACT (trained on the 30 fps data) 30.
        self.hz = 10 if cfg.type == "so101flow" else 30
        self.steps = C.POLICY_EXEC_STEPS[cfg.type == "so101flow"]
        if self.device == "cuda" and hasattr(self.policy, "enable_cuda_graph"):
            self.policy.enable_cuda_graph()          # Wren: replay the whole prediction as one CUDA graph
        black = np.zeros((480, 640, 3), np.uint8)    # warm up now (graph capture), not when the arm starts moving
        for _ in range(2):
            self.chunk([0.0] * 6, {"top": black, "wrist": black})

    def chunk(self, state, frames, previous=None, delay=0):
        """state: 6 joints; frames: {"top"/"wrist": BGR image}. Returns (T, 6) joint targets.
        Wren: `previous` is the not yet executed rest of the last chunk (self.raw[k:]); its first `delay` steps are
        pinned, so the new chunk continues that plan instead of starting a different one."""
        torch = self.torch
        batch = {"observation.state": torch.tensor(state, dtype=torch.float32)[None], "task": [C.POLICY_TASK]}
        for key, cam in self.cameras.items():
            rgb = cv2.cvtColor(frames[cam], cv2.COLOR_BGR2RGB)
            batch[key] = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
        extra = {} if previous is None or self.type != "so101flow" else {"prev_chunk_left_over": previous,
                                                                          "inference_delay": delay}
        with torch.no_grad():
            raw = self.policy.predict_action_chunk(self.pre(batch), **extra).float()
            self.raw = raw[0].clone()
            out = self.post(raw)
        return out[0].cpu().numpy()


def open_policy_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError(f"camera {index} gives no picture")
    return cap


def holding(state, command):
    """The fingers were told to close but are stopped by something: the cube is in the gripper."""
    return command[5] < C.GRIP_CLOSED_CMD and state[5] - command[5] > C.GRIP_GAP and state[5] > C.GRIP_HOLD_MIN


def kickstart(robot, gui):
    """The demos begin with ~2 s of the arm standing still, so Wren learned to keep standing still at the start pose.
    This plays the first 1.5 s of motion of a typical demo (median over all of them) and then hands over."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kickstart.json")
    if not os.path.exists(path):
        return True
    data = json.load(open(path))
    print("kickstart: first 1.5 s of a typical demo")
    for action in data["actions"]:
        step_start = robot.now()
        robot.set_arm(action)
        robot.drive(0.0, 0.0, 0.0)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord(" ")):
            return False
        while robot.now() - step_start < 1.0 / data["hz"]:
            cv2.waitKey(1)
    return True


def run_pick(robot, policy, caps, gui, timeout=C.PICK_TIMEOUT_S):
    """Runs the policy until the cube is held and the arm is back in the carry pose. Returns True when done."""
    t0 = robot.now()
    good_since = None
    command = robot.read_arm()
    previous = None
    # record every run: joints, commands and one picture per second, to see afterwards what it did
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", time.strftime("pick_%H%M%S"))
    os.makedirs(log_dir, exist_ok=True)
    log = open(os.path.join(log_dir, "joints.csv"), "w", buffering=1)
    log.write("t," + ",".join(f"state{i}" for i in range(6)) + "," + ",".join(f"cmd{i}" for i in range(6)) + "\n")
    shot = -1
    print("recording to", log_dir)
    if policy.type == "so101flow":
        if not kickstart(robot, gui):
            return False
        command = list(robot.arm_target)
    while robot.now() - t0 < timeout:
        frames = {}
        for name, cap in caps.items():
            cap.grab()                                  # drop the buffered frame
            ok, frames[name] = cap.read()
            if not ok:
                print(f"{name} camera stopped giving pictures")
                return False
        actions = policy.chunk(robot.read_arm(), frames, previous, C.RTC_PINNED_STEPS)
        previous = policy.raw[policy.steps:]
        for action in actions[:policy.steps]:
            step_start = robot.now()
            last, command = command, [float(v) for v in action]
            for part in range(1, C.SUBSTEPS + 1):          # glide to the target instead of jumping to it
                robot.set_arm([a + (b - a) * part / C.SUBSTEPS for a, b in zip(last, command)])
                robot.drive(0.0, 0.0, 0.0)                  # wheels still, arm target sent
                while robot.now() - step_start < part / (policy.hz * C.SUBSTEPS):
                    cv2.waitKey(1)
            state = robot.read_arm()
            log.write(",".join(f"{v:.2f}" for v in (robot.now() - t0, *state, *command)) + "\n")
            if int(robot.now() - t0) > shot:
                shot = int(robot.now() - t0)
                for name, picture in frames.items():
                    cv2.imwrite(os.path.join(log_dir, f"{name}_{shot:03d}.jpg"), picture)
            at_carry = max(abs(a - b) for a, b in zip(state[:5], C.ARM_CARRY[:5])) < C.CARRY_TOL_DEG
            if robot.now() - t0 > C.PICK_MIN_S and at_carry and holding(state, command):
                good_since = good_since or robot.now()
                if robot.now() - good_since > 1.0:
                    return True
            else:
                good_since = None
            view = np.hstack([cv2.resize(f, (480, 360)) for f in frames.values()])
            cv2.putText(view, f"PICK {robot.now() - t0:.0f}s grip {state[5]:.0f}/{command[5]:.0f}"
                        f"{'  holding' if holding(state, command) else ''}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 2)
            if gui.show(view) in (ord("q"), ord(" ")):
                return False
    print("pick timed out")
    return False
