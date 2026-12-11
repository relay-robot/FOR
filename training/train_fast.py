"""
Fast trainer for Wren (so101flow). Same model, loss, optimiser, schedule and EMA as lerobot-train, but:
  * every video frame is decoded ONCE, resized to the model's pre-crop size and kept in GPU memory
    (lerobot-train decodes video on the CPU for every sample, which leaves a fast GPU idle);
  * 30 fps data is used with 10 fps action spacing (every 3rd frame), as Wren was designed;
  * camera names are mapped here, the dataset is not modified;
  * colour augmentation runs on the GPU.

The result is a normal LeRobot 0.4.4 checkpoint (<out>/checkpoints/last/pretrained_model) for eval_real.py.

  python train_fast.py --data DATASET_DIR --out OUT --wrist observation.images.wrist [--scene observation.images.X]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("WREN_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "wren")))
from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from so101_policy.configuration_so101flow import So101FlowConfig  # noqa: E402
from so101_policy.modeling_so101flow import So101FlowPolicy  # noqa: E402
from so101_policy.processor_so101flow import make_so101flow_pre_post_processors  # noqa: E402

SCENE_KEY, WRIST_KEY = "observation.images.camera1", "observation.images.camera2"   # names Wren expects


def read_parquet(root, sub, columns=None):
    files = sorted(glob.glob(os.path.join(root, sub, "**", "*.parquet"), recursive=True))
    if not files:
        sys.exit(f"no parquet files under {os.path.join(root, sub)}")
    return [row for f in files for row in pq.read_table(f, columns=columns).to_pylist()]


def load_table(root):
    info = json.load(open(os.path.join(root, "meta", "info.json")))
    rows = read_parquet(root, "data", ["observation.state", "action", "episode_index", "index"])
    rows.sort(key=lambda r: r["index"])
    assert [r["index"] for r in rows] == list(range(len(rows))), "dataset index is not 0..N-1"
    state = torch.tensor([r["observation.state"] for r in rows], dtype=torch.float32)
    action = torch.tensor([r["action"] for r in rows], dtype=torch.float32)
    episode = torch.tensor([r["episode_index"] for r in rows])
    episodes = sorted(read_parquet(root, "meta/episodes"), key=lambda r: r["dataset_from_index"])
    return info, state, action, episode, episodes


def decode_camera(root, info, episodes, key, n, size, device, store, limit):
    """All frames of one camera as uint8 (n, 3, h, w), resized like Wren's own antialiased pre-crop resize."""
    import av

    out = torch.zeros((n, 3, *size), dtype=torch.uint8, device=store)
    wanted = {}                                              # video file -> {frame number in file: dataset index}
    for e in episodes:
        path = os.path.join(root, info["video_path"].format(
            video_key=key, chunk_index=e[f"videos/{key}/chunk_index"], file_index=e[f"videos/{key}/file_index"]))
        start = round(e[f"videos/{key}/from_timestamp"] * info["fps"])
        for k in range(e["length"]):
            idx = e["dataset_from_index"] + k
            if idx < n:
                wanted.setdefault(path, {})[start + k] = idx
    done, t0 = 0, time.time()
    for path, frames in wanted.items():
        buf, ids = [], []

        def flush():
            x = torch.from_numpy(np.stack(buf)).to(device).permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
            out[torch.tensor(ids, device=store)] = (x * 255).round().clamp(0, 255).to(torch.uint8).to(store)

        last = max(frames)
        with av.open(path) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for i, frame in enumerate(container.decode(stream)):
                if i in frames:
                    buf.append(frame.to_ndarray(format="rgb24"))
                    ids.append(frames[i])
                    if len(buf) == 256:
                        flush()
                        done += len(buf)
                        buf, ids = [], []
                if i >= last:
                    break
        if buf:
            flush()
            done += len(buf)
        print(f"  {key}: {done}/{n} frames, {time.time() - t0:.0f}s", flush=True)
    if done != n and not limit:
        sys.exit(f"{key}: decoded {done} frames but the table has {n}")
    return out


def augment(x):
    """x (B, 3, H, W) in [0, 1]. Three of brightness, contrast, saturation, sharpness per image (no hue change),
    same ranges as training/train_wren.sh."""
    b, dev = x.shape[0], x.device
    use = torch.rand(b, 4, device=dev).argsort(1) < 3
    low = torch.tensor([0.6, 0.6, 0.5, 0.5], device=dev)
    high = torch.tensor([1.4, 1.4, 1.5, 1.5], device=dev)
    f = low + torch.rand(b, 4, device=dev) * (high - low)
    f = torch.where(use, f, torch.ones_like(f))[:, :, None, None, None]
    weights = torch.tensor([0.2989, 0.587, 0.114], device=dev).view(1, 3, 1, 1)
    x = (x * f[:, 0]).clamp(0, 1)
    mean = (x * weights).sum(1, keepdim=True).mean((2, 3), keepdim=True)
    x = (mean + (x - mean) * f[:, 1]).clamp(0, 1)
    grey = (x * weights).sum(1, keepdim=True)
    x = (grey + (x - grey) * f[:, 2]).clamp(0, 1)
    blur = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    return (blur + (x - blur) * f[:, 3]).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="LeRobot v3.0 dataset folder (has meta/, data/, videos/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wrist", required=True, help="dataset key of the wrist camera")
    ap.add_argument("--scene", help="dataset key of the still camera (leave out for wrist only)")
    ap.add_argument("--batch", type=int, default=128, help="16 = the original recipe; larger uses a big GPU better")
    ap.add_argument("--steps", type=int, help="default: 960,000 samples / batch (= 60k steps at batch 16)")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--trim-idle", action="store_true",
                    help="remove all pauses from the demos (the policy would learn to stay there)")
    ap.add_argument("--init", help="pretrained_model folder to continue from")
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--max-minutes", type=float, help="stop and save after this long")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit-frames", type=int, help="testing only: use the first N frames")
    args = ap.parse_args()
    # Same number of training samples as the original 60k x 16. With a larger batch there are fewer updates, so the
    # learning rate goes up with the square root of the batch ratio and warm-up / freeze / EMA shrink with the steps.
    ratio = args.batch / 16
    args.steps = args.steps or max(1, round(960_000 / args.batch))
    torch.manual_seed(1000)
    torch.set_float32_matmul_precision("high")
    dev = args.device

    info, state, action, episode, episodes = load_table(args.data)
    n = len(state) if not args.limit_frames else min(args.limit_frames, len(state))
    stride = max(1, round(info["fps"] / 10))
    print(f"{len(episodes)} episodes, {len(state)} frames at {info['fps']} fps -> action spacing {stride} frames")

    cameras = {WRIST_KEY: args.wrist}
    if args.scene:
        cameras = {SCENE_KEY: args.scene, WRIST_KEY: args.wrist}
    for key in cameras.values():
        if key not in info["features"]:
            sys.exit(f"'{key}' is not in the dataset. It has: "
                     f"{[k for k in info['features'] if k.startswith('observation.images.')]}")

    # Frame size that Wren's view() resizes to before cropping.
    cfg_default = So101FlowConfig()
    oh, ow = cfg_default.image_size
    size = (round(oh / cfg_default.scene_crop[0]), round(ow / cfg_default.scene_crop[0]))
    gb = len(cameras) * n * 3 * size[0] * size[1] / 1e9
    free = torch.cuda.mem_get_info()[0] / 1e9 if dev.startswith("cuda") else 0
    store = dev if dev.startswith("cuda") and gb < free - 12 else "cpu"
    print(f"decoding {len(cameras)} camera(s): {gb:.1f} GB of frames kept in {'GPU' if store != 'cpu' else 'CPU'} memory")
    images = {new: decode_camera(args.data, info, episodes, old, n, size, dev, store, args.limit_frames)
              for new, old in cameras.items()}
    shapes = {new: info["features"][old]["shape"] for new, old in cameras.items()}          # (H, W, C)

    inputs = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state.shape[1],))}
    for key, (h, w, c) in shapes.items():
        inputs[key] = PolicyFeature(type=FeatureType.VISUAL, shape=(c, h, w))
    config = So101FlowConfig(input_features=inputs,
                             output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(action.shape[1],))},
                             device=dev, scheduler_decay_steps=args.steps)
    config.scheduler_warmup_steps = min(config.scheduler_warmup_steps, max(1, args.steps // 15))
    config.freeze_vision_steps = min(config.freeze_vision_steps, max(1, args.steps // 30))
    config.optimizer_lr *= ratio ** 0.5
    config.optimizer_lr_vision *= ratio ** 0.5
    config.ema_decay = min(config.ema_decay, 1 - 1 / max(10, args.steps / 40))
    print(f"batch {args.batch}, {args.steps} steps, lr {config.optimizer_lr:.1e} (vision {config.optimizer_lr_vision:.1e}), "
          f"warm-up {config.scheduler_warmup_steps}, vision frozen {config.freeze_vision_steps}, EMA {config.ema_decay:.4f}")

    stats = {}
    for key, values in (("observation.state", state[:n]), ("action", action[:n])):
        q = torch.quantile(values.double(), torch.tensor([0.01, 0.99], dtype=torch.float64), dim=0).float()
        stats[key] = {"q01": q[0], "q99": q[1], "min": values.min(0).values, "max": values.max(0).values,
                      "mean": values.mean(0), "std": values.std(0)}

    def scale(x, s):                                          # same formula as LeRobot's QUANTILES normaliser
        span = s["q99"] - s["q01"]
        span = torch.where(span == 0, torch.full_like(span, 1e-8), span)
        return 2 * (x - s["q01"]) / span - 1

    state_n = scale(state[:n], stats["observation.state"]).to(dev)
    action_n = scale(action[:n], stats["action"]).to(dev)
    episode = episode[:n].to(dev)

    policy = So101FlowPolicy(config).to(dev)
    # Training-only changes (restored before saving): no gradient checkpointing, and the augmentation shift is
    # given in the pixels of the pre-resized frames instead of the 640 px camera frames.
    policy.model.vision.gradient_checkpointing_disable()
    full_w = shapes[WRIST_KEY][1]
    saved_shift = config.max_shift_px
    config.max_shift_px = saved_shift * size[1] / full_w

    if dev.startswith("cuda") and not args.no_compile:
        policy.model.vision.compile()                          # in place: parameter names stay the same
        policy.model.trunk.compile()
        policy.model.expert.compile()
    if args.init:
        from safetensors.torch import load_file
        policy.load_state_dict(load_file(os.path.join(args.init, "model.safetensors")), strict=True)
        config.freeze_vision_steps = 0
        print(f"continuing from {args.init}")
    pre, post = make_so101flow_pre_post_processors(config, stats)
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=config.optimizer_lr, betas=config.optimizer_betas,
                                  weight_decay=config.optimizer_weight_decay, fused=dev.startswith("cuda"))
    scheduler = config.get_scheduler_preset().build(optimizer, args.steps)

    def save(step):
        folder = os.path.join(args.out, "checkpoints", "last", "pretrained_model")
        shift, config.max_shift_px = config.max_shift_px, saved_shift
        policy.save_pretrained(folder)
        pre.save_pretrained(folder)
        post.save_pretrained(folder)
        config.max_shift_px = shift
        json.dump({"step": step, "dataset": os.path.basename(os.path.normpath(args.data)), "cameras": cameras,
                   "batch": args.batch, "frames": n}, open(os.path.join(folder, "train_info.json"), "w"), indent=2)
        print(f"saved step {step} to {folder}", flush=True)

    offsets = torch.arange(config.chunk_size, device=dev) * stride
    last_of_episode = torch.zeros(int(episode.max()) + 1, dtype=torch.long, device=dev)
    last_of_episode.scatter_reduce_(0, episode, torch.arange(n, device=dev), "amax", include_self=False)
    # --trim-idle: remove every pause (start and mid-approach) from the time line. A still frame teaches "stay here",
    # and with one observation and no memory the policy then stays there for good.
    keep = torch.ones(n, dtype=torch.bool)
    if args.trim_idle:
        ahead = round(info["fps"] * 0.5)
        for e in episodes:
            a, b = e["dataset_from_index"], min(e["dataset_from_index"] + e["length"], n)
            if a >= n:
                continue
            joints, grip = state[a:b][:, [0, 1, 2, 4]], action[a:b, 5]
            later = torch.clamp(torch.arange(b - a) + ahead, max=b - a - 1)
            moving = ((joints[later] - joints).abs().amax(1) > 1.5) | ((grip[later] - grip).abs() > 3.0)
            moving[-ahead:] = True                           # keep the final hold in the carry pose
            keep[a:b] = moving
        print(f"pauses removed: {int((~keep).sum())} of {n} frames")
    kept = keep.nonzero().flatten().to(dev)                  # the time line without pauses
    kept_episode = episode[kept]
    last_kept = torch.zeros(int(episode.max()) + 1, dtype=torch.long, device=dev)
    last_kept.scatter_reduce_(0, kept_episode, torch.arange(len(kept), device=dev), "amax", include_self=False)
    policy.train()
    t0 = t_log = time.time()
    step, running = 0, 0.0
    while step < args.steps:
        pos = torch.randint(len(kept), (args.batch,), device=dev)
        idx = kept[pos]
        future = pos[:, None] + offsets
        end = last_kept[kept_episode[pos]][:, None]
        batch = {"observation.state": state_n[idx], "action": action_n[kept[torch.minimum(future, end)]],
                 "action_is_pad": future > end}
        for key, frames in images.items():
            x = frames[idx.to(frames.device)].to(dev, non_blocking=True).float() / 255
            batch[key] = augment(x)
        loss, _ = policy.forward(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.model.parameters(), config.optimizer_grad_clip_norm)
        optimizer.step()
        scheduler.step()
        policy.update()                                       # EMA, as lerobot-train does
        step += 1
        running += loss.detach()
        if step % 100 == 0 or step == args.steps or step <= 3:
            now = time.time()
            rate = step / (now - t0)
            count = 100 if step % 100 == 0 else (step % 100 or 100)
            print(f"step {step}/{args.steps} loss {float(running) / count:.3f} lr {optimizer.param_groups[0]['lr']:.2e} "
                  f"{(100 if step >= 100 else step) / (now - t_log):.1f} step/s  eta {(args.steps - step) / rate / 60:.0f} min",
                  flush=True)
            running, t_log = 0.0, now
        if step % args.save_every == 0 and step < args.steps:
            save(step)
        if args.max_minutes and time.time() - t0 > args.max_minutes * 60:
            print(f"time limit reached at step {step}")
            break
    save(step)
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
