"""Train the compact Retinex/U-Net adaptation on the paired LOL-v1 split."""

import argparse
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qr_retinex_unet import RetinexUNet


SEED = 2025
PATCH_SIZE = 64
BATCH_SIZE = 8


def paired_images(split, expected_count):
    pairs = []
    for path in sorted((split / "low").glob("*.png")):
        low = cv.imread(str(path), cv.IMREAD_COLOR)
        target = cv.imread(str(split / "high" / path.name), cv.IMREAD_COLOR)
        if low is None or target is None or low.shape != target.shape:
            raise ValueError(f"Missing or unpaired LOL images for {path.name}")
        pairs.append((low, target))
    if len(pairs) != expected_count:
        raise ValueError(f"Expected {expected_count} image pairs under {split}, found {len(pairs)}")
    return pairs


def tensor_batch(images):
    batch = np.stack(images)[..., ::-1].copy()  # OpenCV BGR to model RGB.
    return torch.from_numpy(batch).float().permute(0, 3, 1, 2).div_(255)


def sample_batch(pairs, rng):
    inputs, targets = [], []
    for index in rng.integers(len(pairs), size=BATCH_SIZE):
        low, high = pairs[index]
        height, width = low.shape[:2]
        top = rng.integers(height - PATCH_SIZE + 1)
        left = rng.integers(width - PATCH_SIZE + 1)
        region = np.s_[top:top + PATCH_SIZE, left:left + PATCH_SIZE]
        rotation = rng.integers(4)
        direction = rng.choice([-1, 1])
        inputs.append(np.rot90(low[region], rotation)[::direction])
        targets.append(np.rot90(high[region], rotation)[::direction])
    return tensor_batch(inputs), tensor_batch(targets)


def evaluate(model, pairs):
    scores = []
    model.eval()
    with torch.inference_mode():
        for low, target in pairs:
            inputs, target = tensor_batch([low]), tensor_batch([target])
            enhanced, denoised = model(inputs)
            scores.append([
                float(-10 * (output.clamp(0, 1) - target).square().mean().log10())
                for output in (inputs, enhanced, denoised)
            ])
    return np.mean(scores, axis=0).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Directory with our485 and eval15")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", default=1000, type=int)
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    if args.steps < 1 or args.threads < 1 or args.output.exists():
        parser.error("Use a new output path and positive --steps and --threads")

    cv.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    training = paired_images(args.dataset / "our485", 485)
    test = paired_images(args.dataset / "eval15", 15)
    model = RetinexUNet().to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=1e-6)
    for step in range(1, args.steps + 1):
        inputs, target = sample_batch(training, rng)
        optimizer.zero_grad(set_to_none=True)
        bright, denoised = model(inputs)
        # Keep the bright-only output meaningful for the QR stage comparison as well.
        loss = F.l1_loss(denoised, target) + .25 * F.l1_loss(bright, target)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"{step}/{args.steps} loss {loss.item():.5f}", flush=True)

    psnr = evaluate(model, test)
    print(f"LOL-v1 eval15 mean PSNR (original, Retinex, Retinex + U-Net): {psnr}", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    temporary = args.output.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "dataset": "LOL-v1", "steps": args.steps,
                "seed": SEED, "eval_psnr": psnr, "patch_size": PATCH_SIZE,
                "batch_size": BATCH_SIZE}, temporary)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
