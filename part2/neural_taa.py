
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import *


DEVICE = "cuda"
SEEDS = [0, 1, 2]
CROP_SIZE = 128
CLIP_LENGTH = 8
CLIP_STRIDE = 2
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 12
HIDDEN_CHANNELS = 48
MEMORY_CHANNELS = 4
INPUT_CHANNELS = 3 + 3 + 3 + 1 + 2 + MEMORY_CHANNELS


def frame_inputs(video, frame, top=0, left=0, height=HEIGHT, width=WIDTH):
    jitter_x, jitter_y = video.jitter(frame)
    current = video.current(frame)[top:top + height, left:left + width]
    if frame == 0:
        from_x, from_y = PIXEL_X[:height, :width].copy(
        ), PIXEL_Y[:height, :width].copy()
        valid = np.zeros((height, width), np.float32)
    else:
        from_x, from_y = video.previous_positions(frame)
        from_x = from_x[top:top + height, left:left + width] - left
        from_y = from_y[top:top + height, left:left + width] - top
        valid = ((from_x >= 0) & (from_x <= width - 1) &
                 (from_y >= 0) & (from_y <= height - 1)).astype(np.float32)
    grid = np.stack([2 * from_x / (width - 1) - 1, 2 * from_y /
                    (height - 1) - 1], axis=-1).astype(np.float32)
    return current, grid, valid, np.array([jitter_x, jitter_y], np.float32)


class TrainingClips(Dataset):
    def __init__(self, scenes):
        self.clips = []
        for video in get_all_videos(scenes):
            for first in range(0, video.frame_count - CLIP_LENGTH + 1, CLIP_STRIDE):
                self.clips.append((video, first))

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        video, first = self.clips[index]
        top = int(torch.randint(0, HEIGHT - CROP_SIZE + 1, ()))
        left = int(torch.randint(0, WIDTH - CROP_SIZE + 1, ()))

        current_frames, grids, valid_masks, jitters, targets = [], [], [], [], []
        for frame in range(first, first + CLIP_LENGTH):
            current, grid, valid, jitter = frame_inputs(
                video, frame, top, left, CROP_SIZE, CROP_SIZE)
            target = video.ssaa(
                frame)[top:top + CROP_SIZE, left:left + CROP_SIZE]
            current_frames.append(current.transpose(2, 0, 1))
            grids.append(grid)
            valid_masks.append(valid[None])
            jitters.append(jitter)
            targets.append(target.transpose(2, 0, 1))

        return (torch.from_numpy(np.stack(current_frames)),
                torch.from_numpy(np.stack(grids)),
                torch.from_numpy(np.stack(valid_masks)),
                torch.from_numpy(np.stack(jitters)),
                torch.from_numpy(np.stack(targets)))


def dilated_conv(in_channels, dilation):
    conv = nn.Conv2d(in_channels, HIDDEN_CHANNELS, kernel_size=3, padding=dilation, dilation=dilation,
                     padding_mode="replicate")
    nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")
    nn.init.zeros_(conv.bias)
    return conv


class NeuralTAA(nn.Module):
    def __init__(self):
        super().__init__()

        self.body = nn.Sequential(
            dilated_conv(INPUT_CHANNELS, dilation=1), nn.ReLU(),
            dilated_conv(HIDDEN_CHANNELS, dilation=2), nn.ReLU(),
            dilated_conv(HIDDEN_CHANNELS, dilation=4), nn.ReLU(),
            dilated_conv(HIDDEN_CHANNELS, dilation=8), nn.ReLU(),
            dilated_conv(HIDDEN_CHANNELS, dilation=4), nn.ReLU(),
            dilated_conv(HIDDEN_CHANNELS, dilation=2), nn.ReLU(),
            dilated_conv(HIDDEN_CHANNELS, dilation=1), nn.ReLU(),
        )

        self.head = nn.Conv2d(HIDDEN_CHANNELS, 2 + MEMORY_CHANNELS, kernel_size=3, padding=1,
                              padding_mode="replicate")

    def process_frame(self, current, previous_output, previous_memory, grid, valid, jitter):

        if previous_output is None:
            history = current
            memory = current.new_zeros(
                current.shape[0], MEMORY_CHANNELS, *current.shape[2:])
            valid = torch.zeros_like(valid)
        else:
            history = F.grid_sample(previous_output, grid, mode="bicubic", padding_mode="border",
                                    align_corners=True)
            memory = F.grid_sample(previous_memory, grid, mode="bilinear", padding_mode="border",
                                   align_corners=True)
            history = valid * history + (1 - valid) * current
            memory = valid * memory

        jitter_image = jitter[:, :, None,
                              None].expand(-1, -1, *current.shape[2:])
        network_input = torch.cat(
            [current, history, history - current, valid, jitter_image, memory], dim=1)

        network_output = self.head(self.body(network_input))
        alpha = torch.sigmoid(network_output[:, 0:1])
        gamma = F.softplus(network_output[:, 1:2])
        next_memory = torch.tanh(network_output[:, 2:])

        padded = F.pad(current, (1, 1, 1, 1), mode="replicate")
        mean = F.avg_pool2d(padded, kernel_size=3, stride=1)
        variance = F.avg_pool2d(
            padded * padded, kernel_size=3, stride=1) - mean * mean
        std = (variance.clamp_min(0) + 1e-8).sqrt()
        clamped = torch.maximum(torch.minimum(
            history, mean + gamma * std), mean - gamma * std)

        output = alpha * current + (1 - alpha) * clamped
        return output.clamp(0, 1), next_memory


def to_gpu(array):
    return torch.from_numpy(array).to(DEVICE)[None]


def neural_taa_psnrs(model, video):
    psnrs = []
    previous_output = None
    previous_memory = None
    with torch.no_grad():
        for frame in range(video.frame_count):
            current, grid, valid, jitter = frame_inputs(video, frame)
            output, memory = model.process_frame(to_gpu(current.transpose(2, 0, 1)), previous_output,
                                                 previous_memory, to_gpu(
                                                     grid), to_gpu(valid[None]),
                                                 to_gpu(jitter))
            previous_output = output
            previous_memory = memory

            target = to_tensor(video.ssaa(frame)).to(DEVICE)
            psnrs.append(psnr_between(output, target))
    return psnrs


def validation_psnr(model):
    psnrs = []
    for video in get_all_videos(VAL_SCENES)[::2]:
        psnrs += neural_taa_psnrs(model, video)
    return average(psnrs)


def test(model):
    psnrs_by_scene = {scene: [] for scene in TEST_SCENES}
    for video in get_all_videos(TEST_SCENES):
        psnrs_by_scene[video.scene] += neural_taa_psnrs(model, video)
    return psnrs_by_scene


def train_one_epoch(model, loader, optimizer, scheduler):
    total_loss = 0.0
    for current_frames, grids, valid_masks, jitters, targets in loader:
        current_frames = current_frames.to(DEVICE)
        grids = grids.to(DEVICE)
        valid_masks = valid_masks.to(DEVICE)
        jitters = jitters.to(DEVICE)
        targets = targets.to(DEVICE)

        previous_output = None
        previous_memory = None
        loss = 0.0
        for index in range(CLIP_LENGTH):
            output, memory = model.process_frame(current_frames[:, index], previous_output, previous_memory,
                                                 grids[:, index], valid_masks[:, index], jitters[:, index])
            loss = loss + F.mse_loss(output, targets[:, index])
            previous_output = output
            previous_memory = memory
        loss = loss / CLIP_LENGTH

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def train_and_test(seed):
    output_dir = RESULTS / f"ntaa_seed{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)

    clips = TrainingClips(TRAIN_SCENES)
    loader = DataLoader(clips, batch_size=BATCH_SIZE,
                        shuffle=True, drop_last=True)

    model = NeuralTAA().to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS * len(loader))

    start_psnr = validation_psnr(model)

    epoch_log = []
    best_epoch = 0
    best_psnr = -1.0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        train_mse = train_one_epoch(model, loader, optimizer, scheduler)
        val_psnr = validation_psnr(model)
        epoch_log.append(
            {"epoch": epoch, "train_mse": train_mse, "val_psnr": val_psnr})
        if val_psnr > best_psnr:
            best_epoch = epoch
            best_psnr = val_psnr
            torch.save(model.state_dict(), output_dir / "model.pt")
        print(f"seed {seed} epoch {epoch:2d}/{EPOCHS}  train MSE {train_mse:.6f}  val PSNR {val_psnr:.2f} dB  "
              f"{time.time() - start:.0f}s")

    model.load_state_dict(torch.load(output_dir / "model.pt"))
    psnrs_by_scene = test(model)
    test_frames = 0
    for scene in TEST_SCENES:
        test_frames += len(psnrs_by_scene[scene])

    result = {"run": f"ntaa_seed{seed}", "seed": seed, "val_psnr_at_init": start_psnr,
              "best_epoch": best_epoch, "best_val_psnr": best_psnr,
              "test_frames": test_frames, "test": summarise(psnrs_by_scene),
              "history": epoch_log}
    with open(output_dir / "results.json", "w") as file:
        json.dump(result, file, indent=2)


def main():
    for seed in SEEDS:
        train_and_test(seed)


if __name__ == "__main__":
    main()
