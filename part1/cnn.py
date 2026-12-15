import json
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from consts import *
from dataset import *

DEVICE = "cuda"

TILE_LEFTS = [0, 117, 235, 352]
TILE_TOPS = [0, 71, 142]
TILES_PER_FRAME = 12
EVAL_BATCH_SIZE = 16


class MeanMaxPool(nn.Module):
    def forward(self, maps):
        return torch.cat([maps.mean(dim=(2, 3)), maps.amax(dim=(2, 3))], dim=1)


def new_model():
    return nn.Sequential(OrderedDict(
        features=nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 32, kernel_size=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        ),
        pool=MeanMaxPool(),
        head=nn.Linear(2 * 64, 1),
    ))


loss_function = nn.BCEWithLogitsLoss()


def eval_loader(scenes):
    return DataLoader(FrameDataset(scenes, training=False), batch_size=EVAL_BATCH_SIZE)


def train_one_epoch(model, loader, optimizer):
    model.train()
    for images, labels, _ in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        logits = model(images).squeeze(1)
        loss = loss_function(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def evaluate(model, loader):
    model.eval()
    all_logits, all_labels, all_scenes = [], [], []
    with torch.no_grad():
        for frames, labels, scenes in loader:
            frames = frames.to(DEVICE)
            # MF: [frames, 3, 270, 480] -> [frames * 12, 3, 128, 128]
            tiles = torch.stack([frames[:, :, top:top + CROP_SIZE, left:left + CROP_SIZE]
                                 for top in TILE_TOPS
                                 for left in TILE_LEFTS], dim=1).flatten(0, 1)

            tile_logits = model(tiles).squeeze(1)

            all_logits.append(
                tile_logits.view(-1, TILES_PER_FRAME).mean(dim=1).cpu())
            all_labels.append(labels)
            all_scenes.append(scenes)
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    scenes = torch.cat(all_scenes)

    predictions = (logits > 0).float()
    correct = predictions == labels
    return {
        "loss": loss_function(logits, labels).item(),
        "accuracy": correct.float().mean().item(),
        "per_scene": {SCENES[scene]: correct[scenes == scene].float().mean().item()
                      for scene in scenes.unique().tolist()},
        "confusion": [[int(((labels == true) & (predictions == predicted)).sum())
                       for predicted in (0, 1)]
                      for true in (0, 1)],
    }


def train(train_scenes, seed, epochs, val_scenes=None):
    torch.manual_seed(seed)
    model = new_model().to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS)

    train_loader = DataLoader(
        FrameDataset(train_scenes, training=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
    )
    if val_scenes:
        val_loader = eval_loader(val_scenes)

    history = []
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_one_epoch(model, train_loader, optimizer)
        scheduler.step()
        message = f"  seed {seed} epoch {epoch}/{epochs}"

        if val_scenes:
            val = evaluate(model, val_loader)
            history.append({
                "epoch": epoch,
                "val_loss": val["loss"],
                "val_accuracy": val["accuracy"],
                "val_per_scene": val["per_scene"],
            })
            message += f" val loss {val['loss']} acc {val['accuracy']}"

        print(message + f" | {time.time() - start}s")
    return model, history


def mean_and_std(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "n": int(len(values)),
    }


def cross_validate():
    runs = []
    for held_out, train_scenes, val_scenes in cv_folds():
        for seed in SEEDS:
            _, history = train(train_scenes, seed, EPOCHS, val_scenes)
            runs.append({"fold": held_out, "seed": seed,
                        "val_scenes": val_scenes, "history": history})

    accuracy = np.array([[record["val_accuracy"]
                        for record in run["history"]] for run in runs])
    chosen_epoch = int(accuracy.mean(axis=0).argmax()) + 1

    by_family = {}
    for run in runs:
        by_family.setdefault(run["fold"], []).append(
            run["history"][chosen_epoch - 1]["val_accuracy"])

    summary = {
        "chosen_epoch": chosen_epoch,

        "val_accuracy_across_folds": mean_and_std([np.mean(accuracies) for accuracies in by_family.values()]),

        "val_accuracy_seed_std_per_fold": {family: mean_and_std(accuracies)
                                           for family, accuracies in by_family.items()},
    }
    with open(RESULTS_DIR / "cv_results.json", "w") as file:
        json.dump({"summary": summary, "runs": runs}, file, indent=2)
    return chosen_epoch


def final_test(chosen_epoch):
    test_loader = eval_loader(TEST_SCENES)
    runs = []
    for seed in SEEDS:
        model, _ = train(TRAIN_SCENES, seed, chosen_epoch)
        torch.save(model.state_dict(), RESULTS_DIR / f"cnn_seed{seed}.pt")
        runs.append({"seed": seed, "test": evaluate(model, test_loader)})

    summary = {
        "epoch": chosen_epoch,
        "test_accuracy": mean_and_std([run["test"]["accuracy"] for run in runs]),
        "test_loss": mean_and_std([run["test"]["loss"] for run in runs]),
        "test_per_scene": {scene: mean_and_std([run["test"]["per_scene"][scene] for run in runs])
                           for scene in TEST_SCENES},
        "confusion_summed_over_seeds": np.sum([run["test"]["confusion"] for run in runs], axis=0).tolist(),
    }
    with open(RESULTS_DIR / "test_results.json", "w") as file:
        json.dump({"summary": summary, "runs": runs}, file, indent=2)


def main():
    chosen_epoch = cross_validate()
    final_test(chosen_epoch)


if __name__ == "__main__":
    main()
