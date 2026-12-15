
import json

import cv2
import numpy as np

from common import *

ALPHAS = [0.2, 0.3, 0.4, 0.5]
GAMMAS = [0.5, 0.75, 1.0]


def taa_psnrs(video, alpha, gamma):
    psnrs = []
    previous_output = None

    for frame in range(video.frame_count):

        current = video.current(frame)

        if previous_output is None:
            # MF: If there is no history, make the current frame the history
            output = current
        else:
            # MF: Reproject history
            previous_x, previous_y = video.previous_positions(frame)
            history = cv2.remap(previous_output, previous_x, previous_y,
                                cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

            # MF: If something came from off screen, then there is no valid history for it
            # make the current pixels its history
            off_screen = (previous_x < 0)
            off_screen |= (previous_x > WIDTH - 1)
            off_screen |= (previous_y < 0)
            off_screen |= (previous_y > HEIGHT - 1)
            history[off_screen] = current[off_screen]

            # MF: Clamp history
            mean = cv2.blur(current, (3, 3))
            std = np.sqrt(np.maximum(
                cv2.blur(current * current, (3, 3)) - mean * mean, 0))
            history = np.clip(history, mean - gamma * std, mean + gamma * std)

            # MF: Blend
            output = alpha * current + (1 - alpha) * history

        output = np.clip(output, 0, 1)

        previous_output = output

        target = video.ssaa(frame)
        psnrs.append(psnr_between(to_tensor(output), to_tensor(target)))
    return psnrs


def native_psnrs(video):
    psnrs = []
    for frame in range(video.frame_count):
        native = video.native(frame)
        target = video.ssaa(frame)
        psnrs.append(psnr_between(to_tensor(native), to_tensor(target)))
    return psnrs


def find_best_alpha_and_gamma():
    tuning_videos = get_all_videos(VAL_SCENES)[::3]
    grid = []
    for alpha in ALPHAS:
        for gamma in GAMMAS:
            psnrs = []
            for video in tuning_videos:
                psnrs += taa_psnrs(video, alpha, gamma)
            grid.append({"alpha": alpha, "gamma": gamma,
                        "val_psnr": average(psnrs)})

    best = grid[0]
    for result in grid:
        if result["val_psnr"] > best["val_psnr"]:
            best = result

    with open(RESULTS / "taa_tune.json", "w") as file:
        json.dump({"best": best, "grid": grid}, file, indent=2)
    return best["alpha"], best["gamma"]


def test(alpha, gamma):
    taa_by_scene = {scene: [] for scene in TEST_SCENES}
    native_by_scene = {scene: [] for scene in TEST_SCENES}
    for video in get_all_videos(TEST_SCENES):
        taa_by_scene[video.scene] += taa_psnrs(video, alpha, gamma)
        native_by_scene[video.scene] += native_psnrs(video)

    result = {"settings": {"alpha": alpha, "gamma": gamma},
              "test": summarise(taa_by_scene),
              "no_anti_aliasing_test": summarise(native_by_scene)}
    with open(RESULTS / "taa.json", "w") as file:
        json.dump(result, file, indent=2)


def main():
    alpha, gamma = find_best_alpha_and_gamma()
    test(alpha, gamma)


if __name__ == "__main__":
    main()
