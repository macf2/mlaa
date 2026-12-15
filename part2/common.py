
import json
from pathlib import Path

import cv2
import numpy as np
import torch

PART2_DIR = Path(__file__).resolve().parent
DATA = PART2_DIR.parent / "data"
RESULTS = PART2_DIR / "results"

SCENES = sorted(folder.name for folder in DATA.iterdir() if folder.is_dir())
TEST_SCENES = ["abandonedschool", "seaport", "spaceshipdemo"]
VAL_SCENES = ["suntemple", "suntemplebush", "suntemplelamps"]
TRAIN_SCENES = [
    scene for scene in SCENES if scene not in TEST_SCENES + VAL_SCENES]

HEIGHT, WIDTH = 270, 480
PIXEL_Y, PIXEL_X = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255


class Video:
    def __init__(self, scene, name):
        self.scene = scene
        self.name = name
        self.folder = DATA / scene / name
        with open(self.folder / "jitter.json") as file:
            self.jitters = json.load(file)
        self.frame_count = len(self.jitters)

    def ssaa(self, frame):
        return read_image(self.folder / "ssaa" / f"{frame:04d}.png")

    def native(self, frame):
        return read_image(self.folder / "native" / f"{frame:04d}.png")

    def jitter(self, frame):
        jitter_x, jitter_y = self.jitters[frame]
        return jitter_x, jitter_y

    def current(self, frame):
        jitter_x, jitter_y = self.jitter(frame)
        image = read_image(self.folder / "jittered" / f"{frame:04d}.png")
        return cv2.remap(image, PIXEL_X - jitter_x, PIXEL_Y + jitter_y, cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)

    def previous_positions(self, frame):
        jitter_x, jitter_y = self.jitter(frame)
        old_jitter_x, old_jitter_y = self.jitter(frame - 1)
        motion = np.load(self.folder / "motion" /
                         f"{frame:04d}.npy").astype(np.float32)
        motion_x, motion_y = motion[..., 0], motion[..., 1]
        previous_x = PIXEL_X - motion_x * WIDTH - (jitter_x - old_jitter_x)
        previous_y = PIXEL_Y + motion_y * HEIGHT + (jitter_y - old_jitter_y)
        return previous_x, previous_y


def get_all_videos(scenes):
    videos = []
    for scene in sorted(scenes):
        for video_folder in sorted((DATA / scene).iterdir()):
            videos.append(Video(scene, video_folder.name))
    return videos


def to_tensor(image):
    return torch.from_numpy(image).permute(2, 0, 1)[None]


def psnr_between(output, target):
    mse = ((output.clamp(0, 1) - target) ** 2).mean(dim=(1, 2, 3))
    return (10 * torch.log10(1 / mse.clamp(min=1e-10))).item()


def average(numbers):
    return torch.tensor(numbers).mean().item()


def summarise(psnrs_by_scene):
    all_psnrs = []
    for scene in TEST_SCENES:
        all_psnrs += psnrs_by_scene[scene]
    per_scene = {}
    for scene in TEST_SCENES:
        per_scene[scene] = average(psnrs_by_scene[scene])
    return {"psnr": {"mean": average(all_psnrs), "per_scene": per_scene}}
