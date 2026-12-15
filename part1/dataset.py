import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from consts import CROP_SIZE, DATA_DIR, FAMILY_OF, SCENES, TRAIN_SCENES

NATIVE_LABEL = 0
SSAA_LABEL = 1


def list_frames(scenes):
    frames = []
    for scene in scenes:
        for video_folder in sorted((DATA_DIR / scene).iterdir()):
            for path in sorted((video_folder / "native").glob("*.png")):
                frames.append((scene, video_folder.name, path.name))
    return frames


def frame_path(scene, video, frame_file, label):
    folder = "native" if label == NATIVE_LABEL else "ssaa"
    return DATA_DIR / scene / video / folder / frame_file


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def cv_folds():
    folds = []
    for held_out in sorted({FAMILY_OF[scene] for scene in TRAIN_SCENES}):
        train_scenes = [
            scene for scene in TRAIN_SCENES if FAMILY_OF[scene] != held_out]
        val_scenes = [
            scene for scene in TRAIN_SCENES if FAMILY_OF[scene] == held_out]
        folds.append((held_out, train_scenes, val_scenes))
    return folds


def augment(image):
    height, width = image.shape[:2]
    top = int(torch.randint(0, height - CROP_SIZE + 1, ()))
    left = int(torch.randint(0, width - CROP_SIZE + 1, ()))
    crop = image[top:top + CROP_SIZE, left:left + CROP_SIZE]

    # MF: mirror left to right
    if torch.rand(()) < 0.5:
        crop = crop[:, ::-1]

    # MF: mirror top to bottom
    if torch.rand(()) < 0.5:
        crop = crop[::-1, :]

    return np.rot90(crop, k=int(torch.randint(0, 4, ())))


class FrameDataset(Dataset):
    def __init__(self, scenes, training):
        self.frames = list_frames(scenes)
        self.training = training

    def __len__(self):
        return 2 * len(self.frames)

    def __getitem__(self, index):
        frame_count = len(self.frames)
        label = NATIVE_LABEL if index < frame_count else SSAA_LABEL
        scene, video, frame_file = self.frames[index % frame_count]
        image = read_rgb(frame_path(scene, video, frame_file, label))

        if self.training:
            image = augment(image)

        tensor = torch.from_numpy(np.ascontiguousarray(
            image)).permute(2, 0, 1).float() / 255.0
        return tensor, torch.tensor(float(label)), SCENES.index(scene)
