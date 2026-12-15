import json

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from consts import *
from dataset import *


def compute_features(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    gradient = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0),
                        cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    epsilon = 1e-8
    return np.log(np.array([
        # MF: how uneven the jumps are
        laplacian.var() + epsilon,
        # MF: average edge strength
        gradient.mean() + epsilon,
        # MF: jumps per unit of edge strength
        (laplacian.mean() + epsilon) / (gradient.mean() + epsilon),
        # MF: size of the biggest jumps
        np.percentile(laplacian, 99) + epsilon,
    ], dtype=np.float64))


def features_for_all_frames():
    features, labels, scene_ids = [], [], []
    frames = list_frames(SCENES)
    for number, (scene, video, frame_file) in enumerate(frames):
        for label in (NATIVE_LABEL, SSAA_LABEL):
            features.append(compute_features(
                read_rgb(frame_path(scene, video, frame_file, label))))
            labels.append(label)
            scene_ids.append(SCENES.index(scene))

        if number % 1000 == 0:
            print(f"  features: frame {number}/{len(frames)}")

    return np.array(features), np.array(labels), np.array(scene_ids)


def logistic_regression(train_features, train_labels, test_features):
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=500 / len(train_labels)))
    model.fit(train_features, train_labels)
    return model.predict(test_features)


def in_scenes(scene_ids, scenes):
    return np.isin(scene_ids, [SCENES.index(scene) for scene in scenes])


def main():
    features, labels, scene_ids = features_for_all_frames()

    # MF: cross-validation
    fold_accuracy = {}
    for held_out, train_scenes, val_scenes in cv_folds():
        is_train = in_scenes(scene_ids, train_scenes)
        is_val = in_scenes(scene_ids, val_scenes)
        predictions = logistic_regression(
            features[is_train], labels[is_train], features[is_val])
        fold_accuracy[held_out] = float((predictions == labels[is_val]).mean())
    fold_accuracies = np.array(list(fold_accuracy.values()))

    # MF: test
    is_train = in_scenes(scene_ids, TRAIN_SCENES)
    is_test = in_scenes(scene_ids, TEST_SCENES)
    predictions = logistic_regression(
        features[is_train], labels[is_train], features[is_test])
    correct = predictions == labels[is_test]
    test_per_scene = {scene: float(correct[scene_ids[is_test] == SCENES.index(scene)].mean())
                      for scene in TEST_SCENES}

    results = {
        "cv_fold_accuracy": fold_accuracy,
        "cv_mean": float(fold_accuracies.mean()),
        "cv_std": float(fold_accuracies.std(ddof=1)),
        "test_accuracy": float(correct.mean()),
        "test_per_scene": test_per_scene,
    }
    with open(RESULTS_DIR / "baseline_results.json", "w") as file:
        json.dump({"hf_logreg": results}, file, indent=2)


if __name__ == "__main__":
    main()
