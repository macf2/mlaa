from pathlib import Path

PART1_DIR = Path(__file__).resolve().parent
DATA_DIR = PART1_DIR.parent / "data"
RESULTS_DIR = PART1_DIR / "results"

# MF: scenes with similar geometry and materials are grouped into a single family
# to avoid data leakage
SCENE_FAMILIES = {
    'abandonedschool': ['abandonedschool'],
    'cbapocalypse': ['cbapocalypse'],
    'floodedgrounds': ['floodedgrounds', 'floodedgroundsbridges'],
    'scifibase': ['scifibase', 'scifibasenightstartstop', 'scifibasestartstop'],
    'scififacility': ['scififacility'],
    'seaport': ['seaport'],
    'spaceshipdemo': ['spaceshipdemo'],
    'suntemple': ['suntemple', 'suntemplebush', 'suntemplelamps'],
}
SCENES = sorted(scene for family in SCENE_FAMILIES.values()
                for scene in family)
FAMILY_OF = {scene: family for family, scenes in SCENE_FAMILIES.items()
             for scene in scenes}

TEST_SCENES = ['abandonedschool', 'seaport', 'spaceshipdemo']
TRAIN_SCENES = [scene for scene in SCENES if scene not in TEST_SCENES]

BATCH_SIZE = 64
EPOCHS = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
CROP_SIZE = 128
SEEDS = [0, 1, 2]
