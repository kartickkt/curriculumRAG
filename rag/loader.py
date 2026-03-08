import json
from pathlib import Path


CURRICULUM_PATH = Path("data/curriculum.json")


def load_curriculum():
    with open(CURRICULUM_PATH, "r") as f:
        return json.load(f)