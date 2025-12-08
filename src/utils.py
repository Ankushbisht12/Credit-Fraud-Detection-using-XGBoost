# src/utils.py

import os
import numpy as np
import random

RANDOM_STATE = 42


def set_seed(seed: int = RANDOM_STATE):
    """Set random seed for reproducibility."""
    import numpy as np
    import random

    random.seed(seed)
    np.random.seed(seed)


def get_project_root() -> str:
    """Returns the project root directory (one level above src/)."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def get_data_path(filename: str = "creditcard.csv") -> str:
    """Full path to data/<filename> from project root."""
    root = get_project_root()
    return os.path.join(root, "data", filename)


def get_models_dir() -> str:
    """Full path to models/ directory (creates if not exist)."""
    root = get_project_root()
    models_dir = os.path.join(root, "models")
    os.makedirs(models_dir, exist_ok=True)
    return models_dir
