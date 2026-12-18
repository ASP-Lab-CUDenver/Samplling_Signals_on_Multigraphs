import os
import json
from datetime import datetime


def _slug(value):
    """Make a value filesystem-safe for embedding in a directory/file name."""
    return str(value).replace(" ", "").replace("/", "-")


def params_tag(**params):
    """Build a compact 'key1val1_key2val2' tag from params, skipping None values."""
    parts = [f"{key}{_slug(value)}" for key, value in params.items() if value is not None]
    return "_".join(parts)


def make_experiment_dir(results_root, exp_type, exact_name=None, **params):
    """Create results/<timestamp>_<exp_type>[_<param_tag>]/ and return its path.

    Folder names carry the timestamp and experiment type so results are sortable
    and identifiable without opening them; `params` (e.g. N=300, SNR=5) get folded
    into the name for the same reason.

    Pass `exact_name` to name the folder exactly that (slugged, no timestamp/params)
    instead of the auto-generated name.
    """
    if exact_name:
        dirname = _slug(exact_name)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dirname = f"{timestamp}_{exp_type}"
        tag = params_tag(**params)
        if tag:
            dirname += f"_{tag}"
    path = os.path.join(results_root, dirname)
    os.makedirs(path, exist_ok=True)
    return path


def save_config(config, run_dir, filename="config.json"):
    """Save a dict (or dataclass/object with __dict__) of experiment parameters as JSON."""
    if not isinstance(config, dict):
        config = vars(config)
    path = os.path.join(run_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=str)
    return path


def save_dataframe(df, run_dir, filename):
    if not filename.endswith(".csv"):
        filename += ".csv"
    path = os.path.join(run_dir, filename)
    df.to_csv(path, index=False)
    return path


