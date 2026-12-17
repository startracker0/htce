"""Run an HTCE agent using one of the bundled Habitat configurations."""
import argparse
import os
from pathlib import Path
import random
import sys

import numpy as np
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def setup():
    load_dotenv(ROOT / ".env")
    os.environ.setdefault("LOG_DIR", "./logs")
    os.environ.setdefault("DATASET_ROOT", "./data/habitat")
    random.seed(48)
    np.random.seed(48)


def read_config(dataset):
    with (ROOT / "config" / (dataset + ".yaml")).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config["env_cfg"]["dataset"] = dataset
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["hm3d_v0.1", "hm3d_v0.2", "mp3d"], default="hm3d_v0.2")
    parser.add_argument("--name", "-n")
    parser.add_argument("--resume", action="store_true", default=None)
    for option in ("max_steps", "num_episodes", "log_freq", "instance", "instances", "port"):
        parser.add_argument("--" + option, type=int)
    args = parser.parse_args()
    setup()
    cfg = read_config(args.dataset)
    ec = cfg["env_cfg"]
    ec.update({k: v for k, v in vars(args).items() if v is not None})
    if not 0 <= ec["instance"] < ec["instances"] or ec["num_episodes"] < 1:
        parser.error("Require 0 <= instance < instances and num_episodes >= 1.")
    from SceneTopoMemoryCleanRecovery3SPLTune_env import SceneTopoMemoryCleanRecovery3SPLTuneEnv
    SceneTopoMemoryCleanRecovery3SPLTuneEnv(cfg=cfg).run_experiment()


if __name__ == "__main__":
    main()
