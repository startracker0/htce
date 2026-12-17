"""Run frozen transfer using a separately prepared HM3D v0.1 memory."""
import argparse
import glob
import gzip
import json
import logging
import os
from pathlib import Path
from main import setup, read_config


def get_unseen_hm3dv2_scene_ids(dataset_root: str):
    def scan(sub):
        s = set()
        for f in sorted(glob.glob(os.path.join(dataset_root, sub, "val", "content", "*.json.gz"))):
            with gzip.open(f, "rt") as stream:
                d = json.load(stream)
            eps = d.get("episodes", [])
            if eps:
                s.add(os.path.basename(os.path.dirname(eps[0]["scene_id"])))
        return s
    s1 = scan("objectnav_hm3d_v1")
    s2 = scan("objectnav_hm3d_v2")
    return sorted(s2 - s1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, default="htce-frozen")
    parser.add_argument("--instances", type=int, default=32)
    parser.add_argument("--instance", type=int, default=0)
    parser.add_argument("--max_episodes", type=int, default=0, help="If >0, cap episodes per worker (smoke test)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    setup()
    if not 0 <= args.instance < args.instances or args.max_episodes < 0:
        parser.error("Invalid worker index or episode limit.")
    config = read_config("hm3d_v0.2")
    source = Path(os.environ.get("HTCE_FROZEN_SOURCE_DIR", "./outputs/topo_memory_frozen_hm3dv1_source"))
    snapshot = source / "hm3dv1_frozen_source.json"
    if not snapshot.is_file():
        parser.error(f"Missing frozen memory: {snapshot}")
    with snapshot.open(encoding="utf-8") as stream:
        bank = json.load(stream)
    if not bank.get("rooms") or "room_edges" not in bank:
        parser.error("Expected an HTCE snapshot with rooms and room_edges.")
    dataset_root = os.environ["DATASET_ROOT"]
    for split in ("objectnav_hm3d_v1", "objectnav_hm3d_v2"):
        if not any((Path(dataset_root) / split / "val/content").glob("*.json.gz")):
            parser.error(f"Missing validation episodes for {split}")
    unseen_scenes = get_unseen_hm3dv2_scene_ids(dataset_root)
    if not unseen_scenes:
        parser.error("No disjoint scenes found.")
    from SceneTopoMemoryCleanRecovery3SPLTune_env import SceneTopoMemoryCleanRecovery3SPLTuneEnv

    class StrictFrozenDisjointEnv(SceneTopoMemoryCleanRecovery3SPLTuneEnv):
        """Strict scene-disjoint frozen cross-scene transfer env:
        - Evaluates only HM3D v0.2 val scenes strictly disjoint from HM3D v0.1.
        - Reloads the read-only pose-stripped HM3D v0.1 snapshot before every episode.
        - Completely disables agent.evolve() and disk persistence (ZERO GT feedback, ZERO cross-episode writes).
        """

        def _initialize_agent(self, cfg: dict):
            super()._initialize_agent(cfg)
            # Hard-disable evolve so terminal evaluator GT feedback is NEVER used or persisted
            self.agent.evolve = lambda *args, **kwargs: None

        def _episode_indices_for_run(self):
            unseen_set = set(self.cfg["unseen_scene_ids"])
            eligible = []
            for idx, ep in enumerate(self.all_episodes):
                sid = os.path.basename(os.path.dirname(ep["scene_id"]))
                if sid in unseen_set:
                    eligible.append(idx)
            instances = int(self.cfg["instances"])
            instance = int(self.cfg["instance"])
            # Interleaved shard assignment for balanced wall-clock load across workers
            shard = [eligible[i] for i in range(instance, len(eligible), instances)]
            max_eps = int(self.cfg.get("max_episodes_override", 0) or 0)
            if max_eps > 0:
                shard = shard[:max_eps]
            logging.info(
                "STRICT_FROZEN_DISJOINT worker=%d/%d total_unseen=%d assigned=%d",
                instance, instances, len(eligible), len(shard),
            )
            return shard


    # Point strictly to the read-only frozen HM3D v0.1 source snapshot
    ac = config["agent_cfg"]
    ac["topo_memory_enabled"] = True
    ac["topo_memory_dir"] = os.environ.get(
        "HTCE_FROZEN_SOURCE_DIR", "./outputs/topo_memory_frozen_hm3dv1_source"
    )
    ac["topo_memory_shared_scene_id"] = "hm3dv1_frozen_source"
    ac["topo_memory_reset"] = False
    ac["topo_memory_save_every_episode"] = False
    ac["topo_memory_prompt_context_enabled"] = True
    ac["topo_memory_homeomorphic_prior_enabled"] = True
    ac["topo_memory_homeomorphic_prior_weight"] = 0.04
    ac["topo_memory_homeomorphic_efficiency_prior_enabled"] = True
    ac["topo_memory_homeomorphic_graph_skeleton_enabled"] = True
    ac["topo_memory_action_bias_enabled"] = False

    ec = config["env_cfg"]
    ec["dataset"] = "hm3d_v0.2"
    ec["name"] = args.name
    ec["instances"] = args.instances
    ec["instance"] = args.instance
    ec["num_episodes"] = 1000
    ec["max_steps"] = 40
    ec["parallel"] = False
    ec["resume"] = bool(args.resume)
    ec["unseen_scene_ids"] = unseen_scenes
    ec["max_episodes_override"] = args.max_episodes

    env = StrictFrozenDisjointEnv(cfg=config)
    env.run_experiment()


if __name__ == "__main__":
    main()
