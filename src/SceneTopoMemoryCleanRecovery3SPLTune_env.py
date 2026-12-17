import logging
import hashlib
import json
import math
import os
import random
import tempfile

from simWrapper import PolarAction
from TopoNav_env import TopoNavEnv, TopoNavSceneCLEnv
from SceneTopoMemoryCleanRecovery3SPLTuneNav_agent import SceneTopoMemoryCleanRecovery3SPLTuneNavAgent


class SceneTopoMemoryCleanRecovery3SPLTuneEnv(TopoNavEnv):
    """Regular ObjectNav env wrapper for SPLTune without scene-level sharding."""

    def _initialize_agent(self, cfg: dict):
        PolarAction.default = PolarAction(cfg["agent_cfg"]["default_action"], 0, "default")
        cfg["agent_cfg"]["sensor_cfg"] = cfg["sim_cfg"]["sensor_cfg"]
        agent_cls = {
            "SceneTopoMemoryCleanRecovery3SPLTuneNavAgent": SceneTopoMemoryCleanRecovery3SPLTuneNavAgent,
        }[cfg["agent_cls"]]
        self.agent = agent_cls(cfg["agent_cfg"])
        self.agent_cls = cfg["agent_cls"]

    def _initialize_episode(self, episode_ndx: int):
        obs = super()._initialize_episode(episode_ndx)
        if hasattr(self.agent, "configure_scene_topo_memory"):
            scene_id = (
                self.agent.cfg.get("topo_memory_shared_scene_id")
                or getattr(self.simWrapper, "scene_id", None)
                or self.sim_cfg.get("scene_id")
                or "unknown_scene"
            )
            run_name = getattr(self, "outer_run_name", self.cfg.get("name", "default"))
            memory_dir = self.agent.cfg.get("topo_memory_dir")
            self.agent.cfg["scene_id"] = scene_id
            self.agent.configure_scene_topo_memory(scene_id=scene_id, memory_dir=memory_dir, run_name=run_name)
        return obs

    def _episode_run_name_for_resume(self, episode_ndx: int) -> str:
        episode = self.all_episodes[episode_ndx]
        if "hm3d" in self.cfg["dataset"]:
            parts = episode["scene_id"].split("/")[1:]
            scene_id = parts[1][2:5]
        elif "mp3d" in self.cfg["dataset"]:
            scene_id = episode["scene_id"].split("/")[1]
        else:
            scene_id = "unknown"
        return f"{episode_ndx}_{scene_id}"

    def _episode_done_path_for_resume(self, episode_ndx: int) -> str:
        run_name = self._episode_run_name_for_resume(episode_ndx)
        return os.path.join(
            os.environ.get("LOG_DIR"),
            self.outer_run_name,
            self.inner_run_name,
            run_name,
            "df_results.pkl",
        )

    def _write_episode_order_manifest(self, order, assigned_order):
        """Persist the exact offline episode permutation for audit/reproduction."""
        root = os.path.join(
            os.environ.get("LOG_DIR"), self.outer_run_name, "episode_orders"
        )
        os.makedirs(root, exist_ok=True)
        seed = int(self.cfg.get("episode_order_seed", 0))
        payload = {
            "mode": "global_permutation",
            "seed": seed,
            "dataset": self.cfg.get("dataset"),
            "total_episodes": int(self.num_episodes),
            "instances": int(self.cfg.get("instances", 1)),
            "episodes_per_instance": int(self.cfg.get("num_episodes", 0)),
            "permutation": [int(x) for x in order],
            "permutation_sha256": hashlib.sha256(
                json.dumps(order, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "parallel_execution": bool(self.cfg.get("parallel", False)),
            "temporal_order_guarantee": "serial" if int(self.cfg.get("instances", 1)) == 1 else "none",
        }
        worker_payload = dict(payload)
        worker_payload.pop("permutation")
        worker_payload.update({
            "instance": int(self.cfg.get("instance", 0)),
            "assigned_positions": [int(x) for x in assigned_order[0]],
            "assigned_episode_indices": [int(x) for x in assigned_order[1]],
        })

        def atomic_json(path, value):
            fd, tmp = tempfile.mkstemp(prefix=".tmp_episode_order_", suffix=".json", dir=root)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(value, f, sort_keys=True, indent=2)
                    f.write("\n")
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)

        atomic_json(os.path.join(root, "global_permutation.json"), payload)
        atomic_json(
            os.path.join(root, "instance_%03d.json" % int(self.cfg.get("instance", 0))),
            worker_payload,
        )
        return payload["permutation_sha256"]

    def _episode_indices_for_run(self):
        """Return either legacy contiguous indices or a deterministic global permutation shard."""
        instances = int(self.cfg["instances"])
        instance = int(self.cfg["instance"])
        per_instance = int(self.cfg["num_episodes"])
        mode = str(self.cfg.get("episode_order_mode", "dataset_order")).lower()
        if mode != "global_permutation":
            start = instance * math.ceil(self.num_episodes / instances)
            return list(range(start, min(start + per_instance, self.num_episodes)))

        if instances < 1 or instance < 0 or instance >= instances:
            raise ValueError("invalid instance=%s for instances=%s" % (instance, instances))
        required = instances * per_instance
        if bool(self.cfg.get("episode_order_require_full_coverage", True)) and required != self.num_episodes:
            raise ValueError(
                "global permutation requires instances*num_episodes == dataset size; got %d*%d=%d for %d"
                % (instances, per_instance, required, self.num_episodes)
            )
        seed = int(self.cfg.get("episode_order_seed", 0))
        order = list(range(self.num_episodes))
        random.Random(seed).shuffle(order)
        start = instance * per_instance
        stop = min(start + per_instance, self.num_episodes)
        selected = order[start:stop]
        digest = self._write_episode_order_manifest(
            order, (list(range(start, stop)), selected)
        )
        logging.info(
            "EPISODE_ORDER mode=global_permutation seed=%d instance=%d/%d "
            "positions=%d:%d count=%d sha256=%s temporal_order=%s",
            seed, instance, instances, start, stop, len(selected), digest,
            "serial" if instances == 1 else "parallel_nondeterministic",
        )
        return selected

    def run_experiment(self):
        resume = bool(self.cfg.get("resume", False))

        for episode_ndx in self._episode_indices_for_run():
            if resume and os.path.exists(self._episode_done_path_for_resume(episode_ndx)):
                logging.info("RESUME_SKIP episode=%s path=%s", episode_ndx, self._episode_done_path_for_resume(episode_ndx))
                continue

            self.wandb_log_data = {
                "episode_ndx": episode_ndx,
                "instance": self.inner_run_name,
                "total_episodes": self.cfg["instances"] * self.cfg["num_episodes"],
                "task": self.task,
                "task_data": {},
                "spl": 0,
                "goal_reached": False,
            }
            if bool(getattr(self.agent, 'cfg', {}).get('topo_memory_audit_enabled', False)):
                self.agent.topo_memory_audit_episode_index = int(episode_ndx)
                self.agent.topo_memory_audit_worker_index = int(self.cfg.get('instance', 0))

            try:
                self._run_episode(episode_ndx)
            except Exception as e:
                from utils import log_exception

                log_exception(e)
                if self.simWrapper is not None:
                    self.simWrapper.reset()


class SceneTopoMemoryCleanRecovery3SPLTuneSceneCLEnv(TopoNavSceneCLEnv):
    """SceneCL env wrapper for SPL-aware conservative Recovery3."""

    def _initialize_agent(self, cfg: dict):
        PolarAction.default = PolarAction(cfg["agent_cfg"]["default_action"], 0, "default")
        cfg["agent_cfg"]["sensor_cfg"] = cfg["sim_cfg"]["sensor_cfg"]
        agent_cls = {
            "SceneTopoMemoryCleanRecovery3SPLTuneNavAgent": SceneTopoMemoryCleanRecovery3SPLTuneNavAgent,
        }[cfg["agent_cls"]]
        self.agent = agent_cls(cfg["agent_cfg"])
        self.agent_cls = cfg["agent_cls"]
