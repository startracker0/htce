import logging
from collections import deque

import numpy as np

from SceneTopoMemoryCleanNav_agent import SceneTopoMemoryCleanNavAgent
from simWrapper import PolarAction
from utils import local_to_global


class SceneTopoMemoryCleanRecoveryNavAgent(SceneTopoMemoryCleanNavAgent):
    """Conservative recovery variant for SceneTopoMemoryClean.

    Uses only observable signals: step index, stop/goal VLM outputs, scene-memory
    confidence, recent positions, and candidate action geometry. It does not use
    distance_to_goal, goal_reached, SPL, shortest path, or other evaluator fields.
    """

    def _initialize_vlms(self, cfg: dict):
        super()._initialize_vlms(cfg)
        self._init_recovery_buffers()

    def _init_recovery_buffers(self):
        window = max(4, int(self.cfg.get("recovery_loop_window", 8)))
        self.recovery_positions = deque(maxlen=max(2 * window, 16))
        self.recovery_action_buckets = deque(maxlen=max(2 * window, 16))

    def reset(self):
        super().reset()
        self._init_recovery_buffers()

    @staticmethod
    def _position_list(position):
        return position.tolist() if hasattr(position, "tolist") else list(position)

    @staticmethod
    def _bucket_from_theta(theta: float) -> str:
        if theta <= -0.28 * np.pi:
            return "hard_left"
        if theta < -0.08 * np.pi:
            return "left"
        if theta >= 0.28 * np.pi:
            return "hard_right"
        if theta > 0.08 * np.pi:
            return "right"
        return "forward"

    def _goal_action_valid(self, goal_number, a_goal) -> bool:
        if goal_number is None or goal_number == 0 or a_goal is None:
            return False
        valid_goal_numbers = set(a_goal.values()) if hasattr(a_goal, "values") else set()
        return goal_number in valid_goal_numbers

    def _recent_motion_stats(self, current_position):
        window = max(4, int(self.cfg.get("recovery_loop_window", 8)))
        radius = float(self.cfg.get("recovery_revisit_radius", 1.5))
        recent = list(self.recovery_positions)[-window:]
        cur = np.array(self._position_list(current_position), dtype=np.float32)
        close_count = 0
        min_dist = None
        for pos in recent:
            try:
                dist = float(np.linalg.norm(cur - np.array(pos, dtype=np.float32)))
            except Exception:
                continue
            min_dist = dist if min_dist is None else min(min_dist, dist)
            if dist <= radius:
                close_count += 1
        span = 0.0
        if recent:
            try:
                pts = np.array(recent + [self._position_list(current_position)], dtype=np.float32)
                span = float(np.max(np.linalg.norm(pts - pts[0], axis=1)))
            except Exception:
                span = 0.0
        return {
            "close_count": close_count,
            "min_recent_dist": min_dist,
            "span": span,
            "loop_pressure": close_count >= int(self.cfg.get("recovery_loop_close_threshold", 3))
            or (len(recent) >= max(3, window // 2) and span <= radius),
        }

    def _recent_bucket_streak(self):
        if not self.recovery_action_buckets:
            return "", 0
        last = self.recovery_action_buckets[-1]
        streak = 0
        for item in reversed(self.recovery_action_buckets):
            if item != last:
                break
            streak += 1
        return last, streak

    def _candidate_recovery_profiles(self, candidates, agent_state):
        if not candidates:
            return []
        max_range = max(max(float(r) for r, _ in candidates), 1e-6)
        revisit_radius = float(self.cfg.get("recovery_revisit_radius", 1.5))
        recent = list(self.recovery_positions)[-max(4, int(self.cfg.get("recovery_loop_window", 8))):]
        profiles = []
        for action_number, (r_i, theta_i) in enumerate(candidates, start=1):
            r_i = float(r_i)
            theta_i = float(theta_i)
            local_pt = np.array([r_i * np.sin(theta_i), 0, -r_i * np.cos(theta_i)])
            try:
                endpoint = local_to_global(agent_state.position, agent_state.rotation, local_pt)
            except Exception:
                endpoint = np.array(self._position_list(agent_state.position), dtype=np.float32) + local_pt
            min_hist_dist = revisit_radius * 2.0
            if recent:
                try:
                    endpoint_arr = np.array(endpoint, dtype=np.float32)
                    min_hist_dist = min(float(np.linalg.norm(endpoint_arr - np.array(pos, dtype=np.float32))) for pos in recent)
                except Exception:
                    min_hist_dist = revisit_radius * 2.0
            revisit_risk = float(np.clip(1.0 - min_hist_dist / max(revisit_radius, 1e-6), 0.0, 1.0))
            distance_norm = float(np.clip(r_i / max_range, 0.0, 1.2))
            turn_cost = float(np.clip(abs(theta_i) / (0.5 * np.pi), 0.0, 1.0))
            bucket = self._bucket_from_theta(theta_i)
            score = 0.78 * distance_norm + 0.30 * (1.0 - revisit_risk) - 0.08 * turn_cost
            profiles.append({
                "action_number": int(action_number),
                "bucket": bucket,
                "r": r_i,
                "theta": theta_i,
                "revisit_risk": revisit_risk,
                "distance_norm": distance_norm,
                "score": float(score),
            })
        return profiles

    def _best_recovery_action(self, candidates, agent_state, avoid_bucket=None):
        profiles = self._candidate_recovery_profiles(candidates, agent_state)
        if not profiles:
            return 0, None
        adjusted = []
        for profile in profiles:
            score = float(profile["score"])
            if avoid_bucket and profile.get("bucket") == avoid_bucket:
                score -= float(self.cfg.get("recovery_repeated_bucket_penalty", 0.18))
            adjusted.append((score, profile))
        adjusted.sort(key=lambda item: item[0], reverse=True)
        best = dict(adjusted[0][1])
        best["adjusted_score"] = float(adjusted[0][0])
        return int(best["action_number"]), best

    def _should_veto_early_stop(self, step_metadata, goal_number, a_goal, localization, target_memory, candidate_count):
        if not bool(self.cfg.get("recovery_early_stop_veto_enabled", True)):
            return False
        if not bool(step_metadata.get("called_stopping")):
            return False
        if int(self.step_ndx) > int(self.cfg.get("recovery_early_stop_max_step", 8)):
            return False
        if candidate_count <= 0:
            return False
        if self._goal_action_valid(goal_number, a_goal):
            return False
        # Scene memory alone is not enough evidence to terminate early; it can be a stale prior.
        return True

    def _apply_late_loop_recovery(self, step_metadata, logging_data, candidates, agent_state, goal_direct, memory_bias):
        if not bool(self.cfg.get("recovery_late_loop_enabled", True)):
            return step_metadata, logging_data
        if goal_direct or not candidates:
            return step_metadata, logging_data
        if int(self.step_ndx) < int(self.cfg.get("recovery_late_loop_min_step", 20)):
            return step_metadata, logging_data
        try:
            current_action = int(step_metadata.get("action_number", -99))
        except Exception:
            return step_metadata, logging_data
        if current_action <= 0:
            return step_metadata, logging_data

        # Do not fight a high-confidence scene-memory override; this preserves the base Clean behavior.
        if memory_bias:
            try:
                memory_action = int(memory_bias.get("action") or 0)
                memory_conf = float(memory_bias.get("confidence") or 0.0)
                high_conf = float(self.cfg.get("recovery_preserve_memory_confidence", 0.78))
                if memory_action == current_action and memory_conf >= high_conf:
                    return step_metadata, logging_data
            except Exception:
                pass

        motion = self._recent_motion_stats(agent_state.position)
        last_bucket, streak = self._recent_bucket_streak()
        repeated_bucket = streak >= int(self.cfg.get("recovery_bucket_streak_trigger", 4))
        if not motion["loop_pressure"] and not repeated_bucket:
            return step_metadata, logging_data

        current_bucket = None
        if 1 <= current_action <= len(candidates):
            current_bucket = self._bucket_from_theta(float(candidates[current_action - 1][1]))
        avoid_bucket = current_bucket if repeated_bucket else last_bucket
        best_action, best_profile = self._best_recovery_action(candidates, agent_state, avoid_bucket=avoid_bucket)
        if best_action <= 0 or best_action == current_action:
            return step_metadata, logging_data

        profiles = {int(p["action_number"]): p for p in self._candidate_recovery_profiles(candidates, agent_state)}
        current_score = float(profiles.get(current_action, {}).get("score", 0.0))
        best_score = float(best_profile.get("adjusted_score", best_profile.get("score", 0.0)))
        if best_score - current_score < float(self.cfg.get("recovery_late_loop_min_gap", 0.20)):
            return step_metadata, logging_data

        step_metadata["action_number"] = best_action
        step_metadata["scene_topo_recovery_guided"] = 1
        logging_data["SCENE_TOPO_RECOVERY_GUARD"] = str({
            "trigger": "late_loop_recovery",
            "from_action": current_action,
            "to_action": best_action,
            "from_score": round(current_score, 4),
            "to_score": round(best_score, 4),
            "loop_pressure": bool(motion["loop_pressure"]),
            "span": round(float(motion["span"]), 4),
            "close_count": int(motion["close_count"]),
            "last_bucket": last_bucket,
            "last_bucket_streak": int(streak),
            "best_profile": best_profile,
        })
        return step_metadata, logging_data

    def _record_recovery_step(self, agent_state, action_number, candidates):
        try:
            action_number = int(action_number)
        except Exception:
            action_number = -99
        bucket = "invalid"
        if action_number == 0:
            bucket = "turnaround"
        elif action_number == -1:
            bucket = "stop"
        elif 1 <= action_number <= len(candidates):
            bucket = self._bucket_from_theta(float(candidates[action_number - 1][1]))
        self.recovery_positions.append(self._position_list(agent_state.position))
        self.recovery_action_buckets.append(bucket)

    def _choose_action(self, obs: dict):
        agent_state = obs["agent_state"]
        goal = str(obs.get("goal", "") or "")

        a_final, images, step_metadata, a_goal, candidate_images = self._run_threads(obs, [obs["color_sensor"]], goal)

        goal_number = None
        location_response = None
        goal_image = candidate_images["color_sensor"].copy()
        if a_goal is not None:
            goal_number, location_response = self._goal_module(goal_image, a_goal, goal)
            images["goal_image"] = goal_image
            valid_goal_numbers = set(a_goal.values()) if hasattr(a_goal, "values") else set()
            if goal_number is not None and goal_number != 0 and goal_number in valid_goal_numbers:
                goal_position, self.goal_mask = self._get_goal_position(a_goal, goal_number, agent_state)
                self.goal_position.append(goal_position)
            elif goal_number is not None and goal_number != 0:
                location_response = "%s\n[SceneTopoMemoryCleanRecovery fallback] invalid goal action: %s" % (location_response, goal_number)
                goal_number = 0

        update_result, target_memory, memory_context = self._update_memory_from_current_step(obs, goal, goal_number, a_goal, location_response)
        localization = update_result.get("localization", {}) if update_result else {}
        memory_bias = self._memory_bias_action(goal, images, target_memory, localization, len(a_final), obs=obs)

        step_metadata["object"] = goal
        step_metadata["scene_topo_memory_room_id"] = update_result.get("current_room_id") if update_result else None
        step_metadata["scene_topo_memory_localized"] = bool(localization.get("localized"))
        step_metadata["scene_topo_memory_confidence"] = float(localization.get("confidence") or 0.0)
        step_metadata["scene_topo_memory_target_found"] = bool(target_memory.get("found_memory")) if target_memory else False

        goal_direct = False
        if step_metadata["called_stopping"] and self._should_veto_early_stop(
            step_metadata,
            goal_number,
            a_goal,
            localization,
            target_memory,
            len(a_final),
        ):
            best_action, best_profile = self._best_recovery_action(a_final, agent_state)
            step_metadata["called_stopping"] = False
            step_metadata["action_number"] = best_action if best_action > 0 else 0
            step_metadata["scene_topo_recovery_stop_veto"] = 1
            logging_data = {
                "ACTION_NUMBER": step_metadata["action_number"],
                "SCENE_TOPO_RECOVERY_STOP_VETO": str({
                    "step": int(self.step_ndx),
                    "goal_number": goal_number,
                    "candidate_count": len(a_final),
                    "best_profile": best_profile,
                    "localized": bool(localization.get("localized")),
                    "confidence": float(localization.get("confidence") or 0.0),
                    "target_found": bool(target_memory.get("found_memory")) if target_memory else False,
                }),
            }
            agent_action = self._action_number_to_polar(step_metadata["action_number"], list(a_final))
        elif step_metadata["called_stopping"]:
            step_metadata["action_number"] = -1
            agent_action = PolarAction.stop
            logging_data = {}
        else:
            if a_goal is not None and self._goal_action_valid(goal_number, a_goal):
                logging_data = {}
                logging_data["ACTION_NUMBER"] = int(goal_number)
                step_metadata["action_number"] = goal_number
                a_final = a_goal
                goal_direct = True
            else:
                step_metadata, logging_data, _ = self._prompting(
                    goal,
                    a_final,
                    images,
                    step_metadata,
                    obs.get("subtask", "{}"),
                    memory_context=memory_context,
                )
                step_metadata, logging_data = self._apply_memory_bias(step_metadata, logging_data, memory_bias, goal_direct=False)
                step_metadata, logging_data = self._apply_late_loop_recovery(
                    step_metadata,
                    logging_data,
                    list(a_final),
                    agent_state,
                    goal_direct=False,
                    memory_bias=memory_bias,
                )
            agent_action = self._action_number_to_polar(step_metadata["action_number"], list(a_final))

        if self.topo_memory_last_step_info.get("semantic_perception"):
            logging_data["SCENE_TOPO_MEMORY_PERCEPTION"] = str(self.topo_memory_last_step_info.get("semantic_perception"))
        logging_data["SCENE_TOPO_MEMORY_UPDATE"] = str(update_result)
        logging_data["SCENE_TOPO_MEMORY_RETRIEVAL"] = str(target_memory)
        logging_data["SCENE_TOPO_MEMORY_CONTEXT"] = memory_context
        if memory_bias:
            logging_data["SCENE_TOPO_MEMORY_BIAS"] = str({k: v for k, v in memory_bias.items() if k not in ["prompt"]})
            logging_data["SCENE_TOPO_MEMORY_BIAS_PROMPT"] = memory_bias.get("prompt", "")
        if a_goal is not None:
            logging_data["LOCATOR_RESPONSE"] = location_response

        self.topo_memory_last_action = step_metadata.get("action_number")
        if self.topo_memory_trajectory:
            self.topo_memory_trajectory[-1]["action"] = self.topo_memory_last_action
        self._record_recovery_step(agent_state, step_metadata.get("action_number", -10), list(a_final))

        metadata = {
            "step_metadata": step_metadata,
            "logging_data": logging_data,
            "a_final": a_final,
            "images": images,
            "step": self.step_ndx,
        }
        return agent_action, metadata
