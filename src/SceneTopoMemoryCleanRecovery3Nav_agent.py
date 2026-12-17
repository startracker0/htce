import ast
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from SceneTopoMemoryCleanRecoveryNav_agent import SceneTopoMemoryCleanRecoveryNavAgent


OPEN_HINTS = ("open doorway", "open door", "open passage", "opening", "corridor", "hallway", "exit", "open space", "clear path", "side path")
TARGET_HINTS = ("target", "goal", "directly visible", "visible object")


def _text(value: Any) -> str:
    return "" if value is None else str(value).lower()


def _as_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


class SceneTopoMemoryCleanRecovery3NavAgent(SceneTopoMemoryCleanRecoveryNavAgent):
    """Additive Recovery2 post-processor for obvious stop, blockage, and loop failures."""

    def _initialize_vlms(self, cfg: dict):
        super()._initialize_vlms(cfg)

    @staticmethod
    def _actions_by_id(candidates) -> Dict[int, Any]:
        if isinstance(candidates, dict):
            out = {}
            for action, idx in candidates.items():
                try:
                    out[int(idx)] = action
                except Exception:
                    continue
            return out
        if isinstance(candidates, (list, tuple)):
            return {idx: action for idx, action in enumerate(candidates, start=1)}
        return {}

    def _candidate_descriptions_by_action(self, obs: dict, candidates) -> Dict[int, str]:
        raw = self._candidate_descriptions_from_obs(obs or {})
        actions_by_id = self._actions_by_id(candidates)
        out: Dict[int, str] = {}
        if isinstance(raw, dict):
            for key, value in raw.items():
                text = value
                if isinstance(value, dict):
                    text = value.get("description") or value.get("Explanation") or value.get("explanation") or value.get("reason") or value
                try:
                    idx = int(key)
                    if idx in actions_by_id or not actions_by_id:
                        out[idx] = str(text)
                        continue
                except Exception:
                    pass
                try:
                    angle = np.radians(float(key))
                except Exception:
                    continue
                if actions_by_id:
                    idx = min(actions_by_id.keys(), key=lambda i: abs(float(actions_by_id[i][1]) - float(angle)))
                    out[idx] = str(text)
        elif isinstance(raw, (list, tuple)):
            for idx, value in enumerate(raw, start=1):
                if actions_by_id and idx not in actions_by_id:
                    break
                if isinstance(value, dict):
                    value = value.get("description") or value.get("Explanation") or value.get("explanation") or value.get("reason") or value
                out[idx] = str(value)
        return out

    def _candidate_scores_by_action(self, obs: dict, candidates) -> Dict[int, float]:
        raw = obs.get("explorable_value") or {}
        actions_by_id = self._actions_by_id(candidates)
        out: Dict[int, float] = {}
        if isinstance(raw, dict):
            for key, value in raw.items():
                score_value = value.get("Score", value.get("score", value)) if isinstance(value, dict) else value
                try:
                    idx = int(key)
                    out[idx] = float(score_value)
                    continue
                except Exception:
                    pass
                try:
                    angle = np.radians(float(key))
                except Exception:
                    continue
                if actions_by_id:
                    idx = min(actions_by_id.keys(), key=lambda i: abs(float(actions_by_id[i][1]) - float(angle)))
                    try:
                        out[idx] = float(score_value)
                    except Exception:
                        pass
        return out

    def _goal_visible_from_info(self, info: dict, obs: dict) -> bool:
        step = info.get("step_metadata", {}) if info else {}
        logs = info.get("logging_data", {}) if info else {}
        if bool(step.get("goal_visible") or step.get("target_visible") or step.get("goal_visible_reachability_used")):
            return True
        if "LOCATOR_RESPONSE" in logs:
            locator = str(logs.get("LOCATOR_RESPONSE"))
            try:
                parsed = ast.literal_eval(locator)
                if isinstance(parsed, dict):
                    value = parsed.get("Number", parsed.get("number"))
                    return value not in (None, 0, "0")
            except Exception:
                pass
            text = _text(locator)
            if re.search(r"['\"]?number['\"]?\s*:\s*[1-9]", text):
                return True
            if "number" in text and not re.search(r"['\"]?number['\"]?\s*:\s*0", text):
                return True
        return bool(obs.get("goal_visible") or obs.get("target_visible"))

    def _final_distance(self, info: dict, obs: dict) -> Optional[float]:
        step = info.get("step_metadata", {}) if info else {}
        for source in (step, obs):
            for key in ("final_distance_to_goal", "distance_to_goal", "goal_distance"):
                value = _as_float(source.get(key))
                if value is not None:
                    return value
        return None

    def _memory_confidence(self, info: dict) -> float:
        step = info.get("step_metadata", {}) if info else {}
        conf = _as_float(step.get("scene_topo_memory_confidence"), 0.0) or 0.0
        logs = info.get("logging_data", {}) if info else {}
        raw = logs.get("SCENE_TOPO_MEMORY_BIAS")
        if raw:
            try:
                parsed = ast.literal_eval(str(raw))
                conf = max(conf, float(parsed.get("confidence") or 0.0))
            except Exception:
                pass
        return float(conf)

    def _target_candidate_exists(self, goal: str, descriptions: Dict[int, str]) -> bool:
        goal_text = _text(goal)
        if not goal_text:
            return False
        return any(goal_text in _text(desc) for desc in descriptions.values())

    @staticmethod
    def _blocking_obstacle_keywords(desc: str) -> List[str]:
        text = _text(desc)
        hits = []
        direct_block_re = re.compile(
            r"\b(closed door|dead end|no opening|no doorway|no path|no passage|not navigable|not traversable|plain wall|facing wall)\b",
            re.I,
        )
        if direct_block_re.search(text):
            for keyword in ("closed door", "dead end", "no opening", "no doorway", "no path", "no passage", "not navigable", "not traversable", "plain wall", "facing wall"):
                if keyword in text:
                    hits.append(keyword)
        # Ordinary object mentions are not blockage; require an obstruction relation.
        obstruction_re = re.compile(
            r"\b(blocked|blocking|blocks|obstructs|obstructing|occludes|barred|cannot pass|can't pass|narrow|collision|cluttered)\b"
            r".{0,36}\b(wall|closed door|cabinet|table|sofa|bed|furniture|doorframe|door frame|railing|obstacle|path|doorway|route)\b"
            r"|"
            r"\b(wall|closed door|cabinet|table|sofa|bed|furniture|doorframe|door frame|railing|obstacle)\b"
            r".{0,36}\b(blocked|blocking|blocks|obstructs|obstructing|occludes|barred|cannot pass|can't pass|narrow|collision|cluttered)\b",
            re.I,
        )
        if obstruction_re.search(text):
            for keyword in ("wall", "closed door", "cabinet", "table", "sofa", "bed", "furniture", "doorframe", "door frame", "railing", "obstacle", "blocked", "narrow", "clutter"):
                if keyword in text:
                    hits.append(keyword)
        return sorted(set(hits))

    def _hard_reject_keywords(self, desc: str) -> List[str]:
        text = _text(desc)
        hits = []
        has_open_passage = any(k in text for k in ("open doorway", "open passage", "open door", "open hallway", "open corridor"))
        if bool(self.cfg.get("recovery3_closed_door_hard_reject", True)) and "closed door" in text and not has_open_passage:
            hits.append("closed_door")
        if bool(self.cfg.get("recovery3_wall_hard_reject", True)) and re.search(r"\b(plain wall|facing wall|wall ahead|solid wall)\b", text):
            hits.append("wall")
        if bool(self.cfg.get("recovery3_dead_end_hard_reject", True)) and "dead end" in text:
            hits.append("dead_end")
        if re.search(r"\b(no opening|no doorway|no path|no passage|no visible path|not navigable|not traversable)\b", text):
            hits.append("no_path")
        if "behind closed door" in text and not has_open_passage:
            hits.append("closed_door_target_speculation")
        furniture_obstruction = re.search(
            r"\b(cabinet|table|sofa|bed|furniture|doorframe|door frame|railing)\b.{0,36}\b(blocked|blocking|blocks|obstructs|obstructing)\b"
            r"|"
            r"\b(blocked|blocking|blocks|obstructs|obstructing)\b.{0,36}\b(cabinet|table|sofa|bed|furniture|doorframe|door frame|railing)\b",
            text,
        )
        if re.search(r"\bblocked\b|\bblocking\b", text) and not furniture_obstruction:
            hits.append("blocked")
        return sorted(set(hits))

    def _score_candidate(self, idx: int, action, desc: str, scores: Dict[int, float], avoid_buckets=None, recent_buckets=None) -> float:
        avoid_buckets = avoid_buckets or set()
        recent_buckets = recent_buckets or set()
        base = float(scores.get(idx, 0.0))
        try:
            r, theta = float(action[0]), float(action[1])
        except Exception:
            r, theta = 0.0, 0.0
        text = _text(desc)
        bucket = self._bucket_from_theta(theta)
        score = base + 0.25 * min(1.0, r / max(float(self.cfg.get("max_action_dist", 1.7)), 1e-6))
        if bool(self.cfg.get("recovery3_prefer_open_doorway", True)) and any(k in text for k in ("open doorway", "open door", "open passage", "opening")):
            score += 1.0
        if bool(self.cfg.get("recovery3_prefer_corridor_exit", True)) and any(k in text for k in ("corridor", "hallway", "exit")):
            score += 0.55
        if bool(self.cfg.get("recovery3_prefer_unvisited_direction", True)) and bucket not in recent_buckets:
            score += 0.35
        if bucket in avoid_buckets:
            score -= float(self.cfg.get("recovery3_repeated_bucket_penalty", 0.25))
        if self._blocking_obstacle_keywords(desc):
            score -= 2.0
        if self._hard_reject_keywords(desc):
            score -= 100.0
        return score

    def _candidate_profile(self, idx: int, action, desc: str, scores: Dict[int, float], avoid_buckets=None, recent_buckets=None) -> dict:
        raw_score = float(scores.get(idx, 0.0))
        try:
            theta = float(action[1])
            bucket = self._bucket_from_theta(theta)
        except Exception:
            bucket = "unknown"
        adjusted = self._score_candidate(idx, action, desc, scores, avoid_buckets=avoid_buckets, recent_buckets=recent_buckets)
        hard = self._hard_reject_keywords(desc)
        blocked = self._blocking_obstacle_keywords(desc)
        return {
            "candidate_id": int(idx),
            "raw_score": raw_score,
            "score": float(adjusted),
            "description": desc,
            "bucket": bucket,
            "hard_reject_keywords": hard,
            "blocking_keywords": blocked,
            "positive_evidence": self._candidate_positive_gain_evidence(desc, raw_score, bucket),
        }

    def _candidate_positive_gain_evidence(self, desc: str, raw_score: float, bucket: str) -> List[str]:
        text = _text(desc)
        evidence = []
        if any(k in text for k in ("open doorway", "open door", "open passage", "opening", "open space", "clear path", "side path")):
            evidence.append("open_route")
        if any(k in text for k in ("corridor", "hallway", "exit")):
            evidence.append("corridor_exit")
        if bool(self.cfg.get("recovery3_prefer_unvisited_direction", True)) and bucket not in set(self.recovery_action_buckets):
            evidence.append("unvisited_direction")
        if raw_score >= float(self.cfg.get("recovery3_protect_high_explorable_threshold", self.cfg.get("recovery3_preserve_high_explorable_threshold", 4))):
            evidence.append("high_explorable")
        return evidence

    def _best_unblocked_candidate(self, obs: dict, candidates, avoid_buckets=None, exclude_ids=None) -> Tuple[int, Optional[dict]]:
        actions_by_id = self._actions_by_id(candidates)
        descriptions = self._candidate_descriptions_by_action(obs, candidates)
        scores = self._candidate_scores_by_action(obs, candidates)
        recent_buckets = set(self.recovery_action_buckets) if bool(self.cfg.get("recovery3_avoid_recent_buckets", True)) else set()
        exclude_ids = set(exclude_ids or [])
        ranked = []
        for idx, action in actions_by_id.items():
            if idx in exclude_ids:
                continue
            desc = descriptions.get(idx, "")
            hard = self._hard_reject_keywords(desc)
            if hard:
                continue
            profile = self._candidate_profile(idx, action, desc, scores, avoid_buckets=avoid_buckets, recent_buckets=recent_buckets)
            ranked.append((float(profile["score"]), idx, profile))
        if not ranked:
            return 0, None
        ranked.sort(reverse=True, key=lambda item: item[0])
        return int(ranked[0][1]), ranked[0][2]

    def _current_profile(self, obs: dict, candidates, action: int) -> dict:
        actions_by_id = self._actions_by_id(candidates)
        descriptions = self._candidate_descriptions_by_action(obs, candidates)
        scores = self._candidate_scores_by_action(obs, candidates)
        if action not in actions_by_id:
            return {
                "candidate_id": int(action),
                "raw_score": 0.0,
                "score": 0.0,
                "description": "",
                "bucket": "stop" if action == -1 else "turnaround",
                "hard_reject_keywords": [],
                "blocking_keywords": [],
                "positive_evidence": [],
            }
        return self._candidate_profile(action, actions_by_id[action], descriptions.get(action, ""), scores)

    def _should_apply_recovery3_gate(
        self,
        gate_name: str,
        issue_reason: str,
        obs: dict,
        info: dict,
        current_action: int,
        alternative_action: int,
        alternative_profile: Optional[dict],
        allow_target_visible_blocked: bool = False,
    ) -> Tuple[bool, dict]:
        step = info.get("step_metadata", {}) if info else {}
        candidates = info.get("a_final") or []
        current_profile = self._current_profile(obs, candidates, int(current_action))
        target_visible = self._goal_visible_from_info(info, obs)
        memory_conf = self._memory_confidence(info)
        goal = str(obs.get("goal", "") or step.get("object", "") or "")
        descriptions = self._candidate_descriptions_by_action(obs, candidates)
        current_desc = descriptions.get(int(current_action), "")
        current_is_target = bool(goal and goal.lower() in _text(current_desc))
        margin = float(self.cfg.get("recovery3_reroute_margin", 0.30))
        best_score = float((alternative_profile or {}).get("score", -1e9))
        current_score = float(current_profile.get("score", 0.0))
        if gate_name == "goal_visible" and set(current_profile.get("hard_reject_keywords") or []).issubset({"blocked"}):
            current_score = float(current_profile.get("raw_score", 0.0)) - 2.0
        decision = {
            "gate": gate_name,
            "issue_reason": issue_reason,
            "current_action": int(current_action),
            "alternative_action": int(alternative_action or 0),
            "current_score": current_score,
            "alternative_score": best_score,
            "margin": margin,
            "memory_confidence": memory_conf,
            "target_visible": bool(target_visible),
            "current_profile": current_profile,
            "alternative_profile": alternative_profile,
            "applied": False,
            "skip_reason": None,
        }
        if not bool(self.cfg.get("recovery3_gain_aware_enabled", True)):
            decision["applied"] = alternative_action > 0 or gate_name == "early_stop"
            decision["skip_reason"] = None if decision["applied"] else "no_alternative"
            return bool(decision["applied"]), decision
        if not issue_reason:
            decision["skip_reason"] = "no_current_issue"
            return False, decision
        if int(alternative_action or 0) <= 0 or not alternative_profile:
            decision["skip_reason"] = "no_positive_gain_alternative"
            return False, decision
        if bool(self.cfg.get("recovery3_high_spl_protection_enabled", True)):
            if memory_conf >= float(self.cfg.get("recovery3_protect_memory_confidence", 0.75)):
                decision["skip_reason"] = "protected_high_memory_confidence"
                return False, decision
            final_distance = self._final_distance(info, obs)
            if (
                bool(self.cfg.get("recovery3_protect_target_visible", True))
                and target_visible
                and not allow_target_visible_blocked
            ):
                decision["skip_reason"] = "protected_target_visible"
                return False, decision
            if target_visible and final_distance is not None and final_distance <= float(self.cfg.get("recovery3_early_stop_min_goal_distance", 1.0)):
                decision["skip_reason"] = "protected_target_visible_near"
                return False, decision
            if (
                bool(self.cfg.get("recovery3_protect_target_candidate", True))
                and current_is_target
                and not allow_target_visible_blocked
            ):
                decision["skip_reason"] = "protected_target_candidate"
                return False, decision
            raw_current = float(current_profile.get("raw_score", 0.0))
            current_blocked = bool(current_profile.get("hard_reject_keywords") or current_profile.get("blocking_keywords"))
            if (
                raw_current >= float(self.cfg.get("recovery3_protect_high_explorable_threshold", 4))
                and not current_blocked
            ):
                decision["skip_reason"] = "protected_high_explorable_candidate"
                return False, decision
        if not alternative_profile.get("positive_evidence"):
            decision["skip_reason"] = "alternative_lacks_positive_evidence"
            return False, decision
        evidence = set(alternative_profile.get("positive_evidence") or [])
        if gate_name == "goal_visible" and "open_route" not in evidence:
            decision["skip_reason"] = "alternative_lacks_goal_reachable_route"
            return False, decision
        if gate_name == "late_loop" and not evidence.intersection({"open_route", "corridor_exit", "unvisited_direction"}):
            decision["skip_reason"] = "alternative_lacks_loop_escape_evidence"
            return False, decision
        if gate_name == "early_stop" and not evidence.intersection({"open_route", "corridor_exit", "high_explorable"}):
            decision["skip_reason"] = "alternative_lacks_stop_veto_evidence"
            return False, decision
        if best_score < current_score + margin:
            decision["skip_reason"] = "insufficient_reroute_margin"
            return False, decision
        decision["applied"] = True
        decision["skip_reason"] = None
        return True, decision

    def _update_final_action(self, agent_action, info: dict, new_action: int):
        step = info.setdefault("step_metadata", {})
        old = int(step.get("action_number", 0) or 0)
        if old == int(new_action):
            return agent_action, info
        step["action_number"] = int(new_action)
        step["scene_topo_recovery3_guided"] = 1
        a_final = info.get("a_final") or []
        if self.topo_memory_trajectory:
            self.topo_memory_trajectory[-1]["action"] = int(new_action)
        self.topo_memory_last_action = int(new_action)
        agent_state = info.get("agent_state_for_recovery3", None) or getattr(self, "_recovery3_last_agent_state", None)
        if self.recovery_action_buckets:
            self.recovery_action_buckets.pop()
        if self.recovery_positions:
            self.recovery_positions.pop()
        if agent_state is not None:
            self._record_recovery_step(agent_state, int(new_action), list(a_final) if not isinstance(a_final, dict) else list(a_final.keys()))
        return self._action_number_to_polar(int(new_action), list(a_final)), info

    def _apply_early_stop_veto(self, obs: dict, agent_action, info: dict):
        if not bool(self.cfg.get("recovery3_early_stop_veto_enabled", True)):
            return agent_action, info
        step = info.get("step_metadata", {})
        if not bool(step.get("called_stopping")) or int(self.step_ndx) > int(self.cfg.get("recovery3_early_stop_max_step", 5)):
            return agent_action, info
        target_visible = self._goal_visible_from_info(info, obs)
        distance = self._final_distance(info, obs)
        min_dist = float(self.cfg.get("recovery3_early_stop_min_goal_distance", 1.0))
        if target_visible:
            info.setdefault("logging_data", {})["RECOVERY3_EARLY_STOP_VETO"] = str(
                {"gate": "early_stop", "applied": False, "skip_reason": "target_visible", "final_distance_to_goal": distance}
            )
            return agent_action, info
        if distance is None or distance <= min_dist:
            info.setdefault("logging_data", {})["RECOVERY3_EARLY_STOP_VETO"] = str(
                {"gate": "early_stop", "applied": False, "skip_reason": "distance_not_known_or_close", "final_distance_to_goal": distance}
            )
            return agent_action, info
        a_final = info.get("a_final") or []
        best_action, profile = self._best_unblocked_candidate(obs, a_final)
        apply, decision = self._should_apply_recovery3_gate(
            "early_stop",
            "early_stop_far_without_goal_visible",
            obs,
            info,
            -1,
            best_action,
            profile,
        )
        if not apply:
            info.setdefault("logging_data", {})["RECOVERY3_EARLY_STOP_VETO"] = str(decision)
            return agent_action, info
        new_action = best_action
        step["called_stopping"] = False
        logs = info.setdefault("logging_data", {})
        decision["applied"] = True
        decision["from_action"] = -1
        decision["to_action"] = new_action
        logs["RECOVERY3_EARLY_STOP_VETO"] = str({
            "step": int(self.step_ndx),
            "target_visible": bool(target_visible),
            "final_distance_to_goal": distance,
            "min_goal_distance": min_dist,
            "from_action": -1,
            "to_action": new_action,
            "selected_profile": profile,
            **decision,
        })
        return self._update_final_action(agent_action, info, new_action)

    def _apply_goal_visible_reachability(self, obs: dict, agent_action, info: dict):
        if not bool(self.cfg.get("recovery3_goal_visible_reachability_enabled", True)):
            return agent_action, info
        if bool(self.cfg.get("recovery3_preserve_goal_visible", True)) is False:
            return agent_action, info
        if not self._goal_visible_from_info(info, obs):
            return agent_action, info
        step = info.get("step_metadata", {})
        action = int(step.get("action_number", 0) or 0)
        if action <= 0:
            return agent_action, info
        a_final = info.get("a_final") or []
        descriptions = self._candidate_descriptions_by_action(obs, a_final)
        direct_desc = descriptions.get(action, "")
        blocked = self._blocking_obstacle_keywords(direct_desc)
        logs = info.setdefault("logging_data", {})
        if not blocked:
            logs["RECOVERY3_GOAL_VISIBLE_REACHABILITY"] = str({
                "step": int(self.step_ndx),
                "goal_visible": True,
                "direct_candidate_id": action,
                "direct_candidate_blocked": False,
                "selected_candidate_id": action,
                "obstacle_keywords": [],
                "selected_reason": "direct_target_candidate_not_blocked",
            })
            return agent_action, info
        best_action, profile = self._best_unblocked_candidate(
            obs,
            a_final,
            avoid_buckets={self._bucket_from_theta(float(self._actions_by_id(a_final).get(action, (0, 0))[1]))},
            exclude_ids={action},
        )
        apply, decision = self._should_apply_recovery3_gate(
            "goal_visible",
            "goal_visible_direct_path_blocked",
            obs,
            info,
            action,
            best_action,
            profile,
            allow_target_visible_blocked=True,
        )
        if not apply:
            logs["RECOVERY3_GOAL_VISIBLE_REACHABILITY"] = str({
                "step": int(self.step_ndx),
                "goal_visible": True,
                "direct_candidate_id": action,
                "direct_candidate_blocked": True,
                "selected_candidate_id": action,
                "obstacle_keywords": blocked,
                "selected_reason": "skip_gain_aware_reroute",
                **decision,
            })
            return agent_action, info
        logs["RECOVERY3_GOAL_VISIBLE_REACHABILITY"] = str({
            "step": int(self.step_ndx),
            "goal_visible": True,
            "direct_candidate_id": action,
            "direct_candidate_blocked": True,
            "selected_candidate_id": best_action,
            "obstacle_keywords": blocked,
            "selected_reason": "reroute_around_blocked_goal_direction" if best_action > 0 else "all_goal_approaches_blocked_turnaround",
            "selected_profile": profile,
            **decision,
        })
        return self._update_final_action(agent_action, info, best_action)

    def _apply_non_navigable_filter(self, obs: dict, agent_action, info: dict):
        if not bool(self.cfg.get("recovery3_non_navigable_filter_enabled", True)):
            return agent_action, info
        step = info.get("step_metadata", {})
        action = int(step.get("action_number", 0) or 0)
        if action <= 0:
            return agent_action, info
        a_final = info.get("a_final") or []
        descriptions = self._candidate_descriptions_by_action(obs, a_final)
        scores = self._candidate_scores_by_action(obs, a_final)
        records = []
        for idx, desc in descriptions.items():
            hits = self._hard_reject_keywords(desc)
            if hits:
                records.append({
                    "candidate_id": idx,
                    "candidate_description": desc,
                    "blocked_keywords": hits,
                    "original_score": float(scores.get(idx, 0.0)),
                    "filtered_score": 0.0,
                })
        logs = info.setdefault("logging_data", {})
        if records:
            logs["RECOVERY3_CANDIDATE_FILTER"] = str(records)
        selected_hits = self._hard_reject_keywords(descriptions.get(action, ""))
        if not selected_hits:
            return agent_action, info
        best_action, profile = self._best_unblocked_candidate(obs, a_final, exclude_ids={action})
        apply, decision = self._should_apply_recovery3_gate(
            "non_navigable",
            "current_action_hard_rejected",
            obs,
            info,
            action,
            best_action,
            profile,
        )
        if not apply:
            logs["RECOVERY3_ACTION_REROUTE"] = str({
                "step": int(self.step_ndx),
                "from_action": action,
                "to_action": action,
                "blocked_keywords": selected_hits,
                "selected_profile": profile,
                "reason": "skip_gain_aware_reroute",
                **decision,
            })
            return agent_action, info
        logs["RECOVERY3_ACTION_REROUTE"] = str({
            "step": int(self.step_ndx),
            "from_action": action,
            "to_action": best_action,
            "blocked_keywords": selected_hits,
            "selected_profile": profile,
            "reason": "hard_reject_non_navigable",
            **decision,
        })
        return self._update_final_action(agent_action, info, best_action)

    def _loop_state(self, obs: dict, info: dict) -> dict:
        agent_state = obs.get("agent_state")
        motion = self._recent_motion_stats(agent_state.position) if agent_state is not None else {"loop_pressure": False, "close_count": 0, "span": 0.0}
        last_bucket, streak = self._recent_bucket_streak()
        repeated_bucket = streak >= int(self.cfg.get("recovery3_bucket_streak_trigger", 3))
        return {
            "loop_pressure": bool(motion.get("loop_pressure")),
            "close_count": int(motion.get("close_count") or 0),
            "span": float(motion.get("span") or 0.0),
            "last_bucket": last_bucket,
            "last_bucket_streak": int(streak),
            "repeated_bucket": bool(repeated_bucket),
        }

    def _apply_late_loop_recovery3(self, obs: dict, agent_action, info: dict):
        if not bool(self.cfg.get("recovery3_late_loop_enabled", True)):
            return agent_action, info
        logs = info.setdefault("logging_data", {})
        state = self._loop_state(obs, info)
        logs["RECOVERY3_LOOP_STATE"] = str({"step": int(self.step_ndx), **state})
        if int(self.step_ndx) < int(self.cfg.get("recovery3_late_loop_min_step", 24)):
            return agent_action, info
        if self._goal_visible_from_info(info, obs):
            return agent_action, info
        mem_conf = self._memory_confidence(info)
        if mem_conf >= float(self.cfg.get("recovery3_protect_memory_confidence", self.cfg.get("recovery3_preserve_memory_confidence", 0.75))):
            return agent_action, info
        step = info.get("step_metadata", {})
        action = int(step.get("action_number", 0) or 0)
        if action <= 0:
            return agent_action, info
        a_final = info.get("a_final") or []
        descriptions = self._candidate_descriptions_by_action(obs, a_final)
        goal = str(obs.get("goal", "") or step.get("object", "") or "")
        if bool(self.cfg.get("recovery3_preserve_target_candidate", True)) and self._target_candidate_exists(goal, descriptions):
            return agent_action, info
        scores = self._candidate_scores_by_action(obs, a_final)
        if bool(self.cfg.get("recovery3_preserve_high_explorable_candidate", True)):
            current_score = float(scores.get(action, 0.0))
            current_desc = descriptions.get(action, "")
            if current_score >= float(self.cfg.get("recovery3_preserve_high_explorable_threshold", 5)) and not self._hard_reject_keywords(current_desc):
                return agent_action, info
        if not state["loop_pressure"] and not state["repeated_bucket"]:
            return agent_action, info
        avoid = {state["last_bucket"]} if state["last_bucket"] else set()
        best_action, profile = self._best_unblocked_candidate(obs, a_final, avoid_buckets=avoid, exclude_ids={action})
        if best_action == action:
            logs["RECOVERY3_LATE_LOOP_RECOVERY"] = str({
                "step": int(self.step_ndx),
                "from_action": action,
                "to_action": action,
                "memory_confidence": mem_conf,
                "loop_state": state,
                "selected_profile": profile,
                "applied": False,
                "skip_reason": "alternative_same_as_current",
            })
            return agent_action, info
        apply, decision = self._should_apply_recovery3_gate(
            "late_loop",
            "confirmed_loop",
            obs,
            info,
            action,
            best_action,
            profile,
        )
        if not apply:
            logs["RECOVERY3_LATE_LOOP_RECOVERY"] = str({
                "step": int(self.step_ndx),
                "from_action": action,
                "to_action": action,
                "memory_confidence": mem_conf,
                "loop_state": state,
                "selected_profile": profile,
                "reason": "skip_gain_aware_reroute",
                **decision,
            })
            return agent_action, info
        logs["RECOVERY3_LATE_LOOP_RECOVERY"] = str({
            "step": int(self.step_ndx),
            "from_action": action,
            "to_action": best_action,
            "memory_confidence": mem_conf,
            "loop_state": state,
            "selected_profile": profile,
            **decision,
        })
        return self._update_final_action(agent_action, info, best_action)

    def _choose_action(self, obs: dict):
        agent_state = obs.get("agent_state")
        self._recovery3_last_agent_state = agent_state
        agent_action, info = super()._choose_action(obs)
        if not bool(self.cfg.get("recovery3_enabled", True)):
            return agent_action, info
        info.setdefault("logging_data", {})
        info.setdefault("step_metadata", {})
        agent_action, info = self._apply_early_stop_veto(obs, agent_action, info)
        agent_action, info = self._apply_goal_visible_reachability(obs, agent_action, info)
        agent_action, info = self._apply_non_navigable_filter(obs, agent_action, info)
        agent_action, info = self._apply_late_loop_recovery3(obs, agent_action, info)
        if bool(self.cfg.get("recovery3_log_decision", True)):
            info["logging_data"]["RECOVERY3_DECISION"] = str({
                "step": int(self.step_ndx),
                "final_action": int(info.get("step_metadata", {}).get("action_number", 0) or 0),
                "enabled": True,
            })
        return agent_action, info
