import logging
from typing import Dict, Optional, Tuple

import numpy as np

from SceneTopoMemoryCleanRecovery3Nav_agent import SceneTopoMemoryCleanRecovery3NavAgent, _text


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


class SceneTopoMemoryCleanRecovery3SPLTuneNavAgent(SceneTopoMemoryCleanRecovery3NavAgent):
    """SPL-aware conservative Recovery3.

    This variant keeps the base SceneTopo/MLLM action by default and only lets
    Recovery3 modify actions under explicit stuck, loop, or invalid-action
    evidence. The goal is to protect successful short paths while retaining
    Recovery3's rescue behavior for true failure modes.
    """

    def _initialize_vlms(self, cfg: dict):
        super()._initialize_vlms(cfg)
        self._reset_recovery3_spl_tune_state()

    def reset(self):
        super().reset()
        self._reset_recovery3_spl_tune_state()

    def _reset_recovery3_spl_tune_state(self):
        self._recovery3_spl_last_modified_step = -100000
        self._recovery3_spl_consecutive_modifications = 0
        self._recovery3_spl_episode_modifications = 0
        self._recovery3_spl_last_decision = {}
        self._recovery3_spl_summary = {
            "triggered": 0,
            "modified": 0,
            "blocked": 0,
            "kept": 0,
        }

    def _recovery3_spl_enabled(self) -> bool:
        return bool(self.cfg.get("recovery3_spl_tune", False))

    def _recent_positions_np(self, window: int):
        out = []
        for pos in list(getattr(self, "recovery_positions", []))[-window:]:
            try:
                out.append(np.array(pos, dtype=np.float32))
            except Exception:
                continue
        return out

    def _no_progress_steps(self, obs: dict) -> int:
        agent_state = (obs or {}).get("agent_state")
        if agent_state is None or not hasattr(agent_state, "position"):
            return 0
        window = max(2, int(self.cfg.get("recovery3_min_no_progress_steps", 3)))
        radius = float(self.cfg.get("recovery3_no_progress_radius", self.cfg.get("recovery3_revisit_radius", 1.5)))
        recent = self._recent_positions_np(window)
        if not recent:
            return 0
        cur = np.array(self._position_list(agent_state.position), dtype=np.float32)
        count = 0
        for pos in reversed(recent):
            if float(np.linalg.norm(cur - pos)) <= radius:
                count += 1
            else:
                break
        return int(count)

    def _revisit_count(self, obs: dict) -> int:
        agent_state = (obs or {}).get("agent_state")
        if agent_state is None or not hasattr(agent_state, "position"):
            return 0
        window = max(4, int(self.cfg.get("recovery3_loop_window", 6)))
        radius = float(self.cfg.get("recovery3_revisit_radius", 1.5))
        cur = np.array(self._position_list(agent_state.position), dtype=np.float32)
        count = 0
        for pos in self._recent_positions_np(window):
            if float(np.linalg.norm(cur - pos)) <= radius:
                count += 1
        return int(count)

    def _oscillation_detected(self) -> bool:
        if not bool(self.cfg.get("recovery3_detect_oscillation", True)):
            return False
        buckets = [str(item) for item in list(getattr(self, "recovery_action_buckets", []))[-4:]]
        if len(buckets) < 4:
            return False
        left = {"left", "hard_left"}
        right = {"right", "hard_right"}
        lr_pattern = buckets[0] in left and buckets[1] in right and buckets[2] in left and buckets[3] in right
        rl_pattern = buckets[0] in right and buckets[1] in left and buckets[2] in right and buckets[3] in left
        forward_back = buckets[0] == buckets[2] and buckets[1] == buckets[3] and buckets[0] != buckets[1]
        return bool(lr_pattern or rl_pattern or forward_back)

    def _loop_state(self, obs: dict, info: dict) -> dict:
        state = super()._loop_state(obs, info)
        no_progress = self._no_progress_steps(obs)
        revisit_count = self._revisit_count(obs)
        oscillation = self._oscillation_detected()
        state.update(
            {
                "no_progress_steps": int(no_progress),
                "revisit_count": int(revisit_count),
                "oscillation_detected": bool(oscillation),
                "spl_trigger": bool(
                    no_progress >= int(self.cfg.get("recovery3_min_no_progress_steps", 3))
                    or revisit_count >= int(self.cfg.get("recovery3_min_revisit_count", 2))
                    or oscillation
                    or state.get("loop_pressure")
                    or state.get("repeated_bucket")
                ),
            }
        )
        return state

    def _bucket_for_action(self, action) -> str:
        try:
            return self._bucket_from_theta(float(action[1]))
        except Exception:
            return "unknown"

    def _candidate_endpoint(self, action):
        agent_state = getattr(self, "_recovery3_last_agent_state", None)
        if agent_state is None:
            return None
        try:
            r, theta = float(action[0]), float(action[1])
            local = np.array([r * np.sin(theta), 0, -r * np.cos(theta)])
            return np.array(self._position_list(agent_state.position), dtype=np.float32) + local.astype(np.float32)
        except Exception:
            return None

    def _efficiency_score(self, idx: int, action, desc: str, scores: Dict[int, float], avoid_buckets=None) -> Tuple[float, dict]:
        avoid_buckets = avoid_buckets or set()
        bucket = self._bucket_for_action(action)
        text = _text(desc)
        endpoint = self._candidate_endpoint(action)
        recent = self._recent_positions_np(max(4, int(self.cfg.get("recovery3_loop_window", 6))))

        revisit_hit = False
        backtrack_hit = False
        min_recent_dist = None
        if endpoint is not None and recent:
            dists = [float(np.linalg.norm(endpoint - pos)) for pos in recent]
            min_recent_dist = min(dists)
            revisit_hit = min_recent_dist <= float(self.cfg.get("recovery3_revisit_radius", 1.5))
            backtrack_hit = len(recent) >= 2 and float(np.linalg.norm(endpoint - recent[-2])) <= float(
                self.cfg.get("recovery3_backtrack_radius", 1.0)
            )

        oscillation_hit = self._oscillation_detected() and bucket in set(list(getattr(self, "recovery_action_buckets", []))[-2:])
        novelty = 0.0 if revisit_hit else float(self.cfg.get("recovery3_novelty_bonus", 0.3))
        forward_progress = 0.0
        if any(k in text for k in ("open doorway", "open door", "open passage", "opening", "corridor", "hallway", "exit", "clear path")):
            forward_progress += 0.25
        if bucket not in avoid_buckets:
            forward_progress += 0.10
        if _safe_float(scores.get(idx), 0.0) >= float(self.cfg.get("recovery3_protect_high_explorable_threshold", 4)):
            forward_progress += 0.15

        revisit_penalty = float(self.cfg.get("recovery3_revisit_penalty", 0.6)) if revisit_hit else 0.0
        backtrack_penalty = float(self.cfg.get("recovery3_backtrack_penalty", 0.8)) if backtrack_hit else 0.0
        oscillation_penalty = float(self.cfg.get("recovery3_oscillation_penalty", 0.7)) if oscillation_hit else 0.0
        long_detour_penalty = 0.0
        if "dead end" in text or "closed door" in text or "no path" in text or bucket == "turnaround":
            long_detour_penalty = float(self.cfg.get("recovery3_long_detour_penalty", 0.35))

        score = novelty + forward_progress - revisit_penalty - backtrack_penalty - oscillation_penalty - long_detour_penalty
        parts = {
            "novelty_bonus": round(novelty, 4),
            "forward_progress_bonus": round(forward_progress, 4),
            "revisit_penalty": round(revisit_penalty, 4),
            "backtrack_penalty": round(backtrack_penalty, 4),
            "oscillation_penalty": round(oscillation_penalty, 4),
            "long_detour_penalty": round(long_detour_penalty, 4),
            "min_recent_dist": None if min_recent_dist is None else round(float(min_recent_dist), 4),
            "bucket": bucket,
        }
        return float(score), parts

    def _candidate_profile(self, idx: int, action, desc: str, scores: Dict[int, float], avoid_buckets=None, recent_buckets=None) -> dict:
        profile = super()._candidate_profile(idx, action, desc, scores, avoid_buckets=avoid_buckets, recent_buckets=recent_buckets)
        if self._recovery3_spl_enabled():
            eff, parts = self._efficiency_score(idx, action, desc, scores, avoid_buckets=avoid_buckets)
            profile["efficiency_score"] = float(eff)
            profile["efficiency_parts"] = parts
            profile["score"] = float(profile.get("score", 0.0)) + float(self.cfg.get("recovery3_efficiency_weight", 0.5)) * eff
        return profile

    def _current_action_high_conf_margin(self, obs: dict, info: dict, current_action: int, current_score: float, alternative_score: float) -> bool:
        if not bool(self.cfg.get("recovery3_protect_high_conf_action", True)):
            return False
        margin = float(self.cfg.get("recovery3_high_conf_margin", 0.25))
        raw_scores = self._candidate_scores_by_action(obs, info.get("a_final") or [])
        raw_current = float(raw_scores.get(int(current_action), 0.0))
        raw_best_alt = max([v for k, v in raw_scores.items() if int(k) != int(current_action)] or [0.0])
        return bool((current_score >= alternative_score + margin) or (raw_current >= raw_best_alt + margin))

    def _cooldown_remaining(self) -> int:
        cooldown = int(self.cfg.get("recovery3_cooldown_steps", 4))
        elapsed = int(self.step_ndx) - int(self._recovery3_spl_last_modified_step)
        return max(0, cooldown - elapsed)

    def _severe_stuck(self, state: dict) -> bool:
        return bool(
            state.get("oscillation_detected")
            or int(state.get("no_progress_steps", 0)) >= int(self.cfg.get("recovery3_min_no_progress_steps", 3)) + 2
            or int(state.get("revisit_count", 0)) >= int(self.cfg.get("recovery3_min_revisit_count", 2)) + 2
        )

    def _current_action_bad_for_spl(self, gate_name: str, obs: dict, info: dict, current_action: int, current_profile: dict, loop_state: dict) -> Tuple[bool, str]:
        if not bool(self.cfg.get("recovery3_veto_only_enabled", False)):
            return True, "veto_only_disabled"

        if gate_name == "early_stop":
            return True, "early_stop_gate"

        action = int(current_action or 0)
        if action <= 0:
            return True, "non_positive_current_action"

        a_final = info.get("a_final") or []
        reachable = bool(self._depth_action_reachable(obs, a_final, action))
        profile = current_profile or {}
        hard_reject = bool(profile.get("hard_reject_keywords"))
        text_parts = [
            str(profile.get("description", "")),
            str(profile.get("reason", "")),
            str(profile.get("evidence", "")),
            str(profile.get("risk_reason", "")),
        ]
        profile_text = " ".join(text_parts).lower()
        bad_keywords = (
            "closed door",
            "wall",
            "dead end",
            "dead-end",
            "blocked",
            "not navigable",
            "non-navigable",
            "no path",
            "obstacle",
        )
        textual_bad = any(keyword in profile_text for keyword in bad_keywords)

        if gate_name == "non_navigable" and (hard_reject or textual_bad or not reachable):
            return True, "non_navigable_current_action"
        if self._severe_stuck(loop_state):
            return True, "severe_stuck"
        if bool(loop_state.get("loop_pressure") or loop_state.get("repeated_bucket")):
            return True, "loop_pressure"
        if int(loop_state.get("no_progress_steps", 0)) >= int(self.cfg.get("recovery3_min_no_progress_steps", 3)):
            return True, "no_progress"
        if int(loop_state.get("revisit_count", 0)) >= int(self.cfg.get("recovery3_min_revisit_count", 2)):
            return True, "revisit_loop"
        if bool(loop_state.get("oscillation_detected", False)):
            return True, "oscillation"
        if hard_reject or textual_bad:
            return True, "profile_hard_reject"
        if not reachable:
            return True, "current_action_depth_unreachable"
        return False, "current_depth_reachable_without_loop"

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
        if not self._recovery3_spl_enabled():
            return super()._should_apply_recovery3_gate(
                gate_name,
                issue_reason,
                obs,
                info,
                current_action,
                alternative_action,
                alternative_profile,
                allow_target_visible_blocked=allow_target_visible_blocked,
            )

        step = info.get("step_metadata", {}) if info else {}
        current_profile = self._current_profile(obs, info.get("a_final") or [], int(current_action))
        # Rescue-only policy: preserve routine VLM navigation and permit an
        # override only after strong, observable failure evidence and a
        # depth-A* verified alternative.  No simulator state is consulted.
        if bool(self.cfg.get('observable_rescue_only_enabled', False)):
            strong_failure, failure_reason = self._observable_strong_failure_state()
            target_visible = bool(self._goal_visible_from_info(info, obs))
            alternative_reachable = bool(
                int(alternative_action or 0) > 0
                and self._depth_action_reachable(obs, info.get('a_final') or [], alternative_action)
            )
            alternative_diverse = self._rescue_alternative_diverse(
                info.get('a_final') or [], current_action, alternative_action
            )
            if target_visible or not strong_failure or not alternative_reachable or not alternative_diverse:
                if target_visible:
                    reason = 'target_visible_guard'
                elif not strong_failure:
                    reason = 'no_strong_failure:' + failure_reason
                elif not alternative_reachable:
                    reason = 'alternative_not_depth_reachable'
                else:
                    reason = 'alternative_not_directionally_diverse'
                decision = {
                    'gate': gate_name,
                    'issue_reason': issue_reason,
                    'current_action': int(current_action),
                    'alternative_action': int(alternative_action or 0),
                    'applied': False,
                    'skip_reason': reason,
                    'strong_failure': bool(strong_failure),
                    'failure_reason': failure_reason,
                    'alternative_depth_reachable': bool(alternative_reachable),
                    'alternative_directionally_diverse': bool(alternative_diverse),
                }
                self._recovery3_spl_last_decision = decision
                return False, decision
        # In the first few actions, protect the original VLM route unless
        # current-frame depth proves its selected exit is unreachable.
        lock_steps = int(self.cfg.get('recovery3_early_trajectory_lock_steps', 0))
        if (
            bool(self.cfg.get('recovery3_early_trajectory_lock_enabled', False))
            and int(self.step_ndx) < lock_steps
            and int(current_action or 0) > 0
            and self._depth_action_reachable(obs, info.get('a_final') or [], current_action)
        ):
            decision = {
                'gate': gate_name,
                'issue_reason': issue_reason,
                'current_action': int(current_action),
                'alternative_action': int(alternative_action or 0),
                'applied': False,
                'skip_reason': 'early_trajectory_lock_depth_reachable',
                'lock_steps': lock_steps,
            }
            self._recovery3_spl_last_decision = decision
            return False, decision

        loop_state = self._loop_state(obs, info)
        target_visible = self._goal_visible_from_info(info, obs)
        stop_protected = bool(self.cfg.get("recovery3_protect_stop", True)) and int(current_action) == -1 and target_visible
        cooldown_remaining = self._cooldown_remaining()
        current_score = float(current_profile.get("score", 0.0))
        alternative_score = float((alternative_profile or {}).get("score", -1e9))
        current_eff = float(current_profile.get("efficiency_score", 0.0))
        alternative_eff = float((alternative_profile or {}).get("efficiency_score", 0.0))
        memory_score = self._memory_confidence(info)
        risk_score = 1.0 if (alternative_profile or {}).get("hard_reject_keywords") else 0.0
        final_score = alternative_score
        current_final_score = current_score
        block_reason = None
        triggered = bool(loop_state.get("spl_trigger") or gate_name in {"early_stop", "non_navigable", "goal_visible"})
        current_bad_for_spl, current_bad_reason = self._current_action_bad_for_spl(
            gate_name, obs, info, current_action, current_profile, loop_state
        )
        episode_modifications = int(getattr(self, "_recovery3_spl_episode_modifications", 0))
        max_episode_modifications = int(self.cfg.get("recovery3_max_episode_modifications", 1000000))
        min_efficiency_gain = float(self.cfg.get("recovery3_min_efficiency_gain", 0.0))

        decision = {
            "gate": gate_name,
            "issue_reason": issue_reason,
            "current_action": int(current_action),
            "alternative_action": int(alternative_action or 0),
            "current_score": round(current_score, 4),
            "alternative_score": round(alternative_score, 4),
            "current_efficiency_score": round(current_eff, 4),
            "alternative_efficiency_score": round(alternative_eff, 4),
            "memory_score": round(memory_score, 4),
            "risk_score": round(risk_score, 4),
            "final_score": round(final_score, 4),
            "current_final_score": round(current_final_score, 4),
            "min_score_margin": float(self.cfg.get("recovery3_min_score_margin", 0.15)),
            "loop_state": loop_state,
            "target_visible": bool(target_visible),
            "cooldown_remaining": int(cooldown_remaining),
            "consecutive_modifications": int(self._recovery3_spl_consecutive_modifications),
            "episode_modifications": int(episode_modifications),
            "max_episode_modifications": int(max_episode_modifications),
            "current_bad_for_spl": bool(current_bad_for_spl),
            "current_bad_reason": current_bad_reason,
            "min_efficiency_gain": float(min_efficiency_gain),
            "applied": False,
            "skip_reason": None,
        }

        if not triggered:
            block_reason = "not_stuck"
        elif bool(self.cfg.get("recovery3_disable_when_target_visible", True)) and target_visible and not allow_target_visible_blocked:
            block_reason = "target_visible_guard"
        elif bool(self.cfg.get("recovery3_disable_near_stop", True)) and self._final_distance(info, obs) is not None and self._final_distance(info, obs) <= float(
            self.cfg.get("recovery3_early_stop_min_goal_distance", 1.0)
        ):
            block_reason = "near_stop_guard"
        elif stop_protected:
            block_reason = "stop_protected"
        elif int(alternative_action or 0) <= 0 or not alternative_profile:
            block_reason = "no_positive_gain_alternative"
        elif cooldown_remaining > 0 and not self._severe_stuck(loop_state):
            block_reason = "cooldown"
        elif self._recovery3_spl_consecutive_modifications >= int(self.cfg.get("recovery3_max_consecutive_modifications", 1)) and not self._severe_stuck(loop_state):
            block_reason = "max_consecutive_modifications"
        elif gate_name != "early_stop" and episode_modifications >= max_episode_modifications and not self._severe_stuck(loop_state):
            block_reason = "max_episode_modifications"
        elif bool(self.cfg.get("recovery3_veto_only_enabled", False)) and gate_name != "early_stop" and not current_bad_for_spl:
            block_reason = "current_action_not_bad:" + current_bad_reason
        elif (
            bool(self.cfg.get("recovery3_require_efficiency_gain_enabled", False))
            and gate_name not in {"early_stop", "non_navigable"}
            and not self._severe_stuck(loop_state)
            and alternative_eff < current_eff + min_efficiency_gain
        ):
            block_reason = "insufficient_efficiency_gain"
        elif bool(self.cfg.get("recovery3_late_stage_guard", True)) and int(self.step_ndx) >= int(
            float(self.cfg.get("recovery3_late_stage_ratio", 0.75)) * max(float(self.cfg.get("max_steps", 40)), 1.0)
        ) and final_score < current_final_score + 2.0 * float(self.cfg.get("recovery3_min_score_margin", 0.15)):
            block_reason = "late_stage_guard"
        elif self._current_action_high_conf_margin(obs, info, current_action, current_final_score, final_score):
            block_reason = "protected_high_conf_action"
        elif risk_score >= float(self.cfg.get("recovery3_max_alternative_risk", 0.9)):
            block_reason = "high_risk_alternative"
        elif final_score < current_final_score + float(self.cfg.get("recovery3_min_score_margin", 0.15)):
            block_reason = "insufficient_score_margin"

        if block_reason:
            decision["skip_reason"] = block_reason
            self._recovery3_spl_last_decision = decision
            return False, decision

        parent_apply, parent_decision = super()._should_apply_recovery3_gate(
            gate_name,
            issue_reason,
            obs,
            info,
            current_action,
            alternative_action,
            alternative_profile,
            allow_target_visible_blocked=allow_target_visible_blocked,
        )
        decision.update(parent_decision)
        decision.update(
            {
                "loop_state": loop_state,
                "current_efficiency_score": round(current_eff, 4),
                "alternative_efficiency_score": round(alternative_eff, 4),
                "memory_score": round(memory_score, 4),
                "risk_score": round(risk_score, 4),
                "final_score": round(final_score, 4),
                "current_final_score": round(current_final_score, 4),
                "cooldown_remaining": int(cooldown_remaining),
                "consecutive_modifications": int(self._recovery3_spl_consecutive_modifications),
                "episode_modifications": int(getattr(self, "_recovery3_spl_episode_modifications", 0)),
                "current_bad_for_spl": bool(current_bad_for_spl),
                "current_bad_reason": current_bad_reason,
            }
        )
        if not parent_apply:
            decision["applied"] = False
            decision["skip_reason"] = decision.get("skip_reason") or "parent_gate_blocked"
            self._recovery3_spl_last_decision = decision
            return False, decision

        decision["applied"] = True
        decision["skip_reason"] = None
        self._recovery3_spl_last_decision = decision
        return True, decision

    def _log_spl_tune_summary(self, info: dict, original_action: int, final_action: int, block_reason: str = ""):
        logs = info.setdefault("logging_data", {})
        decision = dict(self._recovery3_spl_last_decision or {})
        loop_state = decision.get("loop_state") or self._loop_state({}, info)
        modified = int(original_action) != int(final_action)
        triggered = bool(decision.get("issue_reason") or decision.get("applied") or decision.get("skip_reason"))
        block = block_reason or str(decision.get("skip_reason") or "")
        logs["RECOVERY3_SPL_TUNE_ENABLED"] = str(True)
        logs["RECOVERY3_TRIGGERED"] = str(triggered)
        logs["RECOVERY3_TRIGGER_REASON"] = str(decision.get("issue_reason") or decision.get("gate") or "")
        logs["RECOVERY3_ORIGINAL_ACTION"] = str(int(original_action))
        logs["RECOVERY3_FINAL_ACTION"] = str(int(final_action))
        logs["RECOVERY3_ACTION_MODIFIED"] = str(bool(modified))
        logs["RECOVERY3_BLOCK_REASON"] = block
        logs["RECOVERY3_COOLDOWN_REMAINING"] = str(self._cooldown_remaining())
        logs["RECOVERY3_CONSECUTIVE_MODIFICATIONS"] = str(int(self._recovery3_spl_consecutive_modifications))
        logs["RECOVERY3_EPISODE_MODIFICATIONS"] = str(int(getattr(self, "_recovery3_spl_episode_modifications", 0)))
        logs["RECOVERY3_CURRENT_BAD_FOR_SPL"] = str(decision.get("current_bad_for_spl", "N/A"))
        logs["RECOVERY3_CURRENT_BAD_REASON"] = str(decision.get("current_bad_reason", "N/A"))
        logs["RECOVERY3_EFFICIENCY_SCORE"] = str(decision.get("alternative_efficiency_score", "N/A"))
        logs["RECOVERY3_MEMORY_SCORE"] = str(decision.get("memory_score", "N/A"))
        logs["RECOVERY3_RISK_SCORE"] = str(decision.get("risk_score", "N/A"))
        logs["RECOVERY3_FINAL_SCORE"] = str(decision.get("final_score", "N/A"))
        logs["RECOVERY3_REVISIT_COUNT"] = str(loop_state.get("revisit_count", 0))
        logs["RECOVERY3_NO_PROGRESS_STEPS"] = str(loop_state.get("no_progress_steps", 0))
        logs["RECOVERY3_OSCILLATION_DETECTED"] = str(bool(loop_state.get("oscillation_detected", False)))
        logs["RECOVERY3_TARGET_VISIBLE_GUARD"] = str(block == "target_visible_guard")
        logs["RECOVERY3_STOP_PROTECTED"] = str(block == "stop_protected")
        logs["RECOVERY3_SPL_TUNE_DECISION"] = str(decision)

    def _update_final_action(self, agent_action, info: dict, new_action: int):
        old_action = int(info.setdefault("step_metadata", {}).get("action_number", 0) or 0)
        agent_action, info = super()._update_final_action(agent_action, info, new_action)
        if self._recovery3_spl_enabled() and int(new_action) != old_action:
            self._recovery3_spl_last_modified_step = int(self.step_ndx)
            self._recovery3_spl_consecutive_modifications += 1
            self._recovery3_spl_episode_modifications += 1
            self._recovery3_spl_summary["modified"] += 1
        return agent_action, info

    def _apply_severe_stuck_veto(self, obs: dict, agent_action, info: dict):
        if not bool(self.cfg.get("recovery3_severe_stuck_veto_enabled", False)):
            return agent_action, info
        logs = info.setdefault("logging_data", {})
        state = self._loop_state(obs, info)
        logs["RECOVERY3_SEVERE_STUCK_STATE"] = str({"step": int(self.step_ndx), **state})
        if self._goal_visible_from_info(info, obs):
            logs["RECOVERY3_SEVERE_STUCK_VETO"] = str({"applied": False, "skip_reason": "target_visible_guard", "loop_state": state})
            return agent_action, info
        if int(self.step_ndx) < int(self.cfg.get("recovery3_severe_stuck_min_step", 18)):
            logs["RECOVERY3_SEVERE_STUCK_VETO"] = str({"applied": False, "skip_reason": "too_early", "loop_state": state})
            return agent_action, info
        if not self._severe_stuck(state):
            logs["RECOVERY3_SEVERE_STUCK_VETO"] = str({"applied": False, "skip_reason": "not_severe_stuck", "loop_state": state})
            return agent_action, info

        step = info.get("step_metadata", {})
        action = int(step.get("action_number", 0) or 0)
        if action <= 0:
            logs["RECOVERY3_SEVERE_STUCK_VETO"] = str({"applied": False, "skip_reason": "non_positive_current_action", "loop_state": state})
            return agent_action, info
        a_final = info.get("a_final") or []
        avoid = {state.get("last_bucket")} if state.get("last_bucket") else set()
        best_action, profile = self._best_unblocked_candidate(obs, a_final, avoid_buckets=avoid, exclude_ids={action})
        apply, decision = self._should_apply_recovery3_gate(
            "severe_stuck",
            "severe_no_progress_or_revisit",
            obs,
            info,
            action,
            best_action,
            profile,
        )
        if not apply:
            logs["RECOVERY3_SEVERE_STUCK_VETO"] = str({
                "step": int(self.step_ndx),
                "from_action": action,
                "to_action": action,
                "selected_profile": profile,
                "reason": "skip_severe_stuck_veto",
                **decision,
            })
            return agent_action, info
        logs["RECOVERY3_SEVERE_STUCK_VETO"] = str({
            "step": int(self.step_ndx),
            "from_action": action,
            "to_action": best_action,
            "selected_profile": profile,
            "reason": "severe_stuck_structural_veto",
            **decision,
        })
        return self._update_final_action(agent_action, info, best_action)

    def _choose_action(self, obs: dict):
        if not self._recovery3_spl_enabled():
            return super()._choose_action(obs)

        original_enabled = self.cfg.get("recovery3_enabled", True)
        self.cfg["recovery3_enabled"] = False
        try:
            agent_action, info = super()._choose_action(obs)
        finally:
            self.cfg["recovery3_enabled"] = original_enabled

        if not bool(original_enabled):
            return agent_action, info

        info.setdefault("logging_data", {})
        info.setdefault("step_metadata", {})
        original_action = int(info["step_metadata"].get("action_number", 0) or 0)
        self._recovery3_spl_last_decision = {}

        try:
            agent_action, info = self._apply_early_stop_veto(obs, agent_action, info)
            agent_action, info = self._apply_goal_visible_reachability(obs, agent_action, info)
            agent_action, info = self._apply_non_navigable_filter(obs, agent_action, info)
            agent_action, info = self._apply_severe_stuck_veto(obs, agent_action, info)
            agent_action, info = self._apply_late_loop_recovery3(obs, agent_action, info)
        except Exception as exc:
            logging.error("Recovery3 SPLTune failed; keeping current action: %s", exc)
            info.setdefault("logging_data", {})["RECOVERY3_SPL_TUNE_EXCEPTION"] = str(exc)

        final_action = int(info.get("step_metadata", {}).get("action_number", 0) or 0)
        if final_action == original_action:
            self._recovery3_spl_consecutive_modifications = 0
            self._recovery3_spl_summary["kept"] += 1
        else:
            self._recovery3_spl_summary["triggered"] += 1
        self._log_spl_tune_summary(info, original_action, final_action)
        if bool(self.cfg.get("recovery3_log_decision", True)):
            info["logging_data"]["RECOVERY3_DECISION"] = str(
                {
                    "step": int(self.step_ndx),
                    "final_action": final_action,
                    "enabled": True,
                    "spl_tune": True,
                    "summary": dict(self._recovery3_spl_summary),
                }
            )
        return agent_action, info
