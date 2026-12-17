import heapq
import json
import logging

import cv2
import os
import time
import uuid
from typing import Any, Dict, List, Optional

import numpy as np

from WMNav_agent import WMNavAgent
from simWrapper import PolarAction
from topo_memory import (
    FlatMemoryManager,
    SceneTopoMemoryManager,
    build_memory_bias_prompt,
    build_scene_topo_memory_block,
    compute_candidate_memory_bias,
    normalize_object_name,
)


class SceneTopoMemoryNavAgent(WMNavAgent):
    '''WMNav-based ObjectNav agent with scene-wise semantic topological memory.'''

    def _initialize_vlms(self, cfg: dict):
        super()._initialize_vlms(cfg)
        self.topo_memory_enabled = bool(self.cfg.get('topo_memory_enabled', True))
        self.topo_memory = None
        self.topo_memory_scene_id = None
        self.topo_memory_run_name = None
        self.topo_memory_dir = self.cfg.get('topo_memory_dir')
        self._reset_episode_memory_state()

    def configure_scene_topo_memory(self, scene_id: str, memory_dir: str = None, run_name: str = None):
        if not self.topo_memory_enabled:
            return
        if memory_dir is None:
            memory_dir = self.topo_memory_dir or './topo_memory'
        self.topo_memory_scene_id = scene_id
        self.topo_memory_run_name = run_name
        self.topo_memory_dir = memory_dir
        manager_cls = FlatMemoryManager if bool(self.cfg.get('topo_memory_flat_memory_enabled', False)) else SceneTopoMemoryManager
        self.topo_memory = manager_cls(
            scene_id=scene_id,
            memory_dir=memory_dir,
            run_name=run_name,
            localization_threshold=float(self.cfg.get('topo_memory_localization_threshold', 0.60)),
            tentative_threshold=float(self.cfg.get('topo_memory_tentative_threshold', 0.45)),
            max_observations_per_room=int(self.cfg.get('topo_memory_max_observations_per_room', 20)),
            max_viewpoints_per_object=int(self.cfg.get('topo_memory_max_viewpoints_per_object', 10)),
            reset_memory=bool(self.cfg.get('topo_memory_reset', False)),
        )
        self.topo_memory.create_room_threshold = float(self.cfg.get('topo_memory_create_room_threshold', 0.70))
        self.topo_memory.create_room_min_observations = int(self.cfg.get('topo_memory_create_room_min_observations', 2))
        self.topo_memory.instance_ambiguity_margin = float(self.cfg.get('topo_memory_instance_ambiguity_margin', 0.08))
        self.topo_memory.allow_duplicate_room_names = bool(self.cfg.get('topo_memory_allow_duplicate_room_names', True))
        self.topo_memory.new_instance_threshold = float(self.cfg.get('topo_memory_new_instance_threshold', 0.55))
        self.topo_memory.homeomorphic_prior_enabled = bool(self.cfg.get('topo_memory_homeomorphic_prior_enabled', False))
        self.topo_memory.homeomorphic_prior_weight = float(self.cfg.get('topo_memory_homeomorphic_prior_weight', 0.12))
        self.topo_memory.homeomorphic_disconnected_penalty = float(self.cfg.get('topo_memory_homeomorphic_disconnected_penalty', 0.0))
        self.topo_memory.homeomorphic_max_path_len = int(self.cfg.get('topo_memory_homeomorphic_max_path_len', 8))
        self.topo_memory.homeomorphic_efficiency_prior_enabled = bool(self.cfg.get('topo_memory_homeomorphic_efficiency_prior_enabled', False))
        self.topo_memory.homeomorphic_efficiency_min_localization_confidence = float(self.cfg.get('topo_memory_homeomorphic_efficiency_min_localization_confidence', 0.75))
        self.topo_memory.homeomorphic_efficiency_min_path_confidence = float(self.cfg.get('topo_memory_homeomorphic_efficiency_min_path_confidence', 0.65))
        self.topo_memory.homeomorphic_efficiency_max_skeleton_len = int(self.cfg.get('topo_memory_homeomorphic_efficiency_max_skeleton_len', 4))
        self.topo_memory.homeomorphic_efficiency_length_tau = float(self.cfg.get('topo_memory_homeomorphic_efficiency_length_tau', 2.0))
        self.topo_memory.homeomorphic_efficiency_require_success = bool(self.cfg.get('topo_memory_homeomorphic_efficiency_require_success', True))
        self.topo_memory.homeomorphic_graph_skeleton_enabled = bool(self.cfg.get('topo_memory_homeomorphic_graph_skeleton_enabled', False))
        self.topo_memory.homeomorphic_match_success_enabled = bool(self.cfg.get('topo_memory_homeomorphic_match_success_enabled', True))
        self.topo_memory.homeomorphic_transition_contraction_enabled = bool(self.cfg.get('topo_memory_homeomorphic_transition_contraction_enabled', True))
        self.topo_memory.merge_remote_visible_into_in_room = bool(self.cfg.get('topo_memory_merge_remote_visible_into_in_room', False))
        self.topo_memory.homeomorphic_next_hop_gate_mode = str(self.cfg.get('topo_memory_homeomorphic_next_hop_gate_mode', 'soft')).lower()
        self.topo_memory.homeomorphic_next_hop_bonus = float(self.cfg.get('topo_memory_homeomorphic_next_hop_bonus', 0.16))
        self.topo_memory.homeomorphic_next_hop_miss_penalty = float(self.cfg.get('topo_memory_homeomorphic_next_hop_miss_penalty', 0.08))
        self.topo_memory.scope_topology_by_physical_scene = bool(self.cfg.get('topo_memory_scope_topology_by_physical_scene', False))
        self.topo_memory.cross_scene_templates_enabled = bool(self.cfg.get('topo_memory_cross_scene_templates_enabled', False))
        self.topo_memory.cross_scene_template_window = int(self.cfg.get('topo_memory_cross_scene_template_window', 3))
        self.topo_memory.cross_scene_template_min_alignment = float(self.cfg.get('topo_memory_cross_scene_template_min_alignment', 0.76))
        logging.info(
            'SCENE_TOPO_MEMORY_CONFIG scene_id=%s path=%s rooms=%d edges=%d',
            scene_id,
            self.topo_memory.memory_path,
            self.topo_memory.room_count(),
            self.topo_memory.edge_count(),
        )

    def _ensure_topo_memory(self):
        if not self.topo_memory_enabled or self.topo_memory is not None:
            return
        scene_id = self.topo_memory_scene_id or self.cfg.get('scene_id') or 'unknown_scene'
        memory_dir = self.topo_memory_dir or './topo_memory'
        self.configure_scene_topo_memory(scene_id=scene_id, memory_dir=memory_dir, run_name=self.topo_memory_run_name)

    def _reset_episode_memory_state(self):
        self.topo_memory_episode_id = str(uuid.uuid4())[:8]
        self.topo_memory_prev_room_id = None
        self.topo_memory_last_action = None
        self.topo_memory_last_goal = ''
        self.topo_memory_last_step_info = {}
        self.topo_memory_last_observation = None
        self.topo_memory_trajectory = []
        # Self-built short-horizon odometry: never simulator pose.
        self.topo_memory_odom_pose = np.zeros(3, dtype=float)  # x, z, yaw
        self.topo_memory_pending_motion = None
        self.topo_memory_last_issued_motion = None
        self.topo_memory_prev_rgb = None
        self.topo_memory_prev_depth = None
        self.topo_memory_visual_stuck_streak = 0
        self.topo_memory_visual_motion = {}
        self.topo_memory_audit_update_ms = 0.0
        self.topo_memory_audit_retrieval_ms = 0.0
        self.topo_memory_audit_raw_match_ms = 0.0
        self.topo_memory_audit_canonical_match_ms = 0.0
        self.topo_memory_audit_retrieval_calls = 0
        self.topo_memory_audit_match_candidate_count = 0
        self.topo_memory_audit_context_chars = 0
        self.topo_memory_audit_vlm_calls = 0

    def _topo_memory_audit_enabled(self) -> bool:
        return bool(self.cfg.get('topo_memory_audit_enabled', False))

    def _call_vlm_chat(self, vlm, images, prompt: str, max_tokens: int = 1024):
        """Count calls for audit only; the request and response are untouched."""
        if getattr(self, 'topo_memory_audit_vlm_calls', None) is not None:
            self.topo_memory_audit_vlm_calls += 1
        return super()._call_vlm_chat(vlm, images, prompt, max_tokens=max_tokens)

    def _append_topo_memory_audit_event(self, kind: str, payload: dict):
        """Append a per-worker audit event without changing memory decisions."""
        if not self._topo_memory_audit_enabled():
            return
        try:
            root = os.path.join(self.topo_memory_dir or '.', 'audit_events')
            os.makedirs(root, exist_ok=True)
            worker = int(getattr(self, 'topo_memory_audit_worker_index', 0))
            path = os.path.join(root, '%s_instance_%03d.jsonl' % (kind, worker))
            event = dict(payload or {})
            event.update({
                'schema_version': 1,
                'event_time_unix': round(time.time(), 6),
                'run_name': self.topo_memory_run_name,
                'worker_instance': worker,
                'episode_token': self.topo_memory_episode_id,
                'episode_index': getattr(self, 'topo_memory_audit_episode_index', None),
            })
            with open(path, 'a', encoding='utf-8') as handle:
                handle.write(json.dumps(event, sort_keys=True, ensure_ascii=False) + '\n')
        except Exception as exc:
            logging.warning('TOPO_MEMORY_AUDIT_WRITE_FAILED kind=%s error=%s', kind, exc)

    def _topo_memory_route_audit_event(self, target: str, room_id: str, trajectory_info: dict):
        if not self._topo_memory_audit_enabled() or not room_id:
            return
        room = self.topo_memory.memory.get('rooms', {}).get(room_id, {})
        obj = (room.get('objects') or {}).get(normalize_object_name(target)) or {}
        records = obj.get('success_records') or []
        record = records[-1] if records else {}
        route_ids = list(record.get('room_trajectory') or trajectory_info.get('room_trajectory') or [])
        route_names = [
            self.topo_memory.memory.get('rooms', {}).get(rid, {}).get('room_name', 'unknown room')
            for rid in route_ids
        ]
        normalized_roles = [str(name or 'unknown room') for name in route_names]
        raw_roles = list(trajectory_info.get('raw_room_labels') or [])
        if len(raw_roles) != len(route_ids):
            raw_roles = list(normalized_roles)
        raw_roles = [str(name or 'unknown room') for name in raw_roles]
        canonical = list(record.get('path_skeleton') or [])
        signature = record.get('homeomorphic_signature') or {}
        non_transition = [role for role in canonical if role != 'transition']
        self._append_topo_memory_audit_event('successful_routes', {
            'event_type': 'successful_route',
            'target_object': normalize_object_name(target),
            'final_node_id': room_id,
            'raw_node_route': route_ids,
            'raw_vlm_semantic_route': raw_roles,
            'normalized_semantic_route': normalized_roles,
            'canonical_route': canonical,
            'canonical_signature': signature,
            'anchor_start': non_transition[0] if non_transition else None,
            'anchor_end': non_transition[-1] if non_transition else None,
            'route_steps': len(route_ids),
            'canonical_steps': len(canonical),
        })

    def _advance_local_odometry(self):
        """Integrate only the previous issued action, never simulator state."""
        motion = self.topo_memory_pending_motion
        if not motion:
            return
        try:
            radius = max(0.0, float(motion.get('radius', 0.0)))
            theta = float(motion.get('theta', 0.0))
            scale = float(self.cfg.get('local_metric_odometry_step_scale', 1.0))
            radius *= max(0.0, min(1.0, scale))
            x, z, yaw = [float(v) for v in self.topo_memory_odom_pose]
            # PolarAction is issued as (r, -theta). Keep all comparisons in
            # this episode-local frame instead of treating theta as world yaw.
            dx_local, dz_local = radius * np.sin(theta), -radius * np.cos(theta)
            dx = np.cos(yaw) * dx_local + np.sin(yaw) * dz_local
            dz = -np.sin(yaw) * dx_local + np.cos(yaw) * dz_local
            self.topo_memory_odom_pose = np.asarray([x + dx, z + dz, yaw - theta], dtype=float)
        except Exception as exc:
            logging.warning('LOCAL_METRIC_ODOMETRY_ADVANCE_FAILED %s', exc)
        finally:
            self.topo_memory_pending_motion = None

    def _local_odom_endpoint(self, action):
        """Return a candidate endpoint in self-built odometry coordinates."""
        radius, theta = float(action[0]), float(action[1])
        x, z, yaw = [float(v) for v in self.topo_memory_odom_pose]
        dx_local, dz_local = radius * np.sin(theta), -radius * np.cos(theta)
        return np.asarray([
            x + np.cos(yaw) * dx_local + np.sin(yaw) * dz_local,
            z - np.sin(yaw) * dx_local + np.cos(yaw) * dz_local,
        ], dtype=float)

    def _record_local_metric_motion(self, action_number, candidates):
        """Queue the selected candidate for next-step odometry integration."""
        try:
            action_number = int(action_number)
            actions = list(candidates or [])
            if 1 <= action_number <= len(actions):
                radius, theta = actions[action_number - 1]
                motion = {'radius': float(radius), 'theta': float(theta)}
                self.topo_memory_pending_motion = dict(motion)
                self.topo_memory_last_issued_motion = dict(motion)
        except Exception as exc:
            logging.warning('LOCAL_METRIC_ODOMETRY_RECORD_FAILED %s', exc)

    def reset(self):
        super().reset()
        self._reset_episode_memory_state()
        if bool(self.cfg.get('topo_memory_episode_reset', False)) and self.topo_memory is not None:
            self.topo_memory.memory = self.topo_memory._empty_memory()
            logging.info('TOPO_MEMORY_EPISODE_RESET cleared in-memory memory at episode start')

    @staticmethod
    def _safe_list(value: Any):
        if value is None:
            return None
        try:
            if hasattr(value, 'tolist'):
                return value.tolist()
            if isinstance(value, (list, tuple)):
                return [float(x) for x in value]
        except Exception:
            return None
        return None

    @staticmethod
    def _safe_rotation(value: Any):
        if value is None:
            return None
        try:
            if hasattr(value, 'tolist'):
                return value.tolist()
            attrs = ['w', 'x', 'y', 'z']
            if all(hasattr(value, a) for a in attrs):
                return [float(getattr(value, a)) for a in attrs]
            if isinstance(value, (list, tuple)):
                return [float(x) for x in value]
        except Exception:
            return None
        return None

    def _prompting(self, goal, a_final: list, images: dict, step_metadata: dict, subtask: str, memory_context: str = None):
        prompt_type = 'action'
        action_prompt = self._construct_prompt(goal, prompt_type, subtask, num_actions=len(a_final))
        if memory_context:
            action_prompt += (
                '\n\n[SCENE MEMORY CONTEXT]\n'
                'The following scene memory is guidance only. Choose only one visible numbered action. Current visual evidence has priority.\n'
                + memory_context.strip()
            )

        prompt_images = [images['color_sensor']]
        if 'goal_image' in images:
            prompt_images.append(images['goal_image'])

        response = self._call_vlm_chat(self.ActionVLM, prompt_images, action_prompt, max_tokens=512)
        logging_data = {}
        candidate_count = len(a_final)
        try:
            response_dict = self._eval_response(response)
            action_number = int(response_dict['action'])
            if action_number != 0 and not (1 <= action_number <= candidate_count):
                raise ValueError('out_of_range_action:%s/n=%s' % (action_number, candidate_count))
            step_metadata['action_number'] = action_number
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            logging.error('Error parsing response %s', exc)
            step_metadata['success'] = 0
            step_metadata['action_number'] = 0 if candidate_count == 0 else 1
            logging_data['ACTION_PARSE_FALLBACK'] = str(exc)
        finally:
            logging_data['ACTION_NUMBER'] = step_metadata.get('action_number')
            logging_data['ACTION_PROMPT'] = action_prompt
            logging_data['ACTION_RESPONSE'] = response
        return step_metadata, logging_data, response

    def _visible_objects_from_step(self, obs: dict, goal: str, goal_number, a_goal) -> List[str]:
        visible = []
        extra = obs.get('visible_objects') or obs.get('detected_objects') or obs.get('objects') or []
        if isinstance(extra, str):
            extra = [extra]
        for item in extra:
            if isinstance(item, dict):
                item = item.get('category') or item.get('name') or item.get('object_name')
            obj = normalize_object_name(item)
            if obj and obj not in visible:
                visible.append(obj)
        return visible

    def _semantic_perception(self, obs: dict, goal: str, location_response: str = None) -> Dict[str, Any]:
        if not bool(self.cfg.get('topo_memory_perception_enabled', True)):
            return {}
        period = max(1, int(self.cfg.get('topo_memory_perception_period', 1)))
        if self.step_ndx % period != 0:
            return {}
        prompt = (
            'Describe the current scene for ObjectNav semantic memory. '
            'Return STRICT JSON or Python dict only with keys room_name, visible_objects, and visual_summary. '
            'Use room names like bedroom, bathroom, living room, kitchen, corridor, hallway, dining room, office, storage room, unknown room. '
            'The target categories chair, toilet, sofa, bed, plant, and tv screen are objects, not rooms. '
            'If a toilet is visible, put toilet in visible_objects; if the room is restroom/washroom/toilet room, set room_name to bathroom. '
            'Do not invent objects that are not visible. Current target: %s.' % goal
        )
        try:
            response = self._call_vlm_single(self.PredictVLM, obs['color_sensor'], prompt, max_tokens=256)
            parsed = self._eval_response(response)
            if not isinstance(parsed, dict):
                parsed = {}
            visible = parsed.get('visible_objects') or parsed.get('objects') or []
            if isinstance(visible, str):
                visible = [visible]
            return {
                'room_name': parsed.get('room_name') or parsed.get('current_room') or parsed.get('room'),
                'visible_objects': visible,
                'visual_summary': parsed.get('visual_summary') or parsed.get('summary') or '',
                'response': response,
            }
        except Exception as exc:
            logging.error('TOPO_MEMORY_PERCEPTION_FAILED %s', exc)
            return {'error': str(exc)}

    def _visual_summary(self, obs: dict, location_response: str = None) -> str:
        parts = []
        for key in ['subtask', 'goal_flag']:
            value = obs.get(key)
            if value:
                parts.append('%s: %s' % (key, value))
        if location_response:
            parts.append('locator: %s' % location_response)
        return ' '.join(str(x) for x in parts if x)

    def _update_memory_from_current_step(self, obs: dict, goal: str, goal_number, a_goal, location_response: str):
        self._ensure_topo_memory()
        if not self.topo_memory_enabled or self.topo_memory is None:
            return {}, {'found_memory': False, 'navigation_prior': ''}, ''
        self._advance_local_odometry()
        visual_motion = self._update_visual_motion_consistency(obs)
        perception = self._semantic_perception(obs, goal, location_response=location_response)
        visual_summary = perception.get('visual_summary') or self._visual_summary(obs, location_response=location_response)
        visible_objects = self._visible_objects_from_step(obs, goal, goal_number, a_goal)
        for item in perception.get('visible_objects') or []:
            obj = normalize_object_name(item, context=visual_summary)
            if obj and obj not in visible_objects:
                visible_objects.append(obj)
        step_info = {
            'episode_id': self.topo_memory_episode_id,
            'step_id': self.step_ndx,
            # Relative odometry only; do not consume simulator world pose/rotation.
            'position': [float(self.topo_memory_odom_pose[0]), 0.0, float(self.topo_memory_odom_pose[1])],
            'rotation': [float(self.topo_memory_odom_pose[2])],
            'room_name': perception.get('room_name'),
            'visible_objects': visible_objects,
            'visual_summary': visual_summary,
            'subtask': obs.get('subtask', ''),
            'location_response': location_response,
            'goal_visible': False,
            'target_object': goal,
            'prev_room_id': self.topo_memory_prev_room_id,
            'last_action': self.topo_memory_last_action,
        }
        update_start = time.perf_counter()
        update = self.topo_memory.update_from_observation(obs, visual_summary, step_info)
        update_ms = (time.perf_counter() - update_start) * 1000.0
        localization = update.get('localization', {})
        current_room_id = update.get('current_room_id') if localization.get('localized') else None
        if current_room_id:
            self.topo_memory_prev_room_id = current_room_id
        self.topo_memory.current_localization = localization
        self.topo_memory.current_localization_confidence = float(localization.get('confidence') or 0.0)
        retrieval_start = time.perf_counter()
        target_memory = self.topo_memory.retrieve_target_memory(goal, current_room=current_room_id)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000.0
        self.topo_memory_audit_update_ms += update_ms
        self.topo_memory_audit_retrieval_ms += retrieval_ms
        self.topo_memory_audit_retrieval_calls += 1
        if self._topo_memory_audit_enabled():
            topology = (target_memory or {}).get('homeomorphic_topology') or {}
            timing = self.topo_memory.audit_route_match_cost(topology, (target_memory or {}).get('object_memory'))
            self.topo_memory_audit_raw_match_ms += float(timing.get('raw_match_ms') or 0.0)
            self.topo_memory_audit_canonical_match_ms += float(timing.get('canonical_match_ms') or 0.0)
            self.topo_memory_audit_match_candidate_count += int(timing.get('success_route_candidates') or 0)
        # In scene-id-free template mode, never expose the legacy all-scenes
        # room graph to the prompt or action gate. Only an aligned template is
        # allowed to provide memory guidance.
        template_mode = bool(self.cfg.get('topo_memory_cross_scene_templates_enabled', False))
        if template_mode:
            localization = {
                'localized': False,
                'tentative': False,
                'status': 'template_only',
                'room_id': None,
                'room_name': None,
                'confidence': 0.0,
                'reason': 'scene-id-free template mode',
            }
            update['localization'] = localization
        memory_context = ''
        guidance_level, guidance_reason = (0, 'template_mode') if template_mode else self._global_memory_guidance_level(localization, obs)
        if bool(self.cfg.get('topo_memory_prompt_context_enabled', True)):
            if template_mode and target_memory.get('cross_scene_template'):
                memory_context = build_scene_topo_memory_block(localization, target_memory, goal, memory=self.topo_memory)
            elif target_memory.get('found_memory') and guidance_level == 1:
                room = target_memory.get('target_room_name') or 'a semantically likely room'
                memory_context = '[Level 1 semantic prior] The target %s is often associated with %s. Use only as a tie-break; keep a clear open forward route.' % (goal, room)
            elif target_memory.get('found_memory') and guidance_level == 2:
                room = target_memory.get('target_room_name') or 'a semantically likely room'
                memory_context = '[Level 2 local semantic prior] Local evidence is uncertain. Prefer an open, unvisited visible exit consistent with %s; do not assume an old route is geometrically valid.' % room
            elif target_memory.get('found_memory') and guidance_level == 3:
                memory_context = build_scene_topo_memory_block(localization, target_memory, goal, memory=self.topo_memory)
        if (
            not memory_context
            and bool(self.cfg.get('topo_memory_homeomorphic_prompt_context_enabled', False))
            and target_memory.get('found_memory')
        ):
            topo = (target_memory or {}).get('homeomorphic_topology') or {}
            try:
                homeo_score = float(topo.get('score') or 0.0)
            except Exception:
                homeo_score = 0.0
            min_homeo_score = float(self.cfg.get('topo_memory_homeomorphic_prompt_min_score', 0.20))
            prior = str((target_memory or {}).get('navigation_prior') or '').strip()
            if prior and homeo_score >= min_homeo_score:
                memory_context = (
                    '[Homeomorphic route memory] '
                    + prior
                    + ' Current visual evidence has priority; use this only as soft route-level guidance.'
                )

        target_memory = dict(target_memory or {})
        target_memory['guidance_level'] = guidance_level
        target_memory['guidance_reason'] = guidance_reason
        self.topo_memory_last_goal = goal
        self.topo_memory_last_step_info = dict(step_info)
        self.topo_memory_last_step_info['semantic_perception'] = perception
        self.topo_memory_last_step_info['visual_motion'] = visual_motion
        self.topo_memory_last_step_info['current_room_id'] = current_room_id
        self.topo_memory_last_step_info['localization'] = localization
        self.topo_memory_last_observation = obs
        self.topo_memory_audit_context_chars += len(memory_context or '')
        self.topo_memory_trajectory.append({
            'step_id': self.step_ndx,
            'goal': goal,
            'room_id': current_room_id,
            'room_name': localization.get('room_name'),
            # This is the pre-normalization VLM perception, retained only in
            # the audit event so alias fragmentation is measurable.
            'raw_room_label': perception.get('room_name'),
            'localized': bool(localization.get('localized')),
            'confidence': float(localization.get('confidence') or 0.0),
            'position': step_info.get('position'),
            'action': self.topo_memory_last_action,
            'visual_summary': visual_summary,
        })
        return update, target_memory, memory_context

    def _candidate_descriptions_from_obs(self, obs: dict):
        for key in ['candidate_descriptions', 'action_descriptions', 'topo_memory_candidate_descriptions']:
            if key in obs and obs.get(key):
                return obs.get(key)
        reason = obs.get('exploration_reason') or obs.get('reason')
        return reason

    def _global_memory_guidance_level(self, localization: Dict[str, Any], obs: dict) -> tuple:
        """0=none, 1=semantic, 2=local semantic, 3=full rescue."""
        rescue, reason = self._global_memory_rescue_state()
        if rescue:
            return 3, reason
        confidence = float((localization or {}).get('confidence') or 0.0)
        room = str((localization or {}).get('room_name') or 'unknown room')
        candidates = self._candidate_descriptions_from_obs(obs or {})
        if not (localization or {}).get('localized') or room == 'unknown room' or not candidates:
            return 2, 'localization_or_candidate_uncertain'
        if confidence < float(self.cfg.get('topo_memory_level1_confidence', 0.75)):
            return 1, 'tentative_localization'
        return 0, 'healthy_high_confidence'

    def _memory_bias_action(self, goal: str, images: dict, target_memory: Dict[str, Any], localization: Dict[str, Any], candidate_count: int, obs: dict = None):
        if not bool(self.cfg.get('topo_memory_action_bias_enabled', True)):
            return None
        if not target_memory.get('found_memory') or (not localization.get('localized') and not target_memory.get('cross_scene_template')):
            return None
        if candidate_count <= 1:
            return None
        mode = str(self.cfg.get('topo_memory_bias_mode', 'deterministic')).lower()
        threshold = float(self.cfg.get('topo_memory_bias_confidence_threshold', 0.68))
        if mode == 'deterministic':
            candidate_descriptions = self._candidate_descriptions_from_obs(obs or {})
            result = compute_candidate_memory_bias(
                candidate_descriptions=candidate_descriptions,
                target_memory=target_memory,
                localization=localization,
                num_actions=candidate_count,
                min_confidence=threshold,
            )
            result['mode'] = 'deterministic'
            return result
        if mode != 'vlm_gate':
            logging.warning('Unknown topo_memory_bias_mode=%s; falling back to deterministic no override.', mode)
            return {'action': 0, 'confidence': 0.0, 'evidence': 'unknown bias mode', 'mode': mode}
        prompt = build_memory_bias_prompt(goal, target_memory, localization, candidate_count)
        prompt_images = [images['color_sensor']]
        if 'goal_image' in images:
            prompt_images.append(images['goal_image'])
        try:
            response = self._call_vlm_chat(self.ActionVLM, prompt_images, prompt, max_tokens=256)
            parsed = self._eval_response(response)
            action = int(parsed.get('action', 0))
            confidence = float(parsed.get('confidence', 0.0))
            if action != 0 and not (1 <= action <= candidate_count):
                action = 0
            return {
                'action': action,
                'confidence': max(0.0, min(1.0, confidence)),
                'evidence': str(parsed.get('evidence', '')),
                'prompt': prompt,
                'response': response,
                'mode': 'vlm_gate',
            }
        except Exception as exc:
            logging.error('TOPO_MEMORY_BIAS_FAILED %s', exc)
            return {'action': 0, 'confidence': 0.0, 'evidence': 'parse failure', 'error': str(exc), 'prompt': prompt, 'mode': 'vlm_gate'}

    def _global_memory_rescue_state(self):
        """Return failure evidence; healthy local trajectories keep the VLM action."""
        trace = list(getattr(self, 'topo_memory_trajectory', []) or [])
        positions = [x.get('position') for x in trace[-5:] if x.get('position') is not None]
        if len(positions) >= 4:
            try:
                cur = np.asarray(positions[-1], dtype=float)
                close = sum(float(np.linalg.norm(cur - np.asarray(x, dtype=float))) <= float(self.cfg.get('topo_memory_rescue_revisit_radius', 1.5)) for x in positions[-4:-1])
                if close >= 2:
                    return True, 'revisit_or_no_progress'
            except Exception:
                pass
        actions = [x.get('action') for x in trace[-4:] if x.get('action') is not None]
        if len(actions) == 4 and actions[0] == actions[2] and actions[1] == actions[3] and actions[0] != actions[1]:
            return True, 'action_oscillation'
        return False, 'healthy_local_trajectory'

    def _build_depth_local_occupancy(self, obs: dict):
        """Build a current-view, egocentric occupancy grid from depth only.

        The camera intrinsics and mounting height/pitch come from the public
        agent configuration.  No simulator pose, scene graph, or global map is
        read.  Unknown cells remain traversable: a single view cannot prove a
        space behind an occluder is blocked.
        """
        depth = obs.get('depth_sensor')
        if depth is None:
            return None
        try:
            depth = np.asarray(depth, dtype=np.float32)
            if depth.ndim == 3:
                depth = depth[..., 0]
            if depth.ndim != 2 or depth.size == 0:
                return None
            cell = float(self.cfg.get('local_metric_grid_cell_size', 0.10))
            max_range = float(self.cfg.get('local_metric_grid_range', 3.0))
            max_depth = float(self.cfg.get('local_metric_depth_max_range', 5.0))
            if cell <= 0.0 or max_range <= cell:
                return None
            half = int(np.ceil(max_range / cell))
            grid = np.zeros((half + 3, 2 * half + 1), dtype=bool)
            h, w = depth.shape
            fx = float(self.focal_length)
            fy = fx
            cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
            sensor_cfg = self.cfg.get('sensor_cfg') or {}
            camera_pitch = float(sensor_cfg.get('pitch', 0.0))
            camera_height = float(sensor_cfg.get('height', self.cfg.get('agent_height', 0.88)))
            min_h = float(self.cfg.get('local_metric_obstacle_min_height', 0.12))
            max_h = float(self.cfg.get('local_metric_obstacle_max_height', 1.40))
            stride = max(1, int(self.cfg.get('local_metric_depth_stride', 4)))
            inflate = max(0, int(np.ceil(float(self.cfg.get('local_metric_obstacle_inflation', 0.18)) / cell)))

            def to_cell(x, forward):
                return half - int(round(forward / cell)), half + int(round(x / cell))

            # Optical-depth point cloud -> horizontal local grid.  We mark only
            # points at body height as obstacles, avoiding floor/ceiling pixels.
            for v in range(0, h, stride):
                elevation = np.arctan2(cy - float(v), fy) + camera_pitch
                ce, se = np.cos(elevation), np.sin(elevation)
                for u in range(0, w, stride):
                    z = float(depth[v, u])
                    if not np.isfinite(z) or z <= 0.05 or z > max_depth:
                        continue
                    azimuth = np.arctan2(float(u) - cx, fx)
                    ray_range = z * np.sqrt(1.0 + ((float(u) - cx) / fx) ** 2 + ((float(v) - cy) / fy) ** 2)
                    forward = ray_range * ce * np.cos(azimuth)
                    x = ray_range * ce * np.sin(azimuth)
                    height = camera_height + ray_range * se
                    if forward <= 0.0 or forward > max_range or abs(x) > max_range:
                        continue
                    if min_h <= height <= max_h:
                        rr, cc = to_cell(x, forward)
                        r0, r1 = max(0, rr - inflate), min(grid.shape[0], rr + inflate + 1)
                        c0, c1 = max(0, cc - inflate), min(grid.shape[1], cc + inflate + 1)
                        grid[r0:r1, c0:c1] = True
            # The agent footprint itself is always free.
            grid[max(0, half - 1):min(grid.shape[0], half + 2), max(0, half - 1):min(grid.shape[1], half + 2)] = False
            return {'blocked': grid, 'cell': cell, 'half': half, 'to_cell': to_cell}
        except Exception as exc:
            logging.warning('LOCAL_DEPTH_GRID_FAILED %s', exc)
            return None

    @staticmethod
    def _gray_ssim_like(previous, current):
        """Small dependency-free global SSIM approximation for two gray frames."""
        previous = previous.astype(np.float32)
        current = current.astype(np.float32)
        mx, my = float(previous.mean()), float(current.mean())
        vx, vy = float(previous.var()), float(current.var())
        cov = float(((previous - mx) * (current - my)).mean())
        c1, c2 = 6.5025, 58.5225
        return ((2 * mx * my + c1) * (2 * cov + c2)) / max((mx * mx + my * my + c1) * (vx + vy + c2), 1e-6)

    def _update_visual_motion_consistency(self, obs: dict):
        """Detect commanded forward motions that produce almost no visual change.

        Uses only adjacent RGB/depth observations and the agent's own previous
        action.  It deliberately does not read collision events, poses, maps,
        or any simulator-only state.
        """
        result = {'checked': False, 'stuck': False, 'streak': int(self.topo_memory_visual_stuck_streak)}
        if not bool(self.cfg.get('visual_motion_rescue_enabled', False)):
            self.topo_memory_visual_motion = result
            return result
        rgb = obs.get('color_sensor')
        depth = obs.get('depth_sensor')
        motion = self.topo_memory_last_issued_motion
        if rgb is None or depth is None or not motion or self.topo_memory_prev_rgb is None or self.topo_memory_prev_depth is None:
            self.topo_memory_prev_rgb = None if rgb is None else np.asarray(rgb).copy()
            self.topo_memory_prev_depth = None if depth is None else np.asarray(depth).copy()
            self.topo_memory_visual_motion = result
            return result
        try:
            radius, theta = float(motion['radius']), float(motion['theta'])
            min_radius = float(self.cfg.get('visual_motion_min_forward_radius', 0.75))
            max_turn = float(self.cfg.get('visual_motion_max_turn', 0.18 * np.pi))
            if radius < min_radius or abs(theta) > max_turn:
                self.topo_memory_visual_stuck_streak = 0
                result.update({'reason': 'not_near_forward_motion', 'streak': 0})
            else:
                prev_rgb = np.asarray(self.topo_memory_prev_rgb)
                curr_rgb = np.asarray(rgb)
                if prev_rgb.ndim == 3:
                    prev_gray = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY)
                    curr_gray = cv2.cvtColor(curr_rgb, cv2.COLOR_RGB2GRAY)
                else:
                    prev_gray, curr_gray = prev_rgb, curr_rgb
                size = (160, 120)
                prev_gray = cv2.resize(prev_gray, size, interpolation=cv2.INTER_AREA)
                curr_gray = cv2.resize(curr_gray, size, interpolation=cv2.INTER_AREA)
                flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 2, 15, 2, 5, 1.2, 0)
                median_flow = float(np.median(np.linalg.norm(flow, axis=2)))
                ssim_like = float(self._gray_ssim_like(prev_gray, curr_gray))
                prev_depth = np.asarray(self.topo_memory_prev_depth, dtype=np.float32)
                curr_depth = np.asarray(depth, dtype=np.float32)
                if prev_depth.ndim == 3:
                    prev_depth = prev_depth[..., 0]
                if curr_depth.ndim == 3:
                    curr_depth = curr_depth[..., 0]
                if prev_depth.shape != curr_depth.shape:
                    prev_depth = cv2.resize(prev_depth, (curr_depth.shape[1], curr_depth.shape[0]), interpolation=cv2.INTER_NEAREST)
                valid = np.isfinite(prev_depth) & np.isfinite(curr_depth) & (prev_depth > 0.05) & (curr_depth > 0.05)
                median_depth_delta = float(np.median(np.abs(prev_depth[valid] - curr_depth[valid]))) if int(valid.sum()) > 100 else float('inf')
                votes = int(median_flow < float(self.cfg.get('visual_motion_flow_threshold_px', 1.0)))
                votes += int(ssim_like > float(self.cfg.get('visual_motion_ssim_threshold', 0.985)))
                votes += int(median_depth_delta < float(self.cfg.get('visual_motion_depth_delta_threshold', 0.03)))
                stuck = votes >= int(self.cfg.get('visual_motion_required_votes', 2))
                self.topo_memory_visual_stuck_streak = self.topo_memory_visual_stuck_streak + 1 if stuck else 0
                result.update({'checked': True, 'stuck': bool(stuck), 'streak': int(self.topo_memory_visual_stuck_streak), 'votes': votes, 'median_flow': round(median_flow, 4), 'ssim_like': round(ssim_like, 5), 'median_depth_delta': round(median_depth_delta, 4) if np.isfinite(median_depth_delta) else None})
        except Exception as exc:
            self.topo_memory_visual_stuck_streak = 0
            result.update({'error': str(exc), 'streak': 0})
        self.topo_memory_prev_rgb = np.asarray(rgb).copy()
        self.topo_memory_prev_depth = np.asarray(depth).copy()
        self.topo_memory_visual_motion = result
        return result

    def _rescue_alternative_diverse(self, candidates, current_action: int, alternative_action: int):
        try:
            actions = list(candidates or [])
            current_action, alternative_action = int(current_action), int(alternative_action)
            if not (1 <= current_action <= len(actions) and 1 <= alternative_action <= len(actions)):
                return False
            delta = abs(float(actions[current_action - 1][1]) - float(actions[alternative_action - 1][1]))
            delta = min(delta, abs(2 * np.pi - delta))
            return bool(delta >= float(self.cfg.get('visual_rescue_min_turn_separation', 0.25 * np.pi)))
        except Exception:
            return False

    def _observable_strong_failure_state(self):
        """Failure evidence from issued actions and self-built odometry only.

        This deliberately excludes simulator pose/map feedback.  A single
        uncertain step is never enough to override a VLM action.
        """
        visual_needed = int(self.cfg.get('visual_motion_stuck_streak', 2))
        if int(getattr(self, 'topo_memory_visual_stuck_streak', 0)) >= visual_needed:
            return True, 'visual_no_progress_streak'
        min_steps = int(self.cfg.get('observable_rescue_min_steps', 6))
        if int(self.step_ndx) < min_steps:
            return False, 'too_early'
        trace = list(getattr(self, 'topo_memory_trajectory', []) or [])
        positions = []
        for item in trace[-7:]:
            pos = item.get('position')
            if isinstance(pos, (list, tuple)) and len(pos) >= 3:
                positions.append(np.asarray([pos[0], pos[2]], dtype=float))
        radius = float(self.cfg.get('observable_rescue_revisit_radius', 0.9))
        if len(positions) >= 5:
            current = positions[-1]
            # Do not count the immediately preceding point: adjacent positions
            # naturally lie close on any healthy short motion.
            close = sum(float(np.linalg.norm(current - old)) <= radius for old in positions[:-2])
            if close >= 2:
                return True, 'repeated_local_revisit'
        actions = [item.get('action') for item in trace[-5:] if item.get('action') is not None]
        if len(actions) >= 4:
            recent = actions[-4:]
            if recent[0] == recent[2] and recent[1] == recent[3] and recent[0] != recent[1]:
                return True, 'action_abab_oscillation'
        return False, 'no_strong_observable_failure'

    def _depth_action_reachable(self, obs: dict, candidates, action_number: int):
        """Reachability of a selected candidate from current depth only."""
        try:
            actions = list(candidates or [])
            action_number = int(action_number)
            if not (1 <= action_number <= len(actions)):
                return False
            grid_info = self._build_depth_local_occupancy(obs)
            if grid_info is None:
                return True  # fail closed: preserve the VLM action
            radius, theta = [float(v) for v in actions[action_number - 1]]
            half = grid_info['half']
            goal = grid_info['to_cell'](radius * np.sin(theta), radius * np.cos(theta))
            return bool(np.isfinite(self._local_grid_astar(grid_info['blocked'], (half, half), goal)))
        except Exception as exc:
            logging.warning('LOCAL_DEPTH_REACHABILITY_FAILED %s', exc)
            return True

    @staticmethod
    def _local_grid_astar(blocked, start, goal):
        """Eight-connected A* on the current depth grid; returns inf if blocked."""
        rows, cols = blocked.shape
        if not (0 <= start[0] < rows and 0 <= start[1] < cols and 0 <= goal[0] < rows and 0 <= goal[1] < cols):
            return float('inf')
        if blocked[goal]:
            return float('inf')
        queue = [(0.0, 0.0, start)]
        best = {start: 0.0}
        offsets = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414))
        while queue:
            _, cost, node = heapq.heappop(queue)
            if cost != best.get(node):
                continue
            if node == goal:
                return cost
            for dr, dc, edge_cost in offsets:
                nxt = (node[0] + dr, node[1] + dc)
                if not (0 <= nxt[0] < rows and 0 <= nxt[1] < cols) or blocked[nxt]:
                    continue
                new_cost = cost + edge_cost
                if new_cost < best.get(nxt, float('inf')):
                    heuristic = float(np.hypot(goal[0] - nxt[0], goal[1] - nxt[1]))
                    best[nxt] = new_cost
                    heapq.heappush(queue, (new_cost + heuristic, new_cost, nxt))
        return float('inf')

    def _local_metric_rerank(self, obs: dict, a_final, step_metadata: dict, logging_data: dict):
        """Conservative depth-grid reranker for clearly inefficient local exits."""
        if not bool(self.cfg.get('local_metric_rerank_enabled', False)):
            return step_metadata, logging_data
        original = int(step_metadata.get('action_number', 0))
        actions = list(a_final or [])
        if original <= 0 or original > len(actions):
            return step_metadata, logging_data
        grid_info = self._build_depth_local_occupancy(obs)
        if grid_info is None:
            return step_metadata, logging_data
        try:
            blocked, cell, half = grid_info['blocked'], grid_info['cell'], grid_info['half']
            start = (half, half)
            recent = [np.asarray([x.get('position')[0], x.get('position')[2]], dtype=float) for x in self.topo_memory_trajectory[-6:] if x.get('position') is not None]
            path_costs, clearances = {}, {}
            for idx, action in enumerate(actions, start=1):
                radius, theta = float(action[0]), float(action[1])
                # Candidate polar action is expressed in the current camera/agent frame.
                goal = grid_info['to_cell'](radius * np.sin(theta), radius * np.cos(theta))
                path_costs[idx] = self._local_grid_astar(blocked, start, goal) * cell
                endpoint = self._local_odom_endpoint(action)
                clearances[idx] = min((float(np.linalg.norm(endpoint - old)) for old in recent), default=float('inf'))
            feasible = [idx for idx, cost in path_costs.items() if np.isfinite(cost)]
            if not feasible or not np.isfinite(path_costs.get(original, float('inf'))):
                best = min(feasible, key=lambda idx: path_costs[idx]) if feasible else None
                reason = 'original_unreachable'
            else:
                best = min(feasible, key=lambda idx: path_costs[idx])
                reason = 'shorter_depth_path'
            if best is None or best == original:
                return step_metadata, logging_data
            margin = float(self.cfg.get('local_metric_path_cost_margin', 0.35))
            revisit = float(self.cfg.get('local_metric_rerank_revisit_radius', 1.5))
            original_bad = not np.isfinite(path_costs[original])
            shorter = path_costs[original] >= path_costs[best] + margin
            revisiting = clearances.get(original, float('inf')) <= revisit
            # A shorter local detour alone must not overrule a goal-directed VLM
            # action; require both geometric saving and local revisit evidence.
            if original_bad or (shorter and revisiting):
                step_metadata['action_number'] = best
                step_metadata['local_metric_reranked'] = 1
                logging_data['LOCAL_DEPTH_ASTAR_RERANK'] = str({
                    'from_action': original, 'to_action': best, 'reason': reason,
                    'from_cost': round(float(path_costs[original]), 3) if np.isfinite(path_costs[original]) else 'inf',
                    'to_cost': round(float(path_costs[best]), 3),
                    'from_clearance': round(float(clearances.get(original, float('inf'))), 3),
                    'grid_shape': tuple(int(v) for v in blocked.shape),
                })
        except Exception as exc:
            logging_data['LOCAL_DEPTH_ASTAR_RERANK_FAILED'] = str(exc)
        return step_metadata, logging_data

    def _apply_memory_bias(self, step_metadata: dict, logging_data: dict, memory_bias: Optional[Dict[str, Any]], goal_direct: bool, obs: dict = None):
        if goal_direct or not memory_bias:
            return step_metadata, logging_data
        action = int(memory_bias.get('action') or 0)
        confidence = float(memory_bias.get('confidence') or 0.0)
        threshold = float(self.cfg.get('topo_memory_bias_confidence_threshold', 0.68))
        if action <= 0 or confidence < threshold:
            return step_metadata, logging_data
        old_action = int(step_metadata.get('action_number', 0))
        # Mixed all-scenes memory is rescue-only. Templates have their own
        # local alignment and are not subject to this legacy-graph gate.
        if not memory_bias.get('cross_scene_template'):
            rescue, reason = self._global_memory_rescue_state()
            scores = memory_bias.get('scores') or {}
            candidate_score = float((scores.get(action) or {}).get('score', 0.0))
            original_score = float((scores.get(old_action) or {}).get('score', 0.0))
            margin = float(self.cfg.get('topo_memory_rescue_score_margin', 0.15))
            min_confidence = float(self.cfg.get('topo_memory_rescue_min_confidence', 0.78))
            if not rescue or confidence < min_confidence or candidate_score < original_score + margin:
                logging_data['SCENE_TOPO_MEMORY_PROTECTED'] = str({'reason': reason, 'candidate_score': candidate_score, 'original_score': original_score, 'confidence': confidence})
                return step_metadata, logging_data
        if old_action != action:
            step_metadata['action_number'] = action
            step_metadata['scene_topo_memory_guided'] = 1
            logging_data['SCENE_TOPO_MEMORY_OVERRIDE'] = str({
                'from_action': old_action,
                'to_action': action,
                'confidence': round(confidence, 3),
                'evidence': memory_bias.get('evidence', ''),
            })
        return step_metadata, logging_data

    def _choose_action(self, obs: dict):
        agent_state = obs['agent_state']
        goal = str(obs.get('goal', '') or '')

        a_final, images, step_metadata, a_goal, candidate_images = self._run_threads(obs, [obs['color_sensor']], goal)

        goal_number = None
        location_response = None
        goal_image = candidate_images['color_sensor'].copy()
        if a_goal is not None:
            goal_number, location_response = self._goal_module(goal_image, a_goal, goal)
            images['goal_image'] = goal_image
            valid_goal_numbers = set(a_goal.values()) if hasattr(a_goal, 'values') else set()
            if goal_number is not None and goal_number != 0 and goal_number in valid_goal_numbers:
                goal_position, self.goal_mask = self._get_goal_position(a_goal, goal_number, agent_state)
                self.goal_position.append(goal_position)
            elif goal_number is not None and goal_number != 0:
                location_response = '%s\n[SceneTopoMemory fallback] invalid goal action: %s' % (location_response, goal_number)
                goal_number = 0

        update_result, target_memory, memory_context = self._update_memory_from_current_step(obs, goal, goal_number, a_goal, location_response)
        localization = update_result.get('localization', {}) if update_result else {}
        memory_bias = self._memory_bias_action(goal, images, target_memory, localization, len(a_final), obs=obs)

        step_metadata['object'] = goal
        step_metadata['scene_topo_memory_room_id'] = update_result.get('current_room_id') if update_result else None
        step_metadata['scene_topo_memory_localized'] = bool(localization.get('localized'))
        step_metadata['scene_topo_memory_confidence'] = float(localization.get('confidence') or 0.0)
        step_metadata['scene_topo_memory_target_found'] = bool(target_memory.get('found_memory')) if target_memory else False

        goal_direct = False
        if step_metadata['called_stopping']:
            step_metadata['action_number'] = -1
            agent_action = PolarAction.stop
            logging_data = {}
        else:
            if a_goal is not None and goal_number is not None and goal_number != 0:
                logging_data = {}
                logging_data['ACTION_NUMBER'] = int(goal_number)
                step_metadata['action_number'] = goal_number
                a_final = a_goal
                goal_direct = True
            else:
                step_metadata, logging_data, _ = self._prompting(
                    goal,
                    a_final,
                    images,
                    step_metadata,
                    obs.get('subtask', '{}'),
                    memory_context=memory_context,
                )
                step_metadata, logging_data = self._apply_memory_bias(step_metadata, logging_data, memory_bias, goal_direct=False, obs=obs)
                step_metadata, logging_data = self._local_metric_rerank(obs, a_final, step_metadata, logging_data)
            agent_action = self._action_number_to_polar(step_metadata['action_number'], list(a_final))

        if self.topo_memory_last_step_info.get('semantic_perception'):
            logging_data['SCENE_TOPO_MEMORY_PERCEPTION'] = str(self.topo_memory_last_step_info.get('semantic_perception'))
        if self.topo_memory_last_step_info.get('visual_motion'):
            logging_data['VISUAL_MOTION_CONSISTENCY'] = str(self.topo_memory_last_step_info.get('visual_motion'))
        logging_data['SCENE_TOPO_MEMORY_UPDATE'] = str(update_result)
        logging_data['SCENE_TOPO_MEMORY_RETRIEVAL'] = str(target_memory)
        logging_data['SCENE_TOPO_MEMORY_CONTEXT'] = memory_context
        logging_data['SCENE_TOPO_MEMORY_GUIDANCE_LEVEL'] = str({'level': target_memory.get('guidance_level'), 'reason': target_memory.get('guidance_reason')})
        if step_metadata.get('stop_confirmation') is not None:
            logging_data['STOP_CONFIRMATION'] = str(step_metadata.get('stop_confirmation'))
        if memory_bias:
            logging_data['SCENE_TOPO_MEMORY_BIAS'] = str({k: v for k, v in memory_bias.items() if k not in ['prompt']})
            logging_data['SCENE_TOPO_MEMORY_BIAS_PROMPT'] = memory_bias.get('prompt', '')
        if a_goal is not None:
            logging_data['LOCATOR_RESPONSE'] = location_response

        self.topo_memory_last_action = step_metadata.get('action_number')
        self._record_local_metric_motion(self.topo_memory_last_action, a_final)
        if self.topo_memory_trajectory:
            self.topo_memory_trajectory[-1]['action'] = self.topo_memory_last_action
        metadata = {
            'step_metadata': step_metadata,
            'logging_data': logging_data,
            'a_final': a_final,
            'images': images,
            'step': self.step_ndx,
        }
        return agent_action, metadata

    def evolve(self, feedback: str, spl: float = 0.0, agent_state=None):
        if not self.topo_memory_enabled or self.topo_memory is None:
            return
        feedback_text = str(feedback).lower()
        success = 'success' in feedback_text and not any(k in feedback_text for k in ['fail', 'failure', 'timeout', 'max_steps', 'stuck'])
        final = self.topo_memory_trajectory[-1] if self.topo_memory_trajectory else {}
        trajectory_info = {
            'episode_id': self.topo_memory_episode_id,
            'final_step': final.get('step_id', self.step_ndx),
            'final_room_id': final.get('room_id'),
            'current_room_id': final.get('room_id'),
            'position': final.get('position'),
            'visual_summary': final.get('visual_summary', ''),
            'trajectory_hint': 'Episode ended with outcome=%s, SPL=%.3f.' % ('success' if success else 'failure', float(spl or 0.0)),
            'room_trajectory': [item.get('room_id') for item in self.topo_memory_trajectory if item.get('room_id')],
            'raw_room_labels': [item.get('raw_room_label') for item in self.topo_memory_trajectory if item.get('room_id')],
        }
        try:
            if success:
                final_room_id = self.topo_memory.update_after_success(
                    self.topo_memory_last_goal, self.topo_memory_last_observation, trajectory_info
                )
                self._topo_memory_route_audit_event(
                    self.topo_memory_last_goal, final_room_id, trajectory_info
                )
            else:
                self.topo_memory.update_after_failure(self.topo_memory_last_goal, trajectory_info)
            if bool(self.cfg.get('topo_memory_save_every_episode', True)):
                self.topo_memory.save_memory()
            rooms = self.topo_memory.memory.get('rooms', {})
            object_count = sum(len((room or {}).get('objects') or {}) for room in rooms.values())
            success_record_count = sum(
                len((obj or {}).get('success_records') or [])
                for room in rooms.values() for obj in ((room or {}).get('objects') or {}).values()
            )
            try:
                memory_bytes = os.path.getsize(self.topo_memory.memory_path)
            except OSError:
                memory_bytes = None
            self._append_topo_memory_audit_event('episode_overhead', {
                'event_type': 'episode_overhead',
                'success': bool(success),
                'spl': float(spl or 0.0),
                'episode_steps': int(final.get('step_id', self.step_ndx)) + 1,
                'memory_update_ms_total': round(self.topo_memory_audit_update_ms, 6),
                'retrieval_ms_total': round(self.topo_memory_audit_retrieval_ms, 6),
                'retrieval_calls': int(self.topo_memory_audit_retrieval_calls),
                'raw_match_ms_total': round(self.topo_memory_audit_raw_match_ms, 6),
                'canonical_match_ms_total': round(self.topo_memory_audit_canonical_match_ms, 6),
                'success_route_candidates_total': int(self.topo_memory_audit_match_candidate_count),
                'memory_bytes_after_episode': memory_bytes,
                'semantic_node_count': len(rooms),
                'association_edge_count': len(self.topo_memory.memory.get('room_edges', {}) or {}),
                'object_record_count': object_count,
                'success_record_count': success_record_count,
                'memory_context_chars_total': int(self.topo_memory_audit_context_chars),
                'vlm_calls_total': int(self.topo_memory_audit_vlm_calls),
                'vlm_calls_per_step': round(
                    float(self.topo_memory_audit_vlm_calls) / max(1, int(final.get('step_id', self.step_ndx)) + 1), 6
                ),
                'token_overhead_available': False,
            })
            logging.info(
                'SCENE_TOPO_MEMORY_EPISODE_END outcome=%s final_room=%s path=%s',
                'success' if success else 'failure',
                trajectory_info.get('final_room_id'),
                self.topo_memory.memory_path,
            )
        except Exception as exc:
            logging.error('SCENE_TOPO_MEMORY_EVOLVE_FAILED %s', exc)
