"""Flat visual-semantic memory control for H-VTM ablations.

The control keeps the same online observations and object records as H-VTM,
but writes them into one evidence pool.  It intentionally creates no room
transitions, topology, room ownership, remote-evidence partition, or route
prior.
"""

from .scene_topo_memory import SceneTopoMemoryManager, normalize_object_name


class FlatMemoryManager(SceneTopoMemoryManager):
    """Single-pool memory used only by the flat-memory ablation."""

    _FLAT_ROOM_KEY = '__flat_visual_semantic_pool__'

    def _get_flat_room(self, episode_id=None):
        rooms = self.memory.setdefault('rooms', {})
        room = rooms.get(self._FLAT_ROOM_KEY)
        if room is None:
            room = {
                'room_id': self._FLAT_ROOM_KEY,
                'room_name': 'flat visual semantic memory',
                'room_aliases': ['flat visual semantic memory'],
                'confidence': 1.0,
                'confirmed': True,
                'tentative': False,
                'visit_count': 0,
                'first_seen_episode': episode_id,
                'last_seen_episode': episode_id,
                'objects': {},
                'visible_remote_objects': {},
                'observations': [],
            }
            rooms[self._FLAT_ROOM_KEY] = room
        return room

    def update_from_observation(self, observation, vlm_description, step_info):
        obs_info = self._observation_from_inputs(observation, vlm_description, step_info)
        room = self._get_flat_room(obs_info.get('episode_id'))
        room['visit_count'] = int(room.get('visit_count', 0)) + 1
        room['last_seen_episode'] = obs_info.get('episode_id')
        record = {
            'episode_id': obs_info.get('episode_id'),
            'step_id': obs_info.get('step_id'),
            'visual_summary': obs_info.get('visual_summary'),
            'visible_objects': list(obs_info.get('visible_objects') or []),
            'position': obs_info.get('position'),
            'rotation': obs_info.get('rotation'),
        }
        observations = room.setdefault('observations', [])
        if not observations or observations[-1].get('episode_id') != record['episode_id'] or observations[-1].get('step_id') != record['step_id']:
            observations.append(record)
            del observations[:-self.max_observations_per_room]
        for raw_object in obs_info.get('visible_objects') or []:
            obj = normalize_object_name(raw_object, context=obs_info.get('visual_summary', ''))
            if obj:
                self._update_object(room, obj, obs_info, success=False)
        self.memory['updated_at'] = self.memory.get('updated_at')
        return {
            'current_room_id': self._FLAT_ROOM_KEY,
            'created_room': False,
            'localization': {
                'localized': True,
                'tentative': False,
                'status': 'flat_memory',
                'room_id': self._FLAT_ROOM_KEY,
                'room_name': room['room_name'],
                'confidence': 1.0,
                'reason': 'flat_visual_semantic_control',
            },
            'visible_objects': obs_info.get('visible_objects') or [],
            'room_name': room['room_name'],
        }

    def update_after_success(self, target_object, final_observation, trajectory_info):
        info = dict(trajectory_info or {})
        info['final_room_id'] = self._FLAT_ROOM_KEY
        info['current_room_id'] = self._FLAT_ROOM_KEY
        info['room_trajectory'] = [self._FLAT_ROOM_KEY]
        self._get_flat_room(info.get('episode_id'))
        return super().update_after_success(target_object, final_observation, info)
