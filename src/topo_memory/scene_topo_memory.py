import json
import logging
import math
import os
import re
import tempfile
import time
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


OBJECT_ALIASES = {
    'tv': 'tv screen',
    'television': 'tv screen',
    'tv monitor': 'tv screen',
    'monitor screen': 'tv screen',
    'screen': 'tv screen',
    'potted plant': 'plant',
    'houseplant': 'plant',
    'green plant': 'plant',
    'couch': 'sofa',
}

ROOM_ALIASES = {
    'toilet': 'bathroom',
    'toilet room': 'bathroom',
    'restroom': 'bathroom',
    'washroom': 'bathroom',
    'bath room': 'bathroom',
    'livingroom': 'living room',
    'lounge': 'living room',
    'sitting room': 'living room',
    'bed room': 'bedroom',
    'sleeping room': 'bedroom',
    'hall': 'hallway',
}

ROOM_KEYWORDS = [
    'bedroom', 'kitchen', 'living room', 'bathroom', 'restroom', 'washroom',
    'corridor', 'hallway', 'hall', 'dining room', 'office', 'storage room',
    'laundry room', 'media room', 'entryway', 'closet', 'unknown room',
]

OBJECT_KEYWORDS = [
    'chair', 'toilet', 'sofa', 'couch', 'bed', 'plant', 'potted plant',
    'tv screen', 'television', 'tv monitor', 'table', 'sink', 'cabinet',
    'door', 'doorway', 'refrigerator', 'stove', 'wardrobe', 'picture',
    'desk', 'shelf', 'bathtub', 'shower', 'counter', 'window',
]

TARGET_ROOM_PRIORS = {
    'chair': ['dining room', 'office', 'bedroom', 'living room'],
    'toilet': ['bathroom', 'restroom', 'washroom'],
    'sofa': ['living room', 'lounge'],
    'bed': ['bedroom'],
    'plant': ['living room', 'hallway', 'bedroom', 'office'],
    'tv screen': ['living room', 'bedroom', 'media room'],
}

STOPWORDS = set([
    'the', 'and', 'with', 'that', 'this', 'there', 'from', 'into', 'room',
    'area', 'near', 'left', 'right', 'front', 'back', 'visible', 'looks',
    'like', 'toward', 'towards', 'move', 'go', 'search', 'inside', 'target',
])


def _now() -> str:
    return datetime.utcnow().isoformat(timespec='seconds') + 'Z'


def _norm_text(value: Any) -> str:
    text = str(value or '').lower().replace('_', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def normalize_object_name(name: Any, context: str = '') -> str:
    text = _norm_text(name)
    if not text:
        return ''
    if text in OBJECT_ALIASES:
        return OBJECT_ALIASES[text]
    if text == 'seat':
        ctx = _norm_text(context)
        if any(k in ctx for k in ['chair', 'backrest', 'dining', 'office']):
            return 'chair'
    return text


def normalize_room_name(name: Any) -> str:
    text = _norm_text(name)
    if not text or text in ['unknown', 'uncertain', 'none', 'null', 'n/a']:
        return 'unknown room'
    if text in ROOM_ALIASES:
        normalized = ROOM_ALIASES[text]
        if text != normalized and text in ['toilet', 'toilet room', 'restroom', 'washroom', 'bath room']:
            logging.info('TOPO_MEMORY_ROOM_NORMALIZED %s -> %s', text, normalized)
        return normalized
    return text


def likely_rooms_for_object(obj: Any) -> List[str]:
    return [normalize_room_name(x) for x in TARGET_ROOM_PRIORS.get(normalize_object_name(obj), [])]


def _compact_summary(text: Any, max_len: int = 360) -> str:
    text = re.sub(r'\s+', ' ', str(text or '')).strip()
    if len(text) <= max_len:
        return text
    return text[:max_len - 3].rstrip() + '...'


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _safe_pose(value: Any):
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


def extract_room_name(text: Any) -> str:
    s = _norm_text(text)
    for key in ROOM_KEYWORDS:
        if key in s:
            return normalize_room_name(key)
    if 'toilet' in s and any(k in s for k in ['room', 'restroom', 'washroom', 'bathroom']):
        return 'bathroom'
    return 'unknown room'


def extract_visible_objects(text: Any) -> List[str]:
    s = _norm_text(text)
    objects = []
    for key in OBJECT_KEYWORDS:
        if key in s:
            obj = normalize_object_name(key, context=s)
            if obj and obj not in objects:
                objects.append(obj)
    return objects


def _keywords(text: Any) -> set:
    words = re.findall(r'[a-z][a-z0-9]+', _norm_text(text))
    return set(w for w in words if len(w) > 2 and w not in STOPWORDS)


class SceneTopoMemoryManager:
    def __init__(
        self,
        scene_id: str,
        memory_dir: str,
        run_name: str = None,
        localization_threshold: float = 0.60,
        tentative_threshold: float = 0.45,
        max_observations_per_room: int = 20,
        max_viewpoints_per_object: int = 10,
        create_room_threshold: float = 0.70,
        create_room_min_observations: int = 2,
        reset_memory: bool = False,
    ):
        self.scene_id = str(scene_id or 'unknown_scene')
        self.memory_dir = memory_dir
        self.run_name = run_name
        self.localization_threshold = float(localization_threshold)
        self.tentative_threshold = float(tentative_threshold)
        self.max_observations_per_room = int(max_observations_per_room)
        self.max_viewpoints_per_object = int(max_viewpoints_per_object)
        self.create_room_threshold = float(create_room_threshold)
        self.create_room_min_observations = int(create_room_min_observations)
        self.memory_path = os.path.join(memory_dir, self._safe_scene_id(self.scene_id) + '.json')
        self.memory = None
        if reset_memory and os.path.exists(self.memory_path):
            os.remove(self.memory_path)
        self.load_or_create_memory()

    @staticmethod
    def _safe_scene_id(scene_id: str) -> str:
        return ''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in str(scene_id))

    def _empty_memory(self) -> Dict[str, Any]:
        now = _now()
        return {
            'version': 1,
            'scene_id': self.scene_id,
            'created_at': now,
            'updated_at': now,
            'rooms': {},
            'room_edges': {},
            'tentative_rooms': {},
            'episode_history': [],
        }

    def load_or_create_memory(self):
        os.makedirs(self.memory_dir, exist_ok=True)
        if os.path.exists(self.memory_path):
            try:
                with open(self.memory_path, 'r', encoding='utf-8') as f:
                    self.memory = json.load(f)
                self.memory.setdefault('rooms', {})
                self.memory.setdefault('room_edges', {})
                self.memory.setdefault('episode_history', [])
                self.memory.setdefault('tentative_rooms', {})
                logging.info('TOPO_MEMORY_LOAD path=%s rooms=%d edges=%d', self.memory_path, len(self.memory['rooms']), len(self.memory['room_edges']))
                return self.memory
            except Exception as exc:
                logging.error('TOPO_MEMORY_LOAD_FAILED path=%s error=%s', self.memory_path, exc)
        self.memory = self._empty_memory()
        logging.info('TOPO_MEMORY_CREATE scene_id=%s path=%s', self.scene_id, self.memory_path)
        return self.memory

    def save_memory(self):
        if self.memory is None:
            return
        os.makedirs(self.memory_dir, exist_ok=True)
        self.memory['updated_at'] = _now()
        fd, tmp_path = tempfile.mkstemp(prefix='.tmp_', suffix='.json', dir=self.memory_dir)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(self.memory, f, indent=2, ensure_ascii=False, sort_keys=True, default=str)
                f.write('\n')
            os.replace(tmp_path, self.memory_path)
            logging.info('TOPO_MEMORY_SAVE path=%s rooms=%d edges=%d', self.memory_path, len(self.memory.get('rooms', {})), len(self.memory.get('room_edges', {})))
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def room_count(self) -> int:
        return len(self.memory.get('rooms', {}))

    def edge_count(self) -> int:
        return len(self.memory.get('room_edges', {}))

    def _next_room_id(self) -> str:
        nums = []
        for rid in self.memory.get('rooms', {}):
            m = re.search(r'(\d+)$', rid)
            if m:
                nums.append(int(m.group(1)))
        return 'room_%03d' % ((max(nums) if nums else 0) + 1)

    def _make_room(self, room_name: str, episode_id=None) -> Dict[str, Any]:
        room_name = normalize_room_name(room_name)
        room_id = self._next_room_id()
        aliases = [room_name]
        if room_name == 'bathroom':
            aliases += ['restroom', 'washroom']
        elif room_name == 'living room':
            aliases += ['lounge', 'sitting room']
        elif room_name == 'bedroom':
            aliases += ['sleeping room']
        room = {
            'room_id': room_id,
            'room_name': room_name,
            'aliases': sorted(set(aliases)),
            'confidence': 0.55 if room_name != 'unknown room' else 0.25,
            'visit_count': 0,
            'first_seen_episode': episode_id,
            'last_seen_episode': episode_id,
            'observations': [],
            'objects': {},
        }
        self.memory['rooms'][room_id] = room
        logging.info('TOPO_MEMORY_ROOM_CREATE room_id=%s room_name=%s reason=new_semantic_room', room_id, room_name)
        return room

    def _observation_from_inputs(self, observation: Any, vlm_description: Any, step_info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        step_info = step_info or {}
        desc_parts = []
        for item in [vlm_description, step_info.get('visual_summary'), step_info.get('subtask'), step_info.get('location_response')]:
            if item:
                desc_parts.append(str(item))
        visual_summary = _compact_summary(' '.join(desc_parts))
        room_name = normalize_room_name(step_info.get('room_name') or extract_room_name(visual_summary))
        visible = []
        for item in _as_list(step_info.get('visible_objects')):
            obj = normalize_object_name(item, context=visual_summary)
            if obj and obj not in visible:
                visible.append(obj)
        for obj in extract_visible_objects(visual_summary):
            if obj and obj not in visible:
                visible.append(obj)
        if step_info.get('goal_visible'):
            obj = normalize_object_name(step_info.get('target_object'), context=visual_summary)
            if obj and obj not in visible:
                visible.append(obj)
        if room_name == 'bathroom' and 'toilet' in visible:
            logging.info('TOPO_MEMORY_TOILET_OBJECT_UNDER_BATHROOM')
        return {
            'room_name': room_name,
            'visible_objects': visible,
            'visual_summary': visual_summary,
            'episode_id': step_info.get('episode_id'),
            'step_id': step_info.get('step_id'),
            'position': _safe_pose(step_info.get('position')),
            'rotation': _safe_pose(step_info.get('rotation')),
            'prev_room_id': step_info.get('prev_room_id'),
            'last_action': step_info.get('last_action'),
            'target_object': normalize_object_name(step_info.get('target_object'), context=visual_summary),
        }

    def _score_room(self, room: Dict[str, Any], obs_info: Dict[str, Any], prev_room_id: Optional[str] = None) -> Tuple[float, Dict[str, float], str]:
        current_room = obs_info.get('room_name') or 'unknown room'
        room_name = room.get('room_name', 'unknown room')
        aliases = set(room.get('aliases', []))
        if current_room == room_name and current_room != 'unknown room':
            room_name_score = 1.0
        elif current_room in aliases and current_room != 'unknown room':
            room_name_score = 0.7
        else:
            room_name_score = 0.0

        current_objects = set(obs_info.get('visible_objects') or [])
        memory_objects = set(room.get('objects', {}).keys())
        if current_objects or memory_objects:
            union = current_objects | memory_objects
            object_overlap = len(current_objects & memory_objects) / float(len(union)) if union else 0.0
        else:
            object_overlap = 0.0

        current_kw = _keywords(obs_info.get('visual_summary', '')) | current_objects
        memory_text = ' '.join([room_name] + list(memory_objects) + [o.get('visual_summary', '') for o in room.get('observations', [])[-5:]])
        memory_kw = _keywords(memory_text)
        if current_kw or memory_kw:
            description_score = len(current_kw & memory_kw) / float(len(current_kw | memory_kw))
        else:
            description_score = 0.0

        base_score = 0.45 * room_name_score + 0.35 * object_overlap + 0.20 * description_score
        topology_bonus = 0.0
        if prev_room_id:
            if prev_room_id == room.get('room_id'):
                topology_bonus += 0.05
            elif room.get('room_id') in self.get_neighbor_rooms(prev_room_id):
                topology_bonus += 0.10
            elif base_score < 0.55:
                topology_bonus -= 0.05
        final_score = max(0.0, min(1.0, base_score + topology_bonus))
        parts = []
        if room_name_score:
            parts.append('room_name_match')
        if object_overlap:
            parts.append('object_overlap=%.2f' % object_overlap)
        if topology_bonus:
            parts.append('topology_bonus=%.2f' % topology_bonus)
        reason = ', '.join(parts) or 'weak semantic match'
        return final_score, {
            'room_name_score': room_name_score,
            'object_overlap_score': object_overlap,
            'description_score': description_score,
            'topology_bonus': topology_bonus,
            'base_score': base_score,
        }, reason

    def localize_current_room(self, observation, vlm_description=None):
        obs_info = self._observation_from_inputs(observation, vlm_description, observation if isinstance(observation, dict) else {})
        prev_room_id = obs_info.get('prev_room_id')
        best = None
        candidates = []
        for room_id, room in self.memory.get('rooms', {}).items():
            score, comps, reason = self._score_room(room, obs_info, prev_room_id=prev_room_id)
            item = {
                'room_id': room_id,
                'room_name': room.get('room_name'),
                'confidence': score,
                'components': comps,
                'reason': reason,
            }
            candidates.append(item)
            if best is None or score > best['confidence']:
                best = item
        if best and best['confidence'] >= self.localization_threshold:
            status = 'localized'
            localized = True
        elif best and best['confidence'] >= self.tentative_threshold:
            status = 'tentative'
            localized = False
        else:
            status = 'unlocalized'
            localized = False
        return {
            'localized': localized,
            'tentative': status == 'tentative',
            'status': status,
            'room_id': best.get('room_id') if best else None,
            'room_name': best.get('room_name') if best else None,
            'confidence': best.get('confidence', 0.0) if best else 0.0,
            'reason': best.get('reason', 'empty memory') if best else 'empty memory',
            'candidates': sorted(candidates, key=lambda x: x['confidence'], reverse=True)[:5],
            'observation': obs_info,
        }

    def _append_limited(self, items: List[Dict[str, Any]], item: Dict[str, Any], limit: int):
        items.append(item)
        if len(items) > limit:
            del items[0:len(items) - limit]

    def _update_room(self, room: Dict[str, Any], obs_info: Dict[str, Any], confidence_boost: float = 0.03):
        episode_id = obs_info.get('episode_id')
        room['visit_count'] = int(room.get('visit_count', 0)) + 1
        room['last_seen_episode'] = episode_id
        if room.get('first_seen_episode') is None:
            room['first_seen_episode'] = episode_id
        room['confidence'] = min(1.0, float(room.get('confidence', 0.5)) + confidence_boost)
        observation = {
            'episode_id': episode_id,
            'step_id': obs_info.get('step_id'),
            'visual_summary': obs_info.get('visual_summary'),
            'visible_objects': list(obs_info.get('visible_objects') or []),
            'position': obs_info.get('position'),
            'rotation': obs_info.get('rotation'),
        }
        self._append_limited(room.setdefault('observations', []), observation, self.max_observations_per_room)
        for obj in obs_info.get('visible_objects') or []:
            self._update_object(room, obj, obs_info, success=False)

    def _update_object(self, room: Dict[str, Any], object_name: str, obs_info: Dict[str, Any], success: bool = False):
        obj = normalize_object_name(object_name, context=obs_info.get('visual_summary', ''))
        if not obj:
            return None
        if obj == 'bathroom' and normalize_object_name(obs_info.get('target_object')) == 'toilet':
            obj = 'toilet'
        objects = room.setdefault('objects', {})
        entry = objects.get(obj)
        episode_id = obs_info.get('episode_id')
        if entry is None:
            entry = {
                'object_name': obj,
                'confidence': 0.75 if success else 0.55,
                'seen_count': 0,
                'first_seen_episode': episode_id,
                'last_seen_episode': episode_id,
                'viewpoints': [],
                'success_records': [],
            }
            objects[obj] = entry
        entry['seen_count'] = int(entry.get('seen_count', 0)) + 1
        entry['last_seen_episode'] = episode_id
        entry['confidence'] = min(1.0, float(entry.get('confidence', 0.5)) + (0.15 if success else 0.04))
        viewpoint = {
            'episode_id': episode_id,
            'step_id': obs_info.get('step_id'),
            'position': obs_info.get('position'),
            'rotation': obs_info.get('rotation'),
            'visual_summary': obs_info.get('visual_summary'),
            'navigation_hint': self._navigation_hint(room.get('room_name'), obj, obs_info.get('visual_summary')),
        }
        self._append_limited(entry.setdefault('viewpoints', []), viewpoint, self.max_viewpoints_per_object)
        logging.info('TOPO_MEMORY_OBJECT_UPDATE room_id=%s object_name=%s seen_count=%d', room.get('room_id'), obj, entry['seen_count'])
        return entry

    def _navigation_hint(self, room_name: str, object_name: str, summary: str = '') -> str:
        obj = normalize_object_name(object_name)
        room = normalize_room_name(room_name)
        if obj == 'toilet':
            return 'Search inside the bathroom/restroom area and look near wall-side fixtures.'
        if summary:
            return 'Use the remembered view: ' + _compact_summary(summary, 160)
        return 'Search within the remembered %s for the %s.' % (room, obj)

    def update_from_observation(self, observation, vlm_description, step_info):
        obs_info = self._observation_from_inputs(observation, vlm_description, step_info)
        localization = self.localize_current_room(dict(obs_info), obs_info.get('visual_summary'))
        room_id = localization.get('room_id')
        created = False
        status = localization.get('status')

        if status == 'localized' and room_id in self.memory['rooms']:
            room = self.memory['rooms'][room_id]
            self._update_room(room, obs_info, confidence_boost=0.04)
        elif status == 'tentative' and room_id in self.memory['rooms']:
            room = self.memory['rooms'][room_id]
            self._update_room(room, obs_info, confidence_boost=0.01)
        else:
            room_name = obs_info.get('room_name') or 'unknown room'
            if room_name != 'unknown room' or not self.memory['rooms']:
                room = self._make_room(room_name, episode_id=obs_info.get('episode_id'))
                room_id = room['room_id']
                created = True
                localization.update({
                    'localized': room_name != 'unknown room',
                    'status': 'localized' if room_name != 'unknown room' else 'tentative',
                    'room_id': room_id,
                    'room_name': room.get('room_name'),
                    'confidence': max(localization.get('confidence', 0.0), 0.60 if room_name != 'unknown room' else 0.45),
                    'reason': 'created from current semantic observation',
                })
                self._update_room(room, obs_info, confidence_boost=0.02)
            else:
                room_id = None

        if room_id and localization.get('localized'):
            prev = obs_info.get('prev_room_id')
            if prev and prev != room_id:
                self.update_room_edge(prev, room_id, {
                    'episode_id': obs_info.get('episode_id'),
                    'step_id': obs_info.get('step_id'),
                    'from_room': prev,
                    'to_room': room_id,
                    'action': obs_info.get('last_action'),
                    'visual_summary': obs_info.get('visual_summary'),
                    'position': obs_info.get('position'),
                    'rotation': obs_info.get('rotation'),
                })
        self.memory['updated_at'] = _now()
        return {
            'current_room_id': room_id,
            'created_room': created,
            'localization': localization,
            'visible_objects': obs_info.get('visible_objects') or [],
            'room_name': localization.get('room_name') or obs_info.get('room_name'),
        }

    def update_after_success(self, target_object, final_observation, trajectory_info):
        trajectory_info = trajectory_info or {}
        target = normalize_object_name(target_object, context=str(final_observation or ''))
        if target == 'toilet':
            logging.info('TOPO_MEMORY_TOILET_TARGET_AS_OBJECT')
        room_id = trajectory_info.get('final_room_id') or trajectory_info.get('current_room_id')
        if not room_id or room_id not in self.memory.get('rooms', {}):
            priors = likely_rooms_for_object(target)
            room_name = priors[0] if priors else extract_room_name(str(final_observation or ''))
            room = self._make_room(room_name or 'unknown room', episode_id=trajectory_info.get('episode_id'))
            room_id = room['room_id']
        room = self.memory['rooms'][room_id]
        obs_info = self._observation_from_inputs(final_observation, trajectory_info.get('visual_summary', ''), {
            'episode_id': trajectory_info.get('episode_id'),
            'step_id': trajectory_info.get('final_step'),
            'position': trajectory_info.get('position'),
            'rotation': trajectory_info.get('rotation'),
            'visible_objects': [target],
            'target_object': target,
            'goal_visible': True,
            'room_name': room.get('room_name'),
            'visual_summary': trajectory_info.get('visual_summary') or 'The target %s was reached in %s.' % (target, room.get('room_name')),
        })
        entry = self._update_object(room, target, obs_info, success=True)
        if entry is not None:
            record = {
                'episode_id': obs_info.get('episode_id'),
                'step_id': obs_info.get('step_id'),
                'success': True,
                'trajectory_hint': trajectory_info.get('trajectory_hint') or 'The target %s was reached from the remembered trajectory.' % target,
            }
            self._append_limited(entry.setdefault('success_records', []), record, self.max_viewpoints_per_object)
        self.memory.setdefault('episode_history', []).append({
            'episode_id': trajectory_info.get('episode_id'),
            'target_object': target,
            'success': True,
            'final_room_id': room_id,
            'final_step': trajectory_info.get('final_step'),
        })
        return room_id

    def update_after_failure(self, target_object, trajectory_info):
        target = normalize_object_name(target_object)
        self.memory.setdefault('episode_history', []).append({
            'episode_id': (trajectory_info or {}).get('episode_id'),
            'target_object': target,
            'success': False,
            'final_room_id': (trajectory_info or {}).get('final_room_id'),
            'final_step': (trajectory_info or {}).get('final_step'),
        })

    def retrieve_target_memory(self, target_object, current_room=None):
        target = normalize_object_name(target_object)
        best_room = None
        best_obj = None
        best_score = -1.0
        for room_id, room in self.memory.get('rooms', {}).items():
            obj = room.get('objects', {}).get(target)
            if not obj:
                continue
            score = float(obj.get('confidence', 0.0)) + 0.03 * int(obj.get('seen_count', 0)) + 0.10 * len(obj.get('success_records', []))
            if score > best_score:
                best_score = score
                best_room = room
                best_obj = obj
        if best_room is None:
            return {
                'found_memory': False,
                'target_room_id': None,
                'target_room_name': None,
                'object_memory': None,
                'room_path': None,
                'navigation_prior': 'No reliable target memory is available for %s.' % target,
                'confidence': 0.0,
            }
        current_room_id = current_room if current_room in self.memory.get('rooms', {}) else None
        room_path = None
        if current_room_id and current_room_id != best_room['room_id']:
            room_path = self.find_room_path(current_room_id, best_room['room_id'])
        prior = self._build_navigation_prior(target, current_room_id, best_room, best_obj, room_path)
        return {
            'found_memory': True,
            'target_room_id': best_room.get('room_id'),
            'target_room_name': best_room.get('room_name'),
            'object_memory': best_obj,
            'room_path': room_path,
            'navigation_prior': prior,
            'confidence': min(1.0, max(0.0, best_score)),
        }

    def _build_navigation_prior(self, target: str, current_room_id: Optional[str], target_room: Dict[str, Any], obj: Dict[str, Any], room_path: Optional[List[str]]) -> str:
        target_room_name = target_room.get('room_name')
        viewpoints = obj.get('viewpoints', []) if obj else []
        hint = viewpoints[-1].get('navigation_hint') if viewpoints else ''
        if current_room_id == target_room.get('room_id'):
            return 'You are likely in the remembered %s. The target %s was previously observed in this room. %s' % (target_room_name, target, hint)
        if current_room_id and room_path:
            names = [self.memory['rooms'][rid]['room_name'] for rid in room_path if rid in self.memory.get('rooms', {})]
            return 'The target %s was previously found in the %s. Follow the remembered room path: %s. %s' % (target, target_room_name, ' -> '.join(names), hint)
        if current_room_id:
            return 'The target %s was remembered in the %s, but no reliable room path is known. Explore until a connected known transition is visible.' % (target, target_room_name)
        return 'The target %s exists in scene memory in the %s, but the current room is not localized. Continue normal exploration until localization is reliable.' % (target, target_room_name)

    def update_room_edge(self, prev_room_id, curr_room_id, transition_info):
        if not prev_room_id or not curr_room_id or prev_room_id == curr_room_id:
            return None
        if prev_room_id not in self.memory.get('rooms', {}) or curr_room_id not in self.memory.get('rooms', {}):
            return None
        a, b = sorted([prev_room_id, curr_room_id])
        edge_id = a + '--' + b
        edge = self.memory.setdefault('room_edges', {}).get(edge_id)
        if edge is None:
            edge = {
                'edge_id': edge_id,
                'room_a': a,
                'room_b': b,
                'visit_count': 0,
                'confidence': 0.55,
                'relation': 'connected_by_doorway',
                'transition_observations': [],
            }
            self.memory['room_edges'][edge_id] = edge
        edge['visit_count'] = int(edge.get('visit_count', 0)) + 1
        edge['confidence'] = min(1.0, float(edge.get('confidence', 0.5)) + 0.05)
        obs = dict(transition_info or {})
        self._append_limited(edge.setdefault('transition_observations', []), obs, 20)
        logging.info('TOPO_MEMORY_EDGE_UPDATE room_a=%s room_b=%s visit_count=%d', a, b, edge['visit_count'])
        return edge

    def get_neighbor_rooms(self, room_id):
        neighbors = []
        for edge in self.memory.get('room_edges', {}).values():
            a = edge.get('room_a')
            b = edge.get('room_b')
            if a == room_id:
                neighbors.append(b)
            elif b == room_id:
                neighbors.append(a)
        return neighbors

    def find_room_path(self, source_room_id, target_room_id):
        if not source_room_id or not target_room_id:
            return None
        if source_room_id not in self.memory.get('rooms', {}) or target_room_id not in self.memory.get('rooms', {}):
            return None
        q = deque([(source_room_id, [source_room_id])])
        seen = {source_room_id}
        while q:
            room_id, path = q.popleft()
            if room_id == target_room_id:
                return path
            for nb in self.get_neighbor_rooms(room_id):
                if nb not in seen:
                    seen.add(nb)
                    q.append((nb, path + [nb]))
        return None

# Conservative room-creation override for SceneTopoMemoryManager.
def _stm_room_is_confirmed(self, room):
    if not room:
        return False
    return bool(room.get('confirmed')) or float(room.get('confidence', 0.0)) >= float(getattr(self, 'localization_threshold', 0.60))


def _stm_maybe_confirm_room(self, room, confidence=0.0, reason=''):
    if not room:
        return False
    if _stm_room_is_confirmed(self, room):
        room['confirmed'] = True
        return True
    min_obs = int(getattr(self, 'create_room_min_observations', 2))
    if int(room.get('visit_count', 0)) >= min_obs or float(confidence or 0.0) >= float(getattr(self, 'localization_threshold', 0.60)):
        room['confirmed'] = True
        logging.info('TOPO_MEMORY_ROOM_CONFIRMED room_id=%s room_name=%s reason=%s', room.get('room_id'), room.get('room_name'), reason)
        return True
    return False


def _stm_tentative_key(obs_info):
    return normalize_room_name(obs_info.get("room_name") or "unknown room")


def _stm_record_tentative_room(self, obs_info, confidence=0.0):
    self.memory.setdefault('tentative_rooms', {})
    key = _stm_tentative_key(obs_info)
    item = self.memory['tentative_rooms'].get(key)
    if item is None:
        item = {'key': key, 'room_name': obs_info.get('room_name') or 'unknown room', 'count': 0, 'max_confidence': 0.0, 'visible_objects': [], 'observations': []}
        self.memory['tentative_rooms'][key] = item
    item['count'] = int(item.get('count', 0)) + 1
    item['max_confidence'] = max(float(item.get('max_confidence', 0.0)), float(confidence or 0.0))
    item['visible_objects'] = sorted(set(item.get('visible_objects') or []) | set(obs_info.get('visible_objects') or []))
    self._append_limited(item.setdefault('observations', []), {
        'episode_id': obs_info.get('episode_id'),
        'step_id': obs_info.get('step_id'),
        'visual_summary': obs_info.get('visual_summary'),
        'visible_objects': list(obs_info.get('visible_objects') or []),
        'position': obs_info.get('position'),
        'rotation': obs_info.get('rotation'),
    }, self.max_observations_per_room)
    logging.info('TOPO_MEMORY_TENTATIVE_ROOM key=%s count=%d confidence=%.3f', key, item['count'], item['max_confidence'])
    return item


def _stm_make_room(self, room_name, episode_id=None, confirmed=False, confidence=None):
    room = SceneTopoMemoryManager._stm_original_make_room(self, room_name, episode_id=episode_id)
    room['confirmed'] = bool(confirmed)
    if confidence is not None:
        room['confidence'] = float(confidence)
    logging.info('TOPO_MEMORY_ROOM_CREATE_CONSERVATIVE room_id=%s room_name=%s confirmed=%s', room.get('room_id'), room.get('room_name'), room.get('confirmed'))
    return room


def _stm_update_from_observation(self, observation, vlm_description, step_info):
    if not hasattr(self, 'create_room_threshold'):
        self.create_room_threshold = 0.70
    if not hasattr(self, 'create_room_min_observations'):
        self.create_room_min_observations = 2
    self.memory.setdefault('tentative_rooms', {})
    for room in self.memory.get('rooms', {}).values():
        room.setdefault('confirmed', True)

    obs_info = self._observation_from_inputs(observation, vlm_description, step_info)
    localization = self.localize_current_room(dict(obs_info), obs_info.get('visual_summary'))
    room_id = localization.get('room_id')
    created = False
    status = localization.get('status')
    edge_ready = False

    if status == 'localized' and room_id in self.memory['rooms']:
        room = self.memory['rooms'][room_id]
        self._update_room(room, obs_info, confidence_boost=0.04)
        _stm_maybe_confirm_room(self, room, localization.get('confidence', 0.0), reason='localized_observation')
        edge_ready = _stm_room_is_confirmed(self, room)
    elif status == 'tentative' and room_id in self.memory['rooms']:
        room = self.memory['rooms'][room_id]
        self._update_room(room, obs_info, confidence_boost=0.01)
        _stm_maybe_confirm_room(self, room, localization.get('confidence', 0.0), reason='repeated_tentative_match')
        localization['localized'] = False
    else:
        room_name = obs_info.get('room_name') or 'unknown room'
        if room_name != 'unknown room':
            tentative = _stm_record_tentative_room(self, obs_info, localization.get('confidence', 0.0))
            should_create = int(tentative.get('count', 0)) >= int(self.create_room_min_observations) or float(tentative.get('max_confidence', 0.0)) >= float(self.create_room_threshold)
            if should_create:
                confirmed = int(tentative.get('count', 0)) >= int(self.create_room_min_observations) or float(tentative.get('max_confidence', 0.0)) >= float(self.localization_threshold)
                room = self._make_room(room_name, episode_id=obs_info.get('episode_id'), confirmed=confirmed, confidence=max(0.50, float(tentative.get('max_confidence', 0.0))))
                room_id = room['room_id']
                created = True
                for stored in tentative.get('observations', []):
                    stored_info = dict(obs_info)
                    stored_info.update(stored)
                    self._update_room(room, stored_info, confidence_boost=0.01)
                self._update_room(room, obs_info, confidence_boost=0.02)
                _stm_maybe_confirm_room(self, room, tentative.get('max_confidence', 0.0), reason='tentative_room_promoted')
                edge_ready = _stm_room_is_confirmed(self, room)
                localization.update({'localized': edge_ready, 'status': 'localized' if edge_ready else 'tentative', 'room_id': room_id, 'room_name': room.get('room_name'), 'confidence': max(localization.get('confidence', 0.0), float(room.get('confidence', 0.0))), 'reason': 'promoted from repeated tentative observations'})
                self.memory['tentative_rooms'].pop(tentative.get('key'), None)
            else:
                room_id = None
                localization.update({'localized': False, 'status': 'tentative_room_candidate', 'room_id': None, 'room_name': room_name, 'confidence': max(localization.get('confidence', 0.0), float(tentative.get('max_confidence', 0.0))), 'reason': 'held as tentative room candidate until repeated observation'})
        else:
            room_id = None

    if room_id and localization.get('localized') and edge_ready:
        prev = obs_info.get('prev_room_id')
        prev_room = self.memory.get('rooms', {}).get(prev)
        if prev and prev != room_id and _stm_room_is_confirmed(self, prev_room):
            self.update_room_edge(prev, room_id, {'episode_id': obs_info.get('episode_id'), 'step_id': obs_info.get('step_id'), 'from_room': prev, 'to_room': room_id, 'action': obs_info.get('last_action'), 'visual_summary': obs_info.get('visual_summary'), 'position': obs_info.get('position'), 'rotation': obs_info.get('rotation')})
    self.memory['updated_at'] = _now()
    return {'current_room_id': room_id if localization.get('localized') and edge_ready else None, 'candidate_room_id': room_id, 'created_room': created, 'edge_ready': edge_ready, 'localization': localization, 'visible_objects': obs_info.get('visible_objects') or [], 'room_name': localization.get('room_name') or obs_info.get('room_name')}


if not hasattr(SceneTopoMemoryManager, '_stm_original_make_room'):
    SceneTopoMemoryManager._stm_original_make_room = SceneTopoMemoryManager._make_room
SceneTopoMemoryManager._make_room = _stm_make_room
SceneTopoMemoryManager.update_from_observation = _stm_update_from_observation
SceneTopoMemoryManager._room_is_confirmed = _stm_room_is_confirmed

# SceneTopoMemory pollution-control and room-instance override.
ROOM_CATEGORY_OBJECTS = set([
    'kitchen', 'dining room', 'bedroom', 'bathroom', 'restroom', 'washroom',
    'toilet room', 'corridor', 'hallway', 'hall', 'living room', 'lounge',
    'office', 'storage room', 'media room', 'room', 'area', 'unknown room',
])
CONTEXT_OBJECTS = set(['door', 'doorway', 'entrance', 'opening', 'wall', 'window', 'corridor', 'hallway'])
PRIMARY_TARGET_OBJECTS = set(['chair', 'toilet', 'sofa', 'bed', 'plant', 'tv screen'])
REMOTE_CONTEXT_PHRASES = [
    'through the doorway', 'through an open doorway', 'through the door',
    'through an open door', 'through an opening', 'visible through',
    'room ahead', 'adjacent room', 'another room', 'beyond the doorway',
    'past the doorway', 'partially visible containing', 'inside the room ahead',
    'visible in the background', 'in the background living area',
    'background living area', 'view into a dining area', 'view into a living room',
    'view from a doorway into', 'doorway leading to a room containing',
]
INSTRUCTIONAL_TARGET_PHRASES = [
    'go to ', 'search for ', 'find ', 'navigate to ', 'target object is ',
    'target is ', 'current target', 'looking for ', 'goal is ',
]


def is_valid_object_name(object_name):
    obj = normalize_object_name(object_name)
    if not obj:
        return False
    if obj in ROOM_CATEGORY_OBJECTS:
        return False
    if normalize_room_name(obj) in ROOM_CATEGORY_OBJECTS and obj not in ['toilet']:
        return False
    return True


def _object_pattern(object_name):
    obj = normalize_object_name(object_name)
    alts = [obj]
    if obj == 'tv screen':
        alts += ['tv', 'television', 'tv monitor', 'monitor screen', 'screen']
    elif obj == 'plant':
        alts += ['potted plant', 'houseplant', 'green plant']
    elif obj == 'sofa':
        alts += ['couch']
    return r'(?:' + '|'.join(re.escape(x) for x in alts if x) + r')'


def is_negated_object(object_name, visual_summary):
    obj = normalize_object_name(object_name)
    if not obj:
        return False
    text = _norm_text(visual_summary)
    if not text:
        return False
    p = _object_pattern(obj)
    patterns = [
        r'\bno\s+(?:clearly\s+visible\s+|any\s+)?' + p + r'(?:\s+or\s+other\s+target\s+objects)?\s+(?:is\s+|are\s+)?(?:visible|in\s+view|present)\b',
        r'\bno\s+(?:clearly\s+visible\s+|any\s+)?' + p + r'\b',
        r'\b' + p + r'\s+(?:is|are)\s+not\s+(?:clearly\s+)?(?:visible|in\s+view|present|identifiable)\b',
        r'\btarget\s+(?:object\s+)?' + p + r'\s+(?:is|are)\s+not\s+(?:clearly\s+)?visible\b',
        r'\bwithout\s+(?:any\s+)?' + p + r'\b',
        r'\bnot\s+clearly\s+identifiable\s+as\s+(?:a\s+|an\s+)?' + p + r'\b',
    ]
    return any(re.search(pattern, text) for pattern in patterns)


def _is_instructional_target_mention(object_name, visual_summary):
    obj = normalize_object_name(object_name)
    text = _norm_text(visual_summary)
    if not obj or not text:
        return False
    for phrase in INSTRUCTIONAL_TARGET_PHRASES:
        if phrase + obj in text:
            return True
    return False


def infer_likely_remote_room(object_name, visual_summary):
    text = _norm_text(visual_summary)
    if any(x in text for x in ['bedroom', 'bed room', 'sleeping room']):
        return 'bedroom'
    if any(x in text for x in ['bathroom', 'restroom', 'washroom', 'toilet room', 'bath room']):
        return 'bathroom'
    if any(x in text for x in ['living room', 'livingroom', 'lounge', 'living area', 'sitting room']):
        return 'living room'
    if 'dining area' in text or 'dining room' in text:
        return 'dining room'
    if 'media room' in text:
        return 'media room'
    priors = likely_rooms_for_object(object_name)
    return priors[0] if priors else 'unknown room'


def is_remote_visible_context(room_name, visual_summary, object_name=None):
    room = normalize_room_name(room_name)
    obj = normalize_object_name(object_name)
    if obj in CONTEXT_OBJECTS:
        return False
    if not is_valid_object_name(obj):
        return False
    text = _norm_text(visual_summary)
    if not text:
        return False
    has_remote_phrase = any(phrase in text for phrase in REMOTE_CONTEXT_PHRASES)
    explicit_room = infer_likely_remote_room(obj, text)
    if not has_remote_phrase:
        return False
    if room in ['corridor', 'hallway'] and obj in PRIMARY_TARGET_OBJECTS:
        return True
    if explicit_room != 'unknown room' and explicit_room != room:
        priors = likely_rooms_for_object(obj)
        if obj in PRIMARY_TARGET_OBJECTS or explicit_room in priors:
            return True
    if obj in PRIMARY_TARGET_OBJECTS and any(x in text for x in ['background', 'adjacent room', 'another room', 'through']):
        return True
    return False


def _stm2_same_step(items, item):
    ep = item.get('episode_id')
    step = item.get('step_id')
    if ep is None or step is None:
        return False
    for old in items or []:
        if old.get('episode_id') == ep and old.get('step_id') == step:
            return True
    return False


def _stm2_append_limited_unique(self, items, item, limit, log_tag=None):
    if _stm2_same_step(items, item):
        if log_tag:
            logging.info('TOPO_MEMORY_CLEANUP_DEDUP kind=%s episode_id=%s step_id=%s', log_tag, item.get('episode_id'), item.get('step_id'))
        return False
    items.append(item)
    if len(items) > limit:
        del items[0:len(items) - limit]
    return True


def _stm2_make_room(self, room_name, episode_id=None, confirmed=False, confidence=None):
    room = SceneTopoMemoryManager._stm2_previous_make_room(self, room_name, episode_id=episode_id, confirmed=confirmed, confidence=confidence)
    room.setdefault('objects', {})
    room.setdefault('visible_remote_objects', {})
    room.setdefault('confirmed', bool(confirmed) or bool(room.get('confirmed')))
    return room


def _stm2_physical_scene_id(self, obs_info=None):
    obs_info = obs_info or {}
    return str(
        obs_info.get('physical_scene_id')
        or getattr(self, 'current_physical_scene_id', '')
        or self.scene_id
        or 'unknown_scene'
    )


def _stm2_scope_enabled(self):
    return bool(getattr(self, 'scope_topology_by_physical_scene', False))


def _stm2_room_in_current_physical_scene(self, room, obs_info=None):
    if not _stm2_scope_enabled(self):
        return True
    current_scene = _stm2_physical_scene_id(self, obs_info)
    room_scene = str((room or {}).get('physical_scene_id') or '')
    return (not room_scene) or room_scene == current_scene


def _stm2_observation_from_inputs(self, observation, vlm_description, step_info):
    info = SceneTopoMemoryManager._stm2_previous_observation_from_inputs(self, observation, vlm_description, step_info)
    if isinstance(step_info, dict) and step_info.get('physical_scene_id'):
        info['physical_scene_id'] = step_info.get('physical_scene_id')
    summary = info.get('visual_summary') or ''
    filtered = []
    for raw in info.get('visible_objects') or []:
        obj = normalize_object_name(raw, context=summary)
        if not is_valid_object_name(obj):
            continue
        if is_negated_object(obj, summary):
            continue
        if _is_instructional_target_mention(obj, summary) and obj == normalize_object_name(info.get('target_object')):
            continue
        if obj not in filtered:
            filtered.append(obj)
    info['visible_objects'] = filtered
    return info


def _stm2_score_room(self, room, obs_info, prev_room_id=None):
    if not _stm2_room_in_current_physical_scene(self, room, obs_info):
        return 0.0, {
            'room_name_score': 0.0,
            'owned_object_overlap_score': 0.0,
            'remote_object_overlap_score': 0.0,
            'description_score': 0.0,
            'semantic_score': 0.0,
            'topology_context_score': 0.0,
            'spatial_score': 0.0,
        }, 'different physical scene scope'
    current_room = obs_info.get('room_name') or 'unknown room'
    room_name = room.get('room_name', 'unknown room')
    aliases = set(room.get('aliases', []))
    if current_room == room_name and current_room != 'unknown room':
        room_name_score = 1.0
    elif current_room in aliases and current_room != 'unknown room':
        room_name_score = 0.7
    else:
        room_name_score = 0.0
    current_objects = set(obs_info.get('visible_objects') or [])
    owned_objects = set(room.get('objects', {}).keys())
    remote_objects = set(room.get('visible_remote_objects', {}).keys())
    owned_union = current_objects | owned_objects
    owned_overlap = len(current_objects & owned_objects) / float(len(owned_union)) if owned_union else 0.0
    remote_union = current_objects | remote_objects
    remote_overlap = len(current_objects & remote_objects) / float(len(remote_union)) if remote_union else 0.0
    object_overlap = min(1.0, owned_overlap + 0.3 * remote_overlap)
    current_kw = _keywords(obs_info.get('visual_summary', '')) | current_objects
    memory_text = ' '.join([room_name] + list(owned_objects) + [o.get('visual_summary', '') for o in room.get('observations', [])[-5:]])
    memory_kw = _keywords(memory_text)
    description_score = len(current_kw & memory_kw) / float(len(current_kw | memory_kw)) if current_kw or memory_kw else 0.0
    semantic_score = 0.45 * room_name_score + 0.35 * object_overlap + 0.20 * description_score
    topology_score = 0.0
    if prev_room_id:
        if prev_room_id == room.get('room_id'):
            topology_score += 0.05
        elif room.get('room_id') in self.get_neighbor_rooms(prev_room_id):
            topology_score += 0.12
        elif semantic_score < 0.70:
            topology_score -= 0.08
    spatial_score = 0.0
    pos = obs_info.get('position')
    if isinstance(pos, list) and len(pos) >= 2:
        recent = [o.get('position') for o in room.get('observations', [])[-5:] if isinstance(o.get('position'), list)]
        dists = []
        for old in recent:
            try:
                dists.append(sum((float(pos[i]) - float(old[i])) ** 2 for i in range(min(len(pos), len(old), 3))) ** 0.5)
            except Exception:
                pass
        if dists:
            spatial_score = max(0.0, 0.08 * (1.0 - min(dists) / 5.0))
    final_score = max(0.0, min(1.0, semantic_score + topology_score + spatial_score))
    parts = []
    if room_name_score:
        parts.append('room_name_match')
    if owned_overlap:
        parts.append('owned_object_overlap=%.2f' % owned_overlap)
    if remote_overlap:
        parts.append('remote_object_overlap=%.2f' % remote_overlap)
    if topology_score:
        parts.append('topology_context=%.2f' % topology_score)
    reason = ', '.join(parts) or 'weak instance match'
    return final_score, {
        'room_name_score': room_name_score,
        'owned_object_overlap_score': owned_overlap,
        'remote_object_overlap_score': remote_overlap,
        'description_score': description_score,
        'semantic_score': semantic_score,
        'topology_context_score': topology_score,
        'spatial_score': spatial_score,
    }, reason


def _stm2_localize_current_room(self, observation, vlm_description=None):
    obs_info = self._observation_from_inputs(observation, vlm_description, observation if isinstance(observation, dict) else {})
    prev_room_id = obs_info.get('prev_room_id')
    candidates = []
    for room_id, room in self.memory.get('rooms', {}).items():
        room.setdefault('visible_remote_objects', {})
        score, comps, reason = self._score_room(room, obs_info, prev_room_id=prev_room_id)
        candidates.append({
            'room_id': room_id,
            'room_name': room.get('room_name'),
            'confidence': score,
            'components': comps,
            'reason': reason,
            'confirmed': _stm_room_is_confirmed(self, room),
        })
    candidates = sorted(candidates, key=lambda x: x['confidence'], reverse=True)
    best = candidates[0] if candidates else None
    second = candidates[1] if len(candidates) > 1 else None
    margin = float(getattr(self, 'instance_ambiguity_margin', 0.08))
    ambiguous = False
    if best and second and best.get('room_name') == second.get('room_name') and best.get('confidence', 0.0) - second.get('confidence', 0.0) < margin:
        ambiguous = True
    if best and not ambiguous and best['confidence'] >= self.localization_threshold:
        status = 'localized'
        localized = True
        tentative = False
    elif best and best['confidence'] >= self.tentative_threshold:
        status = 'tentative'
        localized = False
        tentative = True
    else:
        status = 'unlocalized'
        localized = False
        tentative = False
    reason = best.get('reason', 'empty memory') if best else 'empty memory'
    if ambiguous:
        reason = 'ambiguous same-name room instances'
    return {
        'localized': localized,
        'tentative': tentative or ambiguous,
        'ambiguous': ambiguous,
        'status': status,
        'room_id': best.get('room_id') if best else None,
        'room_name': best.get('room_name') if best else None,
        'confidence': best.get('confidence', 0.0) if best else 0.0,
        'reason': reason,
        'candidates': candidates[:5],
        'observation': obs_info,
    }


def _stm2_update_object(self, room, object_name, obs_info, success=False):
    obj = normalize_object_name(object_name, context=obs_info.get('visual_summary', ''))
    if not is_valid_object_name(obj):
        return None
    if not success and is_negated_object(obj, obs_info.get('visual_summary', '')):
        logging.info('TOPO_MEMORY_CLEANUP_REMOVE_NEGATED_OBJECT room_id=%s object_name=%s', room.get('room_id'), obj)
        return None
    objects = room.setdefault('objects', {})
    entry = objects.get(obj)
    episode_id = obs_info.get('episode_id')
    viewpoint = {
        'episode_id': episode_id,
        'step_id': obs_info.get('step_id'),
        'position': obs_info.get('position'),
        'rotation': obs_info.get('rotation'),
        'visual_summary': obs_info.get('visual_summary'),
        'navigation_hint': self._navigation_hint(room.get('room_name'), obj, obs_info.get('visual_summary')),
    }
    duplicate = entry is not None and _stm2_same_step(entry.get('viewpoints', []), viewpoint)
    if entry is None:
        entry = {
            'object_name': obj,
            'confidence': 0.75 if success else 0.55,
            'seen_count': 0,
            'first_seen_episode': episode_id,
            'last_seen_episode': episode_id,
            'viewpoints': [],
            'success_records': [],
        }
        objects[obj] = entry
    if duplicate:
        return entry
    entry['seen_count'] = int(entry.get('seen_count', 0)) + 1
    entry['last_seen_episode'] = episode_id
    entry['confidence'] = min(1.0, float(entry.get('confidence', 0.5)) + (0.15 if success else 0.04))
    _stm2_append_limited_unique(self, entry.setdefault('viewpoints', []), viewpoint, self.max_viewpoints_per_object, log_tag='object_viewpoint')
    logging.info('TOPO_MEMORY_OBJECT_UPDATE room_id=%s object_name=%s seen_count=%d', room.get('room_id'), obj, entry['seen_count'])
    return entry


def _stm2_find_neighbor_room_by_name(self, room_id, room_name):
    target_name = normalize_room_name(room_name)
    for nb in self.get_neighbor_rooms(room_id):
        room = self.memory.get('rooms', {}).get(nb)
        if room and _stm_room_is_confirmed(self, room) and room.get('room_name') == target_name:
            return nb
    return None


def _stm2_update_remote_visible_object(self, room, object_name, obs_info):
    obj = normalize_object_name(object_name, context=obs_info.get('visual_summary', ''))
    if not is_valid_object_name(obj):
        return None
    if is_negated_object(obj, obs_info.get('visual_summary', '')):
        logging.info('TOPO_MEMORY_CLEANUP_REMOVE_NEGATED_OBJECT room_id=%s object_name=%s', room.get('room_id'), obj)
        return None
    likely_room_name = infer_likely_remote_room(obj, obs_info.get('visual_summary', ''))
    likely_room_id = _stm2_find_neighbor_room_by_name(self, room.get('room_id'), likely_room_name)
    remote_objects = room.setdefault('visible_remote_objects', {})
    entry = remote_objects.get(obj)
    episode_id = obs_info.get('episode_id')
    viewpoint = {
        'episode_id': episode_id,
        'step_id': obs_info.get('step_id'),
        'position': obs_info.get('position'),
        'rotation': obs_info.get('rotation'),
        'visual_summary': obs_info.get('visual_summary'),
        'navigation_hint': 'The %s was visible from the %s through a doorway/opening, likely inside a %s. Move through the doorway/opening toward the %s.' % (obj, room.get('room_name'), likely_room_name, likely_room_name),
    }
    duplicate = entry is not None and _stm2_same_step(entry.get('viewpoints', []), viewpoint)
    if entry is None:
        entry = {
            'object_name': obj,
            'confidence': 0.45,
            'seen_count': 0,
            'relation': 'visible_through_doorway' if 'door' in _norm_text(obs_info.get('visual_summary')) else 'visible_from_adjacent_room',
            'likely_room_name': likely_room_name,
            'likely_room_id': likely_room_id,
            'observer_room_id': room.get('room_id'),
            'viewpoints': [],
        }
        remote_objects[obj] = entry
    if likely_room_id and not entry.get('likely_room_id'):
        entry['likely_room_id'] = likely_room_id
    if duplicate:
        return entry
    entry['seen_count'] = int(entry.get('seen_count', 0)) + 1
    entry['confidence'] = min(0.75, float(entry.get('confidence', 0.45)) + 0.03)
    entry['likely_room_name'] = likely_room_name
    _stm2_append_limited_unique(self, entry.setdefault('viewpoints', []), viewpoint, self.max_viewpoints_per_object, log_tag='remote_viewpoint')
    logging.info('TOPO_MEMORY_REMOTE_OBJECT_UPDATE observer_room_id=%s object_name=%s likely_room_name=%s seen_count=%d', room.get('room_id'), obj, likely_room_name, entry['seen_count'])
    return entry


def _stm2_update_room(self, room, obs_info, confidence_boost=0.03):
    episode_id = obs_info.get('episode_id')
    summary = obs_info.get('visual_summary') or ''
    physical_scene_id = _stm2_physical_scene_id(self, obs_info)
    if physical_scene_id:
        room.setdefault('physical_scene_id', physical_scene_id)
        room.setdefault('physical_scene_ids', [])
        if physical_scene_id not in room['physical_scene_ids']:
            room['physical_scene_ids'].append(physical_scene_id)
    room.setdefault('objects', {})
    room.setdefault('visible_remote_objects', {})
    observation = {
        'episode_id': episode_id,
        'step_id': obs_info.get('step_id'),
        'physical_scene_id': physical_scene_id,
        'visual_summary': summary,
        'visible_objects': list(obs_info.get('visible_objects') or []),
        'position': obs_info.get('position'),
        'rotation': obs_info.get('rotation'),
    }
    added_observation = _stm2_append_limited_unique(self, room.setdefault('observations', []), observation, self.max_observations_per_room, log_tag='room_observation')
    if added_observation:
        room['visit_count'] = int(room.get('visit_count', 0)) + 1
        room['last_seen_episode'] = episode_id
        if room.get('first_seen_episode') is None:
            room['first_seen_episode'] = episode_id
        room['confidence'] = min(1.0, float(room.get('confidence', 0.5)) + confidence_boost)
    for raw in obs_info.get('visible_objects') or []:
        obj = normalize_object_name(raw, context=summary)
        if not is_valid_object_name(obj):
            logging.info('TOPO_MEMORY_CLEANUP_REMOVE_ROOM_AS_OBJECT room_id=%s object_name=%s', room.get('room_id'), obj)
            continue
        if is_negated_object(obj, summary) or _is_instructional_target_mention(obj, summary):
            logging.info('TOPO_MEMORY_CLEANUP_REMOVE_NEGATED_OBJECT room_id=%s object_name=%s', room.get('room_id'), obj)
            continue
        remote_visible = is_remote_visible_context(room.get('room_name'), summary, obj)
        if remote_visible and not bool(getattr(self, 'merge_remote_visible_into_in_room', False)):
            self._update_remote_visible_object(room, obj, obs_info)
        else:
            self._update_object(room, obj, obs_info, success=False)
            if remote_visible:
                logging.info('TOPO_MEMORY_REMOTE_MERGED_INTO_IN_ROOM room_id=%s object_name=%s', room.get('room_id'), obj)


def _stm2_link_remote_visible_objects(self, room_id):
    room = self.memory.get('rooms', {}).get(room_id)
    if not room:
        return
    room_name = room.get('room_name')
    for nb in self.get_neighbor_rooms(room_id):
        observer = self.memory.get('rooms', {}).get(nb)
        if not observer:
            continue
        for obj, entry in observer.setdefault('visible_remote_objects', {}).items():
            if normalize_room_name(entry.get('likely_room_name')) == room_name and not entry.get('likely_room_id'):
                entry['likely_room_id'] = room_id
                entry['confidence'] = min(0.85, float(entry.get('confidence', 0.45)) + 0.10)
                logging.info('TOPO_MEMORY_REMOTE_OBJECT_LINKED observer_room_id=%s object_name=%s likely_room_id=%s', nb, obj, room_id)


def _stm2_update_room_edge(self, prev_room_id, curr_room_id, transition_info):
    prev_room = self.memory.get('rooms', {}).get(prev_room_id)
    curr_room = self.memory.get('rooms', {}).get(curr_room_id)
    if not _stm_room_is_confirmed(self, prev_room) or not _stm_room_is_confirmed(self, curr_room):
        return None
    if _stm2_scope_enabled(self):
        physical_scene_id = _stm2_physical_scene_id(self, transition_info)
        if str(prev_room.get('physical_scene_id') or physical_scene_id) != physical_scene_id:
            return None
        if str(curr_room.get('physical_scene_id') or physical_scene_id) != physical_scene_id:
            return None
    edge = SceneTopoMemoryManager._stm2_previous_update_room_edge(self, prev_room_id, curr_room_id, transition_info)
    if edge:
        physical_scene_id = _stm2_physical_scene_id(self, transition_info)
        edge.setdefault('physical_scene_id', physical_scene_id)
        self.link_remote_visible_objects(prev_room_id)
        self.link_remote_visible_objects(curr_room_id)
        edge_obs = edge.setdefault('transition_observations', [])
        deduped = []
        seen = set()
        for item in edge_obs:
            key = (item.get('episode_id'), item.get('step_id'))
            if key in seen and key != (None, None):
                logging.info('TOPO_MEMORY_CLEANUP_DEDUP kind=transition episode_id=%s step_id=%s', key[0], key[1])
                continue
            seen.add(key)
            deduped.append(item)
        edge['transition_observations'] = deduped[-20:]
    return edge


def _stm2_remote_navigation_prior(self, target, current_room_id, observer_room, remote_obj, room_path):
    observer_name = observer_room.get('room_name')
    likely_name = remote_obj.get('likely_room_name') or infer_likely_remote_room(target, '')
    viewpoints = remote_obj.get('viewpoints') or []
    hint = viewpoints[-1].get('navigation_hint') if viewpoints else ''
    if current_room_id == observer_room.get('room_id'):
        return 'The target %s was visible from this %s through a doorway/opening, likely inside a %s. Move through the doorway/opening toward the %s. %s' % (target, observer_name, likely_name, likely_name, hint)
    if current_room_id and room_path:
        names = [self.memory['rooms'][rid]['room_name'] for rid in room_path if rid in self.memory.get('rooms', {})]
        return 'The target %s was visible from a remembered %s through a doorway/opening, likely inside a %s. Follow the remembered room path to the observer/target area: %s. %s' % (target, observer_name, likely_name, ' -> '.join(names), hint)
    if current_room_id:
        return 'The target %s was remotely visible from a remembered %s, likely inside a %s, but no reliable room path is known. Explore until a connected known transition is visible.' % (target, observer_name, likely_name)
    return 'The target %s has remote-visible memory, likely inside a %s, but the current room is not localized. Continue normal exploration until localization is reliable.' % (target, likely_name)


def _stm2_retrieve_target_memory(self, target_object, current_room=None):
    target = normalize_object_name(target_object)
    in_room_candidates = []
    remote_candidates = []
    for room_id, room in self.memory.get('rooms', {}).items():
        room.setdefault('visible_remote_objects', {})
        confirmed = _stm_room_is_confirmed(self, room)
        obj = room.get('objects', {}).get(target)
        if obj:
            if target == 'toilet' and room.get('room_name') not in ['bathroom'] and not obj.get('success_records'):
                obj = None
            if obj:
                score = float(obj.get('confidence', 0.0)) + 0.03 * int(obj.get('seen_count', 0)) + 0.20 * len(obj.get('success_records', [])) + (0.20 if confirmed else 0.0)
                in_room_candidates.append((score, room, obj))
        remote = room.get('visible_remote_objects', {}).get(target)
        if remote:
            score = float(remote.get('confidence', 0.0)) + 0.02 * int(remote.get('seen_count', 0)) + (0.12 if confirmed else 0.0) + (0.08 if remote.get('likely_room_id') else 0.0)
            remote_candidates.append((score, room, remote))
    if in_room_candidates:
        in_room_candidates.sort(key=lambda x: x[0], reverse=True)
        best_score, best_room, best_obj = in_room_candidates[0]
        current_room_id = current_room if current_room in self.memory.get('rooms', {}) else None
        room_path = None
        if current_room_id and current_room_id != best_room['room_id']:
            room_path = self.find_room_path(current_room_id, best_room['room_id'])
        prior = self._build_navigation_prior(target, current_room_id, best_room, best_obj, room_path)
        if remote_candidates:
            prior += ' Additional remote-visible evidence also exists, but confirmed in-room memory has priority.'
        return {
            'found_memory': True,
            'relation': 'in_room',
            'target_room_id': best_room.get('room_id'),
            'target_room_name': best_room.get('room_name'),
            'object_memory': best_obj,
            'room_path': room_path,
            'navigation_prior': prior,
            'confidence': min(1.0, max(0.0, best_score)),
        }
    if remote_candidates:
        remote_candidates.sort(key=lambda x: x[0], reverse=True)
        best_score, observer_room, remote_obj = remote_candidates[0]
        current_room_id = current_room if current_room in self.memory.get('rooms', {}) else None
        target_room_id = remote_obj.get('likely_room_id')
        route_goal = target_room_id or observer_room.get('room_id')
        room_path = None
        if current_room_id and route_goal and current_room_id != route_goal:
            room_path = self.find_room_path(current_room_id, route_goal)
        prior = self._stm2_remote_navigation_prior(target, current_room_id, observer_room, remote_obj, room_path)
        logging.info('TOPO_MEMORY_REMOTE_OBJECT_USED_FOR_RETRIEVAL object_name=%s observer_room_id=%s likely_room_id=%s', target, observer_room.get('room_id'), target_room_id)
        return {
            'found_memory': True,
            'relation': 'visible_remote',
            'observer_room_id': observer_room.get('room_id'),
            'target_room_id': target_room_id,
            'target_room_name': remote_obj.get('likely_room_name') or infer_likely_remote_room(target, ''),
            'object_memory': remote_obj,
            'room_path': room_path,
            'navigation_prior': prior,
            'confidence': min(0.85, max(0.0, best_score)),
        }
    return {
        'found_memory': False,
        'target_room_id': None,
        'target_room_name': None,
        'object_memory': None,
        'room_path': None,
        'navigation_prior': 'No reliable target memory is available for %s.' % target,
        'confidence': 0.0,
    }


def _stm2_dedupe_list(items):
    result = []
    seen = set()
    removed = 0
    for item in items or []:
        key = (item.get('episode_id'), item.get('step_id')) if isinstance(item, dict) else (None, None)
        if key != (None, None) and key in seen:
            removed += 1
            continue
        seen.add(key)
        result.append(item)
    return result, removed


def _stm2_cleanup_memory_schema(self):
    if self.memory is None:
        return
    self.memory.setdefault('rooms', {})
    self.memory.setdefault('room_edges', {})
    self.memory.setdefault('episode_history', [])
    self.memory.setdefault('tentative_rooms', {})
    for room_id, room in self.memory.get('rooms', {}).items():
        room.setdefault('objects', {})
        room.setdefault('visible_remote_objects', {})
        obs, removed = _stm2_dedupe_list(room.get('observations', []))
        if removed:
            logging.info('TOPO_MEMORY_CLEANUP_DEDUP kind=room_observation room_id=%s count=%d', room_id, removed)
        room['observations'] = obs[-self.max_observations_per_room:]
        for obj in list(room.get('objects', {}).keys()):
            entry = room['objects'].get(obj) or {}
            norm_obj = normalize_object_name(entry.get('object_name') or obj)
            if not is_valid_object_name(norm_obj):
                room['objects'].pop(obj, None)
                logging.info('TOPO_MEMORY_CLEANUP_REMOVE_ROOM_AS_OBJECT room_id=%s object_name=%s', room_id, norm_obj)
                continue
            kept = []
            moved = []
            for vp in entry.get('viewpoints', []) or []:
                summary = vp.get('visual_summary') or ''
                if is_negated_object(norm_obj, summary):
                    logging.info('TOPO_MEMORY_CLEANUP_REMOVE_NEGATED_OBJECT room_id=%s object_name=%s', room_id, norm_obj)
                    continue
                if is_remote_visible_context(room.get('room_name'), summary, norm_obj) and not bool(getattr(self, 'merge_remote_visible_into_in_room', False)):
                    moved.append(vp)
                    continue
                kept.append(vp)
            kept, removed = _stm2_dedupe_list(kept)
            if removed:
                logging.info('TOPO_MEMORY_CLEANUP_DEDUP kind=object_viewpoint room_id=%s object_name=%s count=%d', room_id, norm_obj, removed)
            for vp in moved:
                info = {
                    'episode_id': vp.get('episode_id'),
                    'step_id': vp.get('step_id'),
                    'position': vp.get('position'),
                    'rotation': vp.get('rotation'),
                    'visual_summary': vp.get('visual_summary'),
                }
                self._update_remote_visible_object(room, norm_obj, info)
                logging.info('TOPO_MEMORY_CLEANUP_MOVE_TO_REMOTE_VISIBLE room_id=%s object_name=%s', room_id, norm_obj)
            entry['object_name'] = norm_obj
            entry['viewpoints'] = kept[-self.max_viewpoints_per_object:]
            entry['seen_count'] = min(int(entry.get('seen_count', len(kept))), len(entry['viewpoints']))
            if not entry['viewpoints'] and not entry.get('success_records'):
                room['objects'].pop(obj, None)
        for obj in list(room.get('visible_remote_objects', {}).keys()):
            entry = room['visible_remote_objects'].get(obj) or {}
            norm_obj = normalize_object_name(entry.get('object_name') or obj)
            if not is_valid_object_name(norm_obj):
                room['visible_remote_objects'].pop(obj, None)
                logging.info('TOPO_MEMORY_CLEANUP_REMOVE_ROOM_AS_OBJECT room_id=%s object_name=%s', room_id, norm_obj)
                continue
            kept = []
            for vp in entry.get('viewpoints', []) or []:
                if not is_negated_object(norm_obj, vp.get('visual_summary') or ''):
                    kept.append(vp)
            kept, removed = _stm2_dedupe_list(kept)
            if removed:
                logging.info('TOPO_MEMORY_CLEANUP_DEDUP kind=remote_viewpoint room_id=%s object_name=%s count=%d', room_id, norm_obj, removed)
            entry['object_name'] = norm_obj
            entry['viewpoints'] = kept[-self.max_viewpoints_per_object:]
            entry['seen_count'] = min(int(entry.get('seen_count', len(kept))), len(entry['viewpoints']))
            entry.setdefault('observer_room_id', room_id)
            entry.setdefault('likely_room_name', infer_likely_remote_room(norm_obj, ''))
            if not entry['viewpoints']:
                room['visible_remote_objects'].pop(obj, None)
    for edge in self.memory.get('room_edges', {}).values():
        items, removed = _stm2_dedupe_list(edge.get('transition_observations', []))
        if removed:
            logging.info('TOPO_MEMORY_CLEANUP_DEDUP kind=transition edge_id=%s count=%d', edge.get('edge_id'), removed)
        edge['transition_observations'] = items[-20:]


def _stm2_load_or_create_memory(self):
    data = SceneTopoMemoryManager._stm2_previous_load_or_create_memory(self)
    self.cleanup_memory_schema()
    return data


def _stm2_save_memory(self):
    self.cleanup_memory_schema()
    return SceneTopoMemoryManager._stm2_previous_save_memory(self)


def _stm_tentative_key(obs_info):
    room_name = normalize_room_name(obs_info.get('room_name') or 'unknown room')
    prev = obs_info.get('prev_room_id') or 'no_prev'
    return room_name + '|from|' + str(prev)


HOMEOMORPHIC_TRANSITION_ROOMS = set([
    'corridor', 'hallway', 'hall', 'entryway', 'unknown room',
])


def _homeo_room_role(room_name):
    room = normalize_room_name(room_name)
    if room in HOMEOMORPHIC_TRANSITION_ROOMS:
        return 'transition'
    return room or 'unknown room'


def _homeo_contracted_roles(roles):
    contracted = []
    for role in roles or []:
        role = role or 'unknown room'
        if role == 'transition' and contracted and contracted[-1] == 'transition':
            continue
        if contracted and contracted[-1] == role:
            continue
        contracted.append(role)
    return contracted


def _homeo_transition_contraction_enabled(self):
    return bool(getattr(self, 'homeomorphic_transition_contraction_enabled', True))


def _homeo_path_role(self, room_name):
    return _homeo_room_role(room_name) if _homeo_transition_contraction_enabled(self) else (normalize_room_name(room_name) or 'unknown room')


def _homeo_path_skeleton(self, path):
    rooms = self.memory.get('rooms', {}) if self.memory else {}
    roles = [_homeo_path_role(self, (rooms.get(rid) or {}).get('room_name')) for rid in (path or [])]
    return _homeo_contracted_roles(roles) if _homeo_transition_contraction_enabled(self) else roles


def _homeo_room_degree(self, room_id):
    try:
        return len(set(self.get_neighbor_rooms(room_id)))
    except Exception:
        return 0


def _homeo_degree_bucket(degree):
    degree = int(degree or 0)
    if degree <= 1:
        return 'leaf'
    if degree == 2:
        return 'linear'
    if degree == 3:
        return 'branch'
    return 'hub'


def _homeo_is_suppressible_transition(self, room_id, anchors=None):
    if not _homeo_transition_contraction_enabled(self):
        return False
    anchors = set(anchors or [])
    if room_id in anchors:
        return False
    rooms = self.memory.get('rooms', {}) if self.memory else {}
    room = rooms.get(room_id) or {}
    return _homeo_room_role(room.get('room_name')) == 'transition' and _homeo_room_degree(self, room_id) == 2


def _homeo_follow_transition_chain(self, start_room_id, prev_room_id, blocked=None, max_hops=8):
    blocked = set(blocked or [])
    rooms = self.memory.get('rooms', {}) if self.memory else {}
    cur = start_room_id
    prev = prev_room_id
    hops = 0
    while cur in rooms and cur not in blocked and _homeo_is_suppressible_transition(self, cur) and hops < max_hops:
        nbs = [x for x in self.get_neighbor_rooms(cur) if x != prev]
        if len(nbs) != 1:
            break
        prev, cur = cur, nbs[0]
        hops += 1
    room = rooms.get(cur) or {}
    return {
        'room_id': cur,
        'role': _homeo_room_role(room.get('room_name')),
        'degree_bucket': _homeo_degree_bucket(_homeo_room_degree(self, cur)),
        'hops': hops,
    }


def _homeo_graph_path_signature(self, path, root_room_id=None, target_room_id=None):
    """Contract degree-2 transition rooms and describe the rooted route graph."""
    rooms = self.memory.get('rooms', {}) if self.memory else {}
    path = [rid for rid in (path or []) if rid in rooms]
    deduped = []
    for rid in path:
        if rid and (not deduped or deduped[-1] != rid):
            deduped.append(rid)
    path = deduped
    if not path:
        return {
            'roles': [],
            'node_labels': [],
            'edge_labels': [],
            'branch_labels': [],
            'root_neighbor_roles': [],
            'target_neighbor_roles': [],
            'transition_counts': [],
        }

    anchors = set(x for x in [root_room_id or path[0], target_room_id or path[-1]] if x)
    contracted = []
    pending_transitions = 0
    for rid in path:
        if _homeo_is_suppressible_transition(self, rid, anchors=anchors):
            pending_transitions += 1
            continue
        room = rooms.get(rid) or {}
        degree = _homeo_room_degree(self, rid)
        node = {
            'room_id': rid,
            'role': _homeo_room_role(room.get('room_name')),
            'degree': degree,
            'degree_bucket': _homeo_degree_bucket(degree),
            'transition_after_prev': pending_transitions,
        }
        contracted.append(node)
        pending_transitions = 0
    if pending_transitions and contracted:
        contracted[-1]['transition_after_next'] = int(contracted[-1].get('transition_after_next', 0)) + pending_transitions
    if not contracted:
        rid = path[0]
        room = rooms.get(rid) or {}
        degree = _homeo_room_degree(self, rid)
        contracted.append({
            'room_id': rid,
            'role': _homeo_room_role(room.get('room_name')),
            'degree': degree,
            'degree_bucket': _homeo_degree_bucket(degree),
            'transition_after_prev': 0,
        })

    roles = [n['role'] for n in contracted]
    node_labels = ['%s:%s' % (n['role'], n['degree_bucket']) for n in contracted]
    edge_labels = []
    for i in range(len(contracted) - 1):
        trans = int(contracted[i + 1].get('transition_after_prev', 0))
        edge_labels.append('%s->%s:t%d' % (contracted[i]['role'], contracted[i + 1]['role'], trans))

    path_set = set(path)
    branch_labels = []
    root_neighbor_roles = []
    target_neighbor_roles = []
    for idx, node in enumerate(contracted):
        rid = node['room_id']
        local_neighbors = []
        for nb in self.get_neighbor_rooms(rid):
            if nb in path_set:
                continue
            end = _homeo_follow_transition_chain(self, nb, rid, blocked=path_set)
            label = '%s->%s:%s' % (node['role'], end['role'], end['degree_bucket'])
            local_neighbors.append(end['role'])
            branch_labels.append(label)
        if idx == 0:
            if len(contracted) > 1:
                root_neighbor_roles.append(contracted[1]['role'])
            root_neighbor_roles.extend(local_neighbors)
        if idx == len(contracted) - 1:
            if len(contracted) > 1:
                target_neighbor_roles.append(contracted[-2]['role'])
            target_neighbor_roles.extend(local_neighbors)

    return {
        'roles': roles,
        'node_labels': node_labels,
        'edge_labels': sorted(set(edge_labels)),
        'branch_labels': sorted(set(branch_labels)),
        'root_neighbor_roles': sorted(set(root_neighbor_roles)),
        'target_neighbor_roles': sorted(set(target_neighbor_roles)),
        'transition_counts': [int(n.get('transition_after_prev', 0)) for n in contracted],
    }


def _homeo_jaccard_similarity(a, b):
    a = set(a or [])
    b = set(b or [])
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _homeo_graph_signature_similarity(a, b):
    if not a or not b:
        return 0.0
    role_sim = _homeo_skeleton_similarity(a.get('roles') or [], b.get('roles') or [])
    node_sim = _homeo_jaccard_similarity(a.get('node_labels'), b.get('node_labels'))
    edge_sim = _homeo_jaccard_similarity(a.get('edge_labels'), b.get('edge_labels'))
    branch_sim = _homeo_jaccard_similarity(a.get('branch_labels'), b.get('branch_labels'))
    root_sim = _homeo_jaccard_similarity(a.get('root_neighbor_roles'), b.get('root_neighbor_roles'))
    target_sim = _homeo_jaccard_similarity(a.get('target_neighbor_roles'), b.get('target_neighbor_roles'))
    return max(0.0, min(1.0,
        0.30 * role_sim +
        0.20 * edge_sim +
        0.20 * branch_sim +
        0.15 * root_sim +
        0.10 * target_sim +
        0.05 * node_sim
    ))


def _homeo_next_hop_info(self, path):
    rooms = self.memory.get('rooms', {}) if self.memory else {}
    info = {
        'next_room_id': None,
        'next_room_name': None,
        'next_room_role': None,
        'next_skeleton_role': None,
        'requires_next_hop_match': False,
    }
    if not path or len(path) <= 1:
        return info

    next_room_id = path[1]
    next_room = rooms.get(next_room_id) or {}
    next_room_name = next_room.get('room_name') or next_room_id
    skeleton = _homeo_path_skeleton(self, path)
    next_skeleton_role = skeleton[1] if len(skeleton) > 1 else _homeo_room_role(next_room_name)
    info.update({
        'next_room_id': next_room_id,
        'next_room_name': next_room_name,
        'next_room_role': _homeo_path_role(self, next_room_name),
        'next_skeleton_role': next_skeleton_role,
        'requires_next_hop_match': True,
    })
    return info


def _homeo_edge_confidence(self, path):
    if not path or len(path) <= 1:
        return 1.0
    values = []
    edges = self.memory.get('room_edges', {}) if self.memory else {}
    for a, b in zip(path[:-1], path[1:]):
        edge_id = '--'.join(sorted([str(a), str(b)]))
        edge = edges.get(edge_id) or {}
        values.append(float(edge.get('confidence', 0.5)))
    return sum(values) / float(len(values)) if values else 0.0


def _scene_scoped_get_neighbor_rooms(self, room_id):
    if not room_id:
        return []
    room = self.memory.get('rooms', {}).get(room_id)
    physical_scene_id = str((room or {}).get('physical_scene_id') or getattr(self, 'current_physical_scene_id', '') or '')
    neighbors = []
    for edge in self.memory.get('room_edges', {}).values():
        if _stm2_scope_enabled(self):
            edge_scene = str(edge.get('physical_scene_id') or '')
            if physical_scene_id and edge_scene and edge_scene != physical_scene_id:
                continue
        a = edge.get('room_a')
        b = edge.get('room_b')
        nb = None
        if a == room_id:
            nb = b
        elif b == room_id:
            nb = a
        if not nb:
            continue
        nb_room = self.memory.get('rooms', {}).get(nb)
        if _stm2_scope_enabled(self) and physical_scene_id:
            nb_scene = str((nb_room or {}).get('physical_scene_id') or '')
            if nb_scene and nb_scene != physical_scene_id:
                continue
        neighbors.append(nb)
    return neighbors


def _scene_scoped_find_room_path(self, source_room_id, target_room_id):
    if not source_room_id or not target_room_id:
        return None
    rooms = self.memory.get('rooms', {})
    if source_room_id not in rooms or target_room_id not in rooms:
        return None
    if _stm2_scope_enabled(self):
        source_scene = str((rooms.get(source_room_id) or {}).get('physical_scene_id') or '')
        target_scene = str((rooms.get(target_room_id) or {}).get('physical_scene_id') or '')
        if source_scene and target_scene and source_scene != target_scene:
            return None
    q = deque([(source_room_id, [source_room_id])])
    seen = {source_room_id}
    while q:
        room_id, path = q.popleft()
        if room_id == target_room_id:
            return path
        for nb in self.get_neighbor_rooms(room_id):
            if nb not in seen:
                seen.add(nb)
                q.append((nb, path + [nb]))
    return None


def _homeo_edit_distance(a, b):
    a = list(a or [])
    b = list(b or [])
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        cur = [i]
        for j, y in enumerate(b, start=1):
            cur.append(min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (0 if x == y else 1),
            ))
        prev = cur
    return prev[-1]


def _homeo_skeleton_similarity(a, b):
    a = list(a or [])
    b = list(b or [])
    denom = float(max(len(a), len(b), 1))
    return max(0.0, 1.0 - _homeo_edit_distance(a, b) / denom)


def _homeo_success_skeletons(obj):
    out = []
    for record in (obj or {}).get('success_records') or []:
        skeleton = record.get('path_skeleton')
        if isinstance(skeleton, list) and skeleton:
            out.append([str(x) for x in skeleton])
    return out


def _homeo_success_signatures(obj):
    out = []
    for record in (obj or {}).get('success_records') or []:
        sig = record.get('homeomorphic_signature')
        if isinstance(sig, dict) and sig.get('roles'):
            out.append(sig)
    return out


def _homeo_efficiency_topology_prior(self, current_room_id, target_room_id, target_object, obj):
    rooms = self.memory.get('rooms', {}) if self.memory else {}
    success_skeletons = _homeo_success_skeletons(obj)
    success_signatures = _homeo_success_signatures(obj)
    graph_enabled = bool(getattr(self, 'homeomorphic_graph_skeleton_enabled', False))
    loc = getattr(self, 'current_localization', {}) or {}
    loc_conf = float(loc.get('confidence') or getattr(self, 'current_localization_confidence', 0.0) or 0.0)
    min_loc_conf = float(getattr(self, 'homeomorphic_efficiency_min_localization_confidence', 0.75))
    min_path_conf = float(getattr(self, 'homeomorphic_efficiency_min_path_confidence', 0.65))
    max_skeleton_len = int(getattr(self, 'homeomorphic_efficiency_max_skeleton_len', 4))
    length_tau = max(0.1, float(getattr(self, 'homeomorphic_efficiency_length_tau', 2.0)))
    require_success = bool(getattr(self, 'homeomorphic_efficiency_require_success', True))
    match_success = bool(getattr(self, 'homeomorphic_match_success_enabled', True))

    base = {
        'score': 0.0,
        'path': None,
        'path_skeleton': [],
        'matched_success_skeleton': [],
        'homeomorphic_signature': {},
        'matched_homeomorphic_signature': {},
        'homeomorphic_graph_enabled': graph_enabled,
        'homeomorphic_graph_similarity': 0.0,
        'path_confidence': 0.0,
        'localization_confidence': round(loc_conf, 4),
        'success_backed': bool(success_skeletons),
        'success_matching_enabled': match_success,
        'efficiency_prior': True,
        'next_hop_gate_mode': str(getattr(self, 'homeomorphic_next_hop_gate_mode', 'soft')).lower(),
        'next_hop_bonus': float(getattr(self, 'homeomorphic_next_hop_bonus', 0.16)),
        'next_hop_miss_penalty': float(getattr(self, 'homeomorphic_next_hop_miss_penalty', 0.08)),
    }
    if not current_room_id or current_room_id not in rooms or target_room_id not in rooms:
        base['reason'] = 'missing_current_or_target_room'
        return base
    if loc_conf < min_loc_conf:
        base['reason'] = 'low_localization_confidence'
        return base
    if require_success and not success_skeletons:
        base['reason'] = 'not_success_backed'
        return base

    if current_room_id == target_room_id:
        skeleton = _homeo_path_skeleton(self, [current_room_id])
        base.update({
            'score': 0.85,
            'path': [current_room_id],
            'path_skeleton': skeleton,
            'matched_success_skeleton': skeleton,
            'path_confidence': 1.0,
            'path_len': 1,
            'skeleton_len': len(skeleton),
            'reason': 'current_room_is_success_backed_target_room',
        })
        return base

    path = self.find_room_path(current_room_id, target_room_id)
    if not path:
        base['reason'] = 'disconnected_room_graph'
        return base

    skeleton = _homeo_path_skeleton(self, path)
    graph_signature = _homeo_graph_path_signature(self, path, current_room_id, target_room_id)
    path_conf = _homeo_edge_confidence(self, path)
    base.update({
        'path': path,
        'path_skeleton': skeleton,
        'homeomorphic_signature': graph_signature,
        'path_confidence': round(float(path_conf), 4),
        'path_len': len(path),
        'skeleton_len': len(skeleton),
    })
    base.update(_homeo_next_hop_info(self, path))
    if len(skeleton) > max_skeleton_len:
        base['reason'] = 'path_skeleton_too_long'
        return base
    if path_conf < min_path_conf:
        base['reason'] = 'low_path_confidence'
        return base

    best_success, best_sim, best_graph_signature, best_graph_sim = [], 0.0, {}, 0.0
    if match_success:
        for success_skeleton in success_skeletons:
            sim = _homeo_skeleton_similarity(skeleton, success_skeleton)
            if sim > best_sim:
                best_sim, best_success = sim, success_skeleton
        if graph_enabled:
            for success_signature in success_signatures:
                sim = _homeo_graph_signature_similarity(graph_signature, success_signature)
                if sim > best_graph_sim:
                    best_graph_sim, best_graph_signature = sim, success_signature
    alignment_sim = best_graph_sim if graph_enabled and success_signatures else best_sim
    length_score = math.exp(-max(0, len(skeleton) - 1) / length_tau)
    success_alignment = (0.5 + 0.5 * alignment_sim) if match_success else 1.0
    target_role = _homeo_room_role(rooms.get(target_room_id, {}).get('room_name'))
    likely_roles = set(_homeo_room_role(x) for x in likely_rooms_for_object(target_object))
    likely_bonus = 0.08 if target_role in likely_roles else 0.0
    score = path_conf * length_score * success_alignment + likely_bonus
    base.update({
        'score': max(0.0, min(1.0, score)),
        'matched_success_skeleton': best_success,
        'matched_homeomorphic_signature': best_graph_signature,
        'success_skeleton_similarity': round(float(best_sim), 4),
        'homeomorphic_graph_similarity': round(float(best_graph_sim), 4),
        'length_score': round(float(length_score), 4),
        'reason': ('success_backed_graph_skeleton_efficiency_prior' if graph_enabled else 'success_backed_short_path_efficiency_prior') if match_success else 'contracted_short_path_without_success_matching',
    })
    return base


def _homeo_topology_prior(self, current_room_id, target_room_id, target_object, obj):
    if bool(getattr(self, 'homeomorphic_efficiency_prior_enabled', False)):
        return _homeo_efficiency_topology_prior(self, current_room_id, target_room_id, target_object, obj)

    rooms = self.memory.get('rooms', {}) if self.memory else {}
    if not current_room_id or current_room_id not in rooms or target_room_id not in rooms:
        return {
            'score': 0.0,
            'path': None,
            'path_skeleton': [],
            'matched_success_skeleton': [],
            'path_confidence': 0.0,
            'reason': 'missing_current_or_target_room',
        }
    if current_room_id == target_room_id:
        skeleton = _homeo_path_skeleton(self, [current_room_id])
        return {
            'score': 0.75,
            'path': [current_room_id],
            'path_skeleton': skeleton,
            'matched_success_skeleton': skeleton,
            'path_confidence': 1.0,
            'reason': 'current_room_is_target_room',
        }

    path = self.find_room_path(current_room_id, target_room_id)
    if not path:
        return {
            'score': 0.0,
            'path': None,
            'path_skeleton': [],
            'matched_success_skeleton': [],
            'path_confidence': 0.0,
            'reason': 'disconnected_room_graph',
        }

    max_len = int(getattr(self, 'homeomorphic_max_path_len', 8))
    skeleton = _homeo_path_skeleton(self, path)
    path_conf = _homeo_edge_confidence(self, path)
    success_skeletons = _homeo_success_skeletons(obj)
    best_success = []
    best_sim = 0.0
    for success_skeleton in success_skeletons:
        sim = _homeo_skeleton_similarity(skeleton, success_skeleton)
        if sim > best_sim:
            best_sim = sim
            best_success = success_skeleton

    target_role = _homeo_room_role(rooms.get(target_room_id, {}).get('room_name'))
    likely_roles = set(_homeo_room_role(x) for x in likely_rooms_for_object(target_object))
    likely_bonus = 0.10 if target_role in likely_roles else 0.0
    length_penalty = 0.0 if len(path) <= max_len else min(0.25, 0.04 * (len(path) - max_len))
    if success_skeletons:
        score = 0.25 * path_conf + 0.60 * best_sim + likely_bonus - length_penalty
        reason = 'matched_success_path_skeleton'
    else:
        compactness = 1.0 / float(max(len(skeleton), 1))
        score = 0.45 * path_conf + 0.20 * compactness + likely_bonus - length_penalty
        reason = 'connected_contracted_path_without_success_skeleton'
    return {
        'score': max(0.0, min(1.0, score)),
        'path': path,
        'path_skeleton': skeleton,
        'matched_success_skeleton': best_success,
        'path_confidence': round(float(path_conf), 4),
        'reason': reason,
    }


def _homeo_append_prior_text(prior, topo):
    if not topo or float(topo.get('score') or 0.0) <= 0.0:
        return prior
    skeleton = ' -> '.join(topo.get('path_skeleton') or [])
    if not skeleton:
        return prior
    if topo.get('efficiency_prior'):
        next_role = topo.get('next_skeleton_role') or topo.get('next_room_role')
        next_room = topo.get('next_room_name') or next_role
        next_clause = ''
        if topo.get('requires_next_hop_match') and (next_room or next_role):
            next_clause = ' The next topological step is %s; apply it only when a candidate visibly leads toward that next step.' % (next_room or next_role)
        extra = (
            ' Efficiency-oriented topology prior: a success-backed short route skeleton is %s '
            '(path confidence %.2f).%s Prefer visible actions that follow this route only if current evidence supports it.'
        ) % (skeleton, float(topo.get('path_confidence') or 0.0), next_clause)
        return (prior or '') + extra
    extra = (
        ' Homeomorphism-inspired topology prior: after contracting corridor/hallway/transition rooms, '
        'the remembered route skeleton is %s; use it only as a soft connectivity prior.'
    ) % skeleton
    return (prior or '') + extra


def _homeo_update_after_success(self, target_object, final_observation, trajectory_info):
    room_id = SceneTopoMemoryManager._homeo_previous_update_after_success(self, target_object, final_observation, trajectory_info)
    target = normalize_object_name(target_object, context=str(final_observation or ''))
    room = self.memory.get('rooms', {}).get(room_id) if room_id else None
    obj = (room.get('objects') or {}).get(target) if room else None
    records = obj.get('success_records') if obj else None
    room_trajectory = []
    for rid in (trajectory_info or {}).get('room_trajectory') or []:
        if rid and (not room_trajectory or room_trajectory[-1] != rid):
            room_trajectory.append(rid)
    if records and room_trajectory:
        records[-1]['room_trajectory'] = room_trajectory[-12:]
        records[-1]['path_skeleton'] = _homeo_path_skeleton(self, room_trajectory)
        records[-1]['homeomorphic_signature'] = _homeo_graph_path_signature(
            self,
            room_trajectory,
            room_trajectory[0] if room_trajectory else None,
            room_trajectory[-1] if room_trajectory else None,
        )
        logging.info(
            'TOPO_MEMORY_HOMEOMORPHIC_SUCCESS_SKELETON object=%s skeleton=%s graph_roles=%s',
            target,
            '->'.join(records[-1]['path_skeleton']),
            '->'.join(records[-1].get('homeomorphic_signature', {}).get('roles', [])),
        )
    return room_id


def _homeo_retrieve_target_memory(self, target_object, current_room=None):
    if not bool(getattr(self, 'homeomorphic_prior_enabled', False)):
        return SceneTopoMemoryManager._homeo_previous_retrieve_target_memory(self, target_object, current_room=current_room)

    target = normalize_object_name(target_object)
    rooms = self.memory.get('rooms', {})
    current_room_id = current_room if current_room in rooms else None
    weight = float(getattr(self, 'homeomorphic_prior_weight', 0.12))
    disconnected_penalty = float(getattr(self, 'homeomorphic_disconnected_penalty', 0.0))
    in_room_candidates = []
    remote_candidates = []

    for room_id, room in rooms.items():
        room.setdefault('visible_remote_objects', {})
        confirmed = _stm_room_is_confirmed(self, room)
        obj = room.get('objects', {}).get(target)
        if obj:
            if target == 'toilet' and room.get('room_name') not in ['bathroom'] and not obj.get('success_records'):
                obj = None
            if obj:
                base_score = float(obj.get('confidence', 0.0)) + 0.03 * int(obj.get('seen_count', 0)) + 0.20 * len(obj.get('success_records', [])) + (0.20 if confirmed else 0.0)
                topo = _homeo_topology_prior(self, current_room_id, room.get('room_id'), target, obj)
                penalty = disconnected_penalty if current_room_id and topo.get('reason') == 'disconnected_room_graph' else 0.0
                final_score = base_score + weight * float(topo.get('score') or 0.0) - penalty
                in_room_candidates.append((final_score, base_score, room, obj, topo))
        remote = room.get('visible_remote_objects', {}).get(target)
        if remote:
            base_score = float(remote.get('confidence', 0.0)) + 0.02 * int(remote.get('seen_count', 0)) + (0.12 if confirmed else 0.0) + (0.08 if remote.get('likely_room_id') else 0.0)
            route_goal = remote.get('likely_room_id') or room.get('room_id')
            topo = _homeo_topology_prior(self, current_room_id, route_goal, target, remote)
            penalty = disconnected_penalty if current_room_id and topo.get('reason') == 'disconnected_room_graph' else 0.0
            final_score = base_score + weight * float(topo.get('score') or 0.0) - penalty
            remote_candidates.append((final_score, base_score, room, remote, topo))

    if in_room_candidates:
        in_room_candidates.sort(key=lambda x: x[0], reverse=True)
        final_score, base_score, best_room, best_obj, topo = in_room_candidates[0]
        room_path = topo.get('path')
        if current_room_id and current_room_id != best_room['room_id'] and not room_path:
            room_path = self.find_room_path(current_room_id, best_room['room_id'])
        prior = self._build_navigation_prior(target, current_room_id, best_room, best_obj, room_path)
        prior = _homeo_append_prior_text(prior, topo)
        if remote_candidates:
            prior += ' Additional remote-visible evidence also exists, but confirmed in-room memory has priority.'
        return {
            'found_memory': True,
            'relation': 'in_room',
            'target_room_id': best_room.get('room_id'),
            'target_room_name': best_room.get('room_name'),
            'object_memory': best_obj,
            'room_path': room_path,
            'navigation_prior': prior,
            'confidence': min(1.0, max(0.0, final_score)),
            'base_confidence': min(1.0, max(0.0, base_score)),
            'homeomorphic_topology': topo,
        }

    if remote_candidates:
        remote_candidates.sort(key=lambda x: x[0], reverse=True)
        final_score, base_score, observer_room, remote_obj, topo = remote_candidates[0]
        target_room_id = remote_obj.get('likely_room_id')
        room_path = topo.get('path')
        route_goal = target_room_id or observer_room.get('room_id')
        if current_room_id and route_goal and current_room_id != route_goal and not room_path:
            room_path = self.find_room_path(current_room_id, route_goal)
        prior = self._stm2_remote_navigation_prior(target, current_room_id, observer_room, remote_obj, room_path)
        prior = _homeo_append_prior_text(prior, topo)
        logging.info('TOPO_MEMORY_REMOTE_OBJECT_USED_FOR_RETRIEVAL object_name=%s observer_room_id=%s likely_room_id=%s', target, observer_room.get('room_id'), target_room_id)
        return {
            'found_memory': True,
            'relation': 'visible_remote',
            'observer_room_id': observer_room.get('room_id'),
            'target_room_id': target_room_id,
            'target_room_name': remote_obj.get('likely_room_name') or infer_likely_remote_room(target, ''),
            'object_memory': remote_obj,
            'room_path': room_path,
            'navigation_prior': prior,
            'confidence': min(0.85, max(0.0, final_score)),
            'base_confidence': min(0.85, max(0.0, base_score)),
            'homeomorphic_topology': topo,
        }

    return {
        'found_memory': False,
        'target_room_id': None,
        'target_room_name': None,
        'object_memory': None,
        'room_path': None,
        'navigation_prior': 'No reliable target memory is available for %s.' % target,
        'confidence': 0.0,
    }


if not hasattr(SceneTopoMemoryManager, '_stm2_previous_make_room'):
    SceneTopoMemoryManager._stm2_previous_make_room = SceneTopoMemoryManager._make_room
if not hasattr(SceneTopoMemoryManager, '_stm2_previous_observation_from_inputs'):
    SceneTopoMemoryManager._stm2_previous_observation_from_inputs = SceneTopoMemoryManager._observation_from_inputs
if not hasattr(SceneTopoMemoryManager, '_stm2_previous_update_room_edge'):
    SceneTopoMemoryManager._stm2_previous_update_room_edge = SceneTopoMemoryManager.update_room_edge
if not hasattr(SceneTopoMemoryManager, '_stm2_previous_load_or_create_memory'):
    SceneTopoMemoryManager._stm2_previous_load_or_create_memory = SceneTopoMemoryManager.load_or_create_memory
if not hasattr(SceneTopoMemoryManager, '_stm2_previous_save_memory'):
    SceneTopoMemoryManager._stm2_previous_save_memory = SceneTopoMemoryManager.save_memory
SceneTopoMemoryManager._make_room = _stm2_make_room
SceneTopoMemoryManager._observation_from_inputs = _stm2_observation_from_inputs
SceneTopoMemoryManager._score_room = _stm2_score_room
SceneTopoMemoryManager.localize_current_room = _stm2_localize_current_room
SceneTopoMemoryManager._update_object = _stm2_update_object
SceneTopoMemoryManager._update_remote_visible_object = _stm2_update_remote_visible_object
SceneTopoMemoryManager._update_room = _stm2_update_room
SceneTopoMemoryManager.link_remote_visible_objects = _stm2_link_remote_visible_objects
SceneTopoMemoryManager.update_room_edge = _stm2_update_room_edge
SceneTopoMemoryManager.retrieve_target_memory = _stm2_retrieve_target_memory
SceneTopoMemoryManager._stm2_remote_navigation_prior = _stm2_remote_navigation_prior
SceneTopoMemoryManager.cleanup_memory_schema = _stm2_cleanup_memory_schema
SceneTopoMemoryManager.load_or_create_memory = _stm2_load_or_create_memory
SceneTopoMemoryManager.save_memory = _stm2_save_memory
SceneTopoMemoryManager.is_valid_object_name = staticmethod(is_valid_object_name)
SceneTopoMemoryManager.is_negated_object = staticmethod(is_negated_object)
SceneTopoMemoryManager.is_remote_visible_context = staticmethod(is_remote_visible_context)
SceneTopoMemoryManager.infer_likely_remote_room = staticmethod(infer_likely_remote_room)

if not hasattr(SceneTopoMemoryManager, '_homeo_previous_update_after_success'):
    SceneTopoMemoryManager._homeo_previous_update_after_success = SceneTopoMemoryManager.update_after_success
if not hasattr(SceneTopoMemoryManager, '_homeo_previous_retrieve_target_memory'):
    SceneTopoMemoryManager._homeo_previous_retrieve_target_memory = SceneTopoMemoryManager.retrieve_target_memory
SceneTopoMemoryManager.update_after_success = _homeo_update_after_success
SceneTopoMemoryManager.retrieve_target_memory = _homeo_retrieve_target_memory
SceneTopoMemoryManager.get_neighbor_rooms = _scene_scoped_get_neighbor_rooms
SceneTopoMemoryManager.find_room_path = _scene_scoped_find_room_path


def _homeo_audit_route_match_cost(self, topology, obj):
    """Diagnostic-only raw versus canonical edit-cost timing.

    The function is invoked only when the explicit audit flag is enabled in
    the agent. It does not return a score to retrieval and cannot affect the
    online ranking or action.
    """
    topology = topology or {}
    path = list(topology.get('path') or [])
    canonical = list(topology.get('path_skeleton') or [])
    records = list((obj or {}).get('success_records') or [])
    result = {
        'raw_match_ms': 0.0,
        'canonical_match_ms': 0.0,
        'success_route_candidates': len(records),
    }
    if not path or not records:
        return result
    rooms = self.memory.get('rooms', {}) if self.memory else {}
    raw_current = [normalize_room_name(rooms.get(rid, {}).get('room_name')) for rid in path]
    start = time.perf_counter()
    for record in records:
        raw_history = [
            normalize_room_name(rooms.get(rid, {}).get('room_name'))
            for rid in (record.get('room_trajectory') or [])
        ]
        if raw_history:
            _homeo_edit_distance(raw_current, raw_history)
    result['raw_match_ms'] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter()
    for record in records:
        skeleton = record.get('path_skeleton') or []
        if skeleton:
            _homeo_skeleton_similarity(canonical, skeleton)
    result['canonical_match_ms'] = (time.perf_counter() - start) * 1000.0
    return result


SceneTopoMemoryManager.audit_route_match_cost = _homeo_audit_route_match_cost
from .cross_scene_templates import install as _install_cross_scene_templates
_install_cross_scene_templates(SceneTopoMemoryManager)
