import re
from typing import Any, Dict

from .scene_topo_memory import normalize_object_name


def _room_names(memory, path):
    if not memory or not path:
        return []
    rooms = memory.memory.get('rooms', {}) if hasattr(memory, 'memory') else {}
    return [rooms[rid].get('room_name', rid) for rid in path if rid in rooms]


def build_scene_topo_memory_block(localization: Dict[str, Any], target_memory: Dict[str, Any], target_object: str, memory=None) -> str:
    target = normalize_object_name(target_object)
    loc = localization or {}
    tm = target_memory or {}
    if not tm.get('found_memory') and not loc.get('localized'):
        return '[Scene Topological Memory]\nNo reliable target memory is available for the current state. Use the original visual navigation strategy and continue updating the scene memory.'

    lines = ['[Scene Topological Memory]', '', 'Current localization:']
    lines.append('- localized: %s' % ('yes' if loc.get('localized') else 'no'))
    if loc.get('room_name'):
        lines.append('- current room: %s' % loc.get('room_name'))
    lines.append('- confidence: %.2f' % float(loc.get('confidence') or 0.0))
    lines.append('- reason: %s' % (loc.get('reason') or 'not localized'))
    lines.extend(['', 'Target memory:'])
    lines.append('- target object: %s' % target)
    lines.append('- found in memory: %s' % ('yes' if tm.get('found_memory') else 'no'))
    if tm.get('found_memory'):
        lines.append('- remembered target room: %s' % tm.get('target_room_name'))
        obj = tm.get('object_memory') or {}
        viewpoints = obj.get('viewpoints') or []
        if viewpoints:
            hint = viewpoints[-1].get('navigation_hint') or viewpoints[-1].get('visual_summary') or ''
            if hint:
                lines.append('- remembered object hint: %s' % hint)
        if tm.get('room_path'):
            lines.append('- remembered room path: %s' % ' -> '.join(_room_names(memory, tm.get('room_path'))))
        lines.extend(['', 'Navigation prior:', tm.get('navigation_prior') or 'Use remembered semantic topology as a soft prior.'])
    else:
        lines.extend(['', 'Navigation prior:', 'No target memory has been observed in this scene yet. Explore normally and update the memory when rooms and objects are observed.'])
    lines.extend(['', 'Important instruction:', 'This memory is only a soft prior. If current visual evidence contradicts the memory, prioritize the current observation.'])
    if target == 'toilet':
        lines.append('The target toilet is an object. Search for it inside bathroom/restroom areas; do not treat toilet as a room node.')
    return '\n'.join(lines)


def build_memory_bias_prompt(goal: str, target_memory: Dict[str, Any], localization: Dict[str, Any], num_actions: int) -> str:
    target = normalize_object_name(goal)
    loc_room = (localization or {}).get('room_name') or 'unknown room'
    prior = (target_memory or {}).get('navigation_prior') or ''
    target_room = (target_memory or {}).get('target_room_name') or 'unknown room'
    return (
        'You are a conservative navigation memory gate. The agent is navigating to %s.\n'
        'There are %d numbered red-arrow actions in the image. Action 0 means no memory override.\n'
        'Current localized room: %s. Remembered target room: %s.\n'
        'Memory prior: %s\n\n'
        'Choose a numbered action ONLY if the current image visibly supports the remembered prior, such as entering the next remembered room, hallway, bathroom, doorway, or searching the remembered target area.\n'
        'If no visible action clearly supports the memory prior, choose action 0 with confidence 0. Action 0 means keep the original policy action unchanged, not a turn-around command.\n'
        'Return STRICT JSON ONLY: {action: <int>, confidence: <0_to_1>, evidence: short visual evidence}.\n'
        'Do not choose stairs or closed doors. Current visual evidence has priority over memory.'
    ) % (target, max(0, int(num_actions) - 1), loc_room, target_room, prior)


def _normalize_candidate_descriptions(candidate_descriptions, num_actions: int) -> Dict[int, str]:
    if not candidate_descriptions:
        return {}
    result = {}
    if isinstance(candidate_descriptions, dict):
        numeric_items = []
        other_items = []
        for key, value in candidate_descriptions.items():
            text = value
            if isinstance(value, dict):
                text = value.get('description') or value.get('Explanation') or value.get('explanation') or value.get('reason') or value.get('Reason') or str(value)
            try:
                idx = int(key)
                numeric_items.append((idx, str(text)))
            except Exception:
                other_items.append((str(key), str(text)))
        for idx, text in numeric_items:
            if 1 <= idx <= num_actions:
                result[idx] = text
        if not result and other_items:
            for idx, (_, text) in enumerate(sorted(other_items), start=1):
                if idx <= num_actions:
                    result[idx] = text
    elif isinstance(candidate_descriptions, (list, tuple)):
        for idx, value in enumerate(candidate_descriptions, start=1):
            if idx > num_actions:
                break
            if isinstance(value, dict):
                value = value.get('description') or value.get('Explanation') or value.get('explanation') or value.get('reason') or value.get('Reason') or str(value)
            result[idx] = str(value)
    return result


def _words(text: str):
    return set(re.findall(r'[a-z][a-z0-9]+', str(text or '').lower().replace('_', ' ')))


def _homeo_next_hop_terms(topo: Dict[str, Any], target_room: str = '', target_object: str = ''):
    terms = []
    if not topo or not topo.get('efficiency_prior') or float(topo.get('score') or 0.0) <= 0.0:
        return terms
    for key in ['next_room_name', 'next_room_role', 'next_skeleton_role']:
        value = str(topo.get(key) or '').strip().lower()
        if value and value not in terms:
            terms.append(value)

    roles = set(terms)
    if 'transition' in roles or any(x in roles for x in ['corridor', 'hallway', 'hall', 'entryway']):
        terms.extend(['door', 'doorway', 'hallway', 'corridor', 'passage', 'open passage', 'exit'])
    if 'bathroom' in roles or str(target_room or '').lower() == 'bathroom':
        terms.extend(['bathroom', 'restroom', 'washroom', 'sink', 'toilet'])
    if str(target_object or '').lower() == 'toilet':
        terms.extend(['bathroom', 'restroom', 'washroom', 'toilet', 'sink'])

    seen = set()
    deduped = []
    for term in terms:
        term = str(term or '').strip().lower()
        if term and term not in seen:
            seen.add(term)
            deduped.append(term)
    return deduped


def compute_candidate_memory_bias(candidate_descriptions, target_memory: Dict[str, Any], localization: Dict[str, Any], num_actions: int, min_confidence: float = 0.68) -> Dict[str, Any]:
    '''Deterministically select a memory-supported candidate action. Action 0 means no memory override.'''
    if not target_memory or not target_memory.get('found_memory') or not localization or not localization.get('localized'):
        return {'action': 0, 'confidence': 0.0, 'evidence': 'memory unavailable or current room unlocalized', 'scores': {}}
    descriptions = _normalize_candidate_descriptions(candidate_descriptions, max(0, int(num_actions)))
    if not descriptions:
        return {'action': 0, 'confidence': 0.0, 'evidence': 'no candidate descriptions available', 'scores': {}}

    target_room = str(target_memory.get('target_room_name') or '').lower()
    object_memory = target_memory.get('object_memory') or {}
    target_object = str(object_memory.get('object_name') or '').lower()
    prior = str(target_memory.get('navigation_prior') or '').lower()
    topo = target_memory.get('homeomorphic_topology') or {}
    homeo_mode = str(topo.get('next_hop_gate_mode') or 'soft').lower()
    homeo_next_required = bool(topo.get('requires_next_hop_match')) and float(topo.get('score') or 0.0) > 0.0 and homeo_mode != 'off'
    homeo_bonus = max(0.0, float(topo.get('next_hop_bonus') or 0.16))
    homeo_miss_penalty = max(0.0, float(topo.get('next_hop_miss_penalty') or 0.08))
    homeo_terms = _homeo_next_hop_terms(topo, target_room=target_room, target_object=target_object)
    homeo_words = set()
    for term in homeo_terms:
        homeo_words |= _words(term)
    object_hint = ''
    viewpoints = object_memory.get('viewpoints') or []
    if viewpoints:
        object_hint = str(viewpoints[-1].get('navigation_hint') or viewpoints[-1].get('visual_summary') or '').lower()

    positive_phrases = []
    # When a homeomorphic route is active, do not let the full prior text
    # broadly reward generic words; only the explicit next hop may support it.
    prior_for_words = '' if homeo_next_required else prior
    for text in [target_room, target_object, prior_for_words, object_hint]:
        if text:
            positive_phrases.extend([p for p in re.split(r'[,.;:\\-]| -> ', text) if p.strip()])
    positive_phrases.extend(homeo_terms)
    if target_room and target_room != str((localization or {}).get('room_name') or '').lower():
        positive_phrases.extend(['door', 'doorway', 'hallway', 'corridor', 'open passage', 'exit'])
    if target_object == 'toilet':
        positive_phrases.extend(['bathroom', 'restroom', 'washroom', 'toilet', 'sink'])

    positive_words = set()
    for phrase in positive_phrases:
        positive_words |= _words(phrase)
    positive_words -= {'the', 'and', 'with', 'room', 'target', 'remembered', 'previously', 'found'}
    negative_words = {'closed', 'blocked', 'wall', 'dead', 'deadend', 'stairs', 'staircase', 'downstairs', 'upstairs'}

    scores = {}
    best_action = 0
    best_score = 0.0
    best_evidence = ''
    for action, description in descriptions.items():
        words = _words(description)
        overlap = words & positive_words
        homeo_overlap = words & homeo_words
        score = 0.0
        desc_lower = str(description).lower()
        homeo_phrase_match = any(term and term in desc_lower for term in homeo_terms)
        target_visible_match = bool(target_object and target_object in desc_lower)
        homeo_next_match = bool(homeo_overlap or homeo_phrase_match or target_visible_match)
        if homeo_next_required and homeo_mode == 'strict' and not homeo_next_match:
            scores[int(action)] = {
                'score': 0.0,
                'overlap': sorted(overlap),
                'description': description,
                'topo_next_required': True,
                'topo_next_mode': homeo_mode,
                'topo_next_match': False,
                'topo_next_terms': homeo_terms,
            }
            continue
        if overlap:
            score += min(0.85, 0.18 * len(overlap))
        if homeo_next_required and homeo_next_match:
            score += min(homeo_bonus, 0.10 * max(len(homeo_overlap), 1))
        if target_room and target_room in desc_lower:
            score += 0.35
        if target_object and target_object in desc_lower:
            score += 0.45
        if any(term in desc_lower for term in ['open door', 'doorway', 'hallway', 'corridor', 'passage']):
            score += 0.12
        if words & negative_words:
            score -= 0.35
        if homeo_next_required and homeo_mode == 'soft' and not homeo_next_match:
            score -= homeo_miss_penalty
        score = max(0.0, min(1.0, score))
        scores[int(action)] = {
            'score': round(score, 4),
            'overlap': sorted(overlap),
            'description': description,
            'topo_next_required': bool(homeo_next_required),
            'topo_next_mode': homeo_mode if homeo_next_required else 'off',
            'topo_next_match': bool(homeo_next_match) if homeo_next_required else None,
            'topo_next_terms': homeo_terms if homeo_next_required else [],
        }
        if score > best_score:
            best_score = score
            best_action = int(action)
            best_evidence = description

    if best_score < float(min_confidence):
        if homeo_next_required:
            return {'action': 0, 'confidence': best_score, 'evidence': 'no candidate confidently matches the homeomorphic next hop', 'scores': scores}
        return {'action': 0, 'confidence': best_score, 'evidence': 'best deterministic memory score below threshold', 'scores': scores}
    return {'action': best_action, 'confidence': best_score, 'evidence': best_evidence, 'scores': scores}
