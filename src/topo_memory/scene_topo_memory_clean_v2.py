import heapq
import logging
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from topo_memory.scene_topo_memory import (
    SceneTopoMemoryManager as BaseSceneTopoMemoryManager,
    _as_list,
    _compact_summary,
    _keywords,
    _norm_text,
    _safe_pose,
    extract_room_name,
    extract_visible_objects as base_extract_visible_objects,
    infer_likely_remote_room as base_infer_likely_remote_room,
    is_valid_object_name as base_is_valid_object_name,
    likely_rooms_for_object,
    normalize_object_name,
    normalize_room_name,
)


TARGET_OBJECTS = {"chair", "toilet", "sofa", "bed", "plant", "tv screen"}
STRUCTURAL_OBJECTS = {"door", "doorway", "entrance", "opening", "wall", "window"}
CORRIDOR_ROOMS = {"corridor", "hallway", "staircase", "entryway"}
ROOM_OBJECT_PRIORS = {
    "living room": {"sofa", "tv screen", "chair", "plant", "table"},
    "dining room": {"chair", "table"},
    "bedroom": {"bed", "chair", "plant", "tv screen"},
    "bathroom": {"toilet", "sink", "bathtub", "shower"},
    "kitchen": {"cabinet", "counter", "sink", "table", "chair"},
}

OBJECT_ALIASES_V2 = {
    "tv": "tv screen",
    "television": "tv screen",
    "monitor screen": "tv screen",
    "tv monitor": "tv screen",
    "screen": "tv screen",
    "couch": "sofa",
    "potted plant": "plant",
    "houseplant": "plant",
    "green plant": "plant",
}

REMOTE_PHRASES = [
    "through the doorway",
    "through an open doorway",
    "through a doorway",
    "through the door",
    "through an open door",
    "through a door",
    "through an opening",
    "visible through",
    "revealing a",
    "reveals a",
    "room ahead",
    "in a room ahead",
    "adjacent room",
    "in an adjacent room",
    "another room",
    "in another room",
    "beyond the doorway",
    "past the doorway",
    "visible in the background",
    "in the background",
    "background living area",
    "view into",
    "view from a doorway into",
    "looking into",
    "in the distance through",
]

ACTION_MARKERS = [
    r"\bgo\s+to\b",
    r"\bsearch\s+for\b",
    r"\bmove\s+toward(?:s)?\b",
    r"\bnavigate\s+to\b",
    r"\baction\s*:",
    r"\bnumber\s*:",
]


def normalize_target_object_name(name: Any, context: str = "") -> str:
    obj = normalize_object_name(name, context=context)
    return OBJECT_ALIASES_V2.get(obj, obj)


def sanitize_visual_summary_for_memory(summary: str) -> str:
    text = str(summary or "")
    if not text.strip():
        return ""
    text = re.sub(r"```(?:json)?\s*\{[^`]*?\}\s*```", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"\{\s*[\"']?(?:Number|number|action|Action)[\"']?\s*:\s*[^{}]*\}", " ", text)
    marker = re.search("|".join(ACTION_MARKERS), text, flags=re.IGNORECASE)
    if marker:
        text = text[: marker.start()].rstrip(" ,;:-")
    text = re.sub(r"\b(?:Action|Number)\s*:\s*[^.;\n]*", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return text


def _target_alias_pattern() -> str:
    names = sorted(TARGET_OBJECTS | set(OBJECT_ALIASES_V2.keys()), key=len, reverse=True)
    return r"(?:" + "|".join(re.escape(x) for x in names) + r")"


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|;\s+", str(text or "")) if s.strip()]


def _objects_in_text(text: str) -> set:
    s = _norm_text(text)
    found = set()
    for name in TARGET_OBJECTS | set(OBJECT_ALIASES_V2.keys()):
        if re.search(r"\b" + re.escape(name) + r"s?\b", s):
            obj = normalize_target_object_name(name, context=s)
            if obj in TARGET_OBJECTS:
                found.add(obj)
    return found


def _is_positive_object_sentence(sentence: str, obj: str) -> bool:
    s = _norm_text(sentence)
    if any(k in s for k in [" no ", " not ", " without ", " none "]) or s.startswith("no "):
        return False
    aliases = [obj]
    if obj == "tv screen":
        aliases += ["tv", "television", "monitor screen", "tv monitor"]
    elif obj == "sofa":
        aliases += ["couch"]
    elif obj == "plant":
        aliases += ["potted plant", "houseplant"]
    if not any(re.search(r"\b" + re.escape(a) + r"s?\b", s) for a in aliases):
        return False
    return any(k in s for k in [" visible", " with ", " contains ", " containing ", " has ", " includes ", " revealing "])


def extract_negated_objects(summary: str) -> set:
    clean = sanitize_visual_summary_for_memory(summary)
    text = _norm_text(clean)
    if not text:
        return set()
    negated = set()
    alias_pat = _target_alias_pattern()

    for sent in _split_sentences(clean):
        s = _norm_text(sent)
        if not s:
            continue
        if re.search(r"\bno\s+(?:clearly\s+visible\s+|directly\s+visible\s+|any\s+)?target\s+objects?\b", s):
            negated |= TARGET_OBJECTS
            paren = re.search(r"\(([^)]*)\)", s)
            if paren:
                negated |= _objects_in_text(paren.group(1))
            continue
        if re.search(r"\bno\s+" + alias_pat + r"\s+or\s+other\s+target\s+objects?\b", s):
            negated |= TARGET_OBJECTS
            negated |= _objects_in_text(s)
            continue
        m = re.search(
            r"\bno\s+(?:clearly\s+visible\s+|directly\s+visible\s+|any\s+)?(.+?)(?:\s+(?:is|are)\s+)?(?:directly\s+|clearly\s+)?(?:visible|in\s+view|present|identifiable|in\s+the\s+current\s+field\s+of\s+view)\b",
            s,
        )
        if m:
            negated |= _objects_in_text(m.group(1))
            continue
        m = re.search(r"\bno\s+(?:clearly\s+visible\s+)?(.+)$", s)
        if m:
            negated |= _objects_in_text(m.group(1))
        for obj in TARGET_OBJECTS:
            aliases = [obj]
            if obj == "tv screen":
                aliases += ["tv", "television", "monitor screen", "tv monitor"]
            elif obj == "sofa":
                aliases += ["couch"]
            elif obj == "plant":
                aliases += ["potted plant", "houseplant"]
            for alias in aliases:
                if re.search(
                    r"\b" + re.escape(alias) + r"\b(?:\s+itself)?\s+(?:is|are)\s+not\s+(?:directly\s+|clearly\s+)?(?:visible|in\s+view|present|identifiable)",
                    s,
                ):
                    negated.add(obj)
                if re.search(r"\bwithout\s+(?:any\s+)?" + re.escape(alias) + r"s?\b", s):
                    negated.add(obj)

    for sent in _split_sentences(clean):
        for obj in list(negated):
            if _is_positive_object_sentence(sent, obj):
                negated.discard(obj)
    return negated


def is_negated_object(object_name, summary):
    obj = normalize_target_object_name(object_name, context=summary)
    if not obj:
        return False
    if obj in extract_negated_objects(summary):
        return True
    text = _norm_text(sanitize_visual_summary_for_memory(summary))
    if not text:
        return False
    aliases = [obj]
    if obj == "tv screen":
        aliases += ["tv", "television", "tv monitor", "monitor screen"]
    elif obj == "plant":
        aliases += ["potted plant", "houseplant"]
    elif obj == "sofa":
        aliases += ["couch"]
    for alias in aliases:
        p = re.escape(alias)
        patterns = [
            r"\bno\s+(?:clearly\s+visible\s+|any\s+)?" + p + r"s?\b",
            r"\b" + p + r"s?\s+(?:is|are)\s+not\s+(?:clearly\s+)?(?:visible|in\s+view|present|identifiable)\b",
            r"\bwithout\s+(?:any\s+)?" + p + r"s?\b",
        ]
        if any(re.search(pattern, text) for pattern in patterns):
            return True
    return False


def is_valid_object_name(object_name):
    obj = normalize_target_object_name(object_name)
    if not obj:
        return False
    return base_is_valid_object_name(obj)


def extract_visible_objects(text: Any) -> List[str]:
    clean = sanitize_visual_summary_for_memory(str(text or ""))
    negated = extract_negated_objects(clean)
    objects = []
    for obj in base_extract_visible_objects(clean):
        norm = normalize_target_object_name(obj, context=clean)
        if norm in negated:
            continue
        if is_valid_object_name(norm) and norm not in objects:
            objects.append(norm)
    return objects


def infer_likely_remote_room(object_name, visual_summary):
    clean = sanitize_visual_summary_for_memory(visual_summary)
    hinted = _object_area_hint(clean, normalize_target_object_name(object_name, context=clean))
    if hinted != "unknown room":
        return hinted
    return normalize_room_name(base_infer_likely_remote_room(object_name, clean))


def _object_aliases_for_relation(obj: str) -> List[str]:
    aliases = [obj]
    if obj == "tv screen":
        aliases += ["tv", "television", "monitor screen", "tv monitor"]
    elif obj == "sofa":
        aliases += ["couch"]
    elif obj == "plant":
        aliases += ["potted plant", "houseplant"]
    return aliases


def _contains_object(text: str, obj: str) -> bool:
    s = _norm_text(text)
    return any(re.search(r"\b" + re.escape(alias) + r"s?\b", s) for alias in _object_aliases_for_relation(obj))


def has_positive_object_evidence(object_name, clean_summary) -> bool:
    obj = normalize_target_object_name(object_name, context=clean_summary)
    text = _norm_text(sanitize_visual_summary_for_memory(clean_summary))
    if not obj or not text or is_negated_object(obj, text):
        return False
    if not _contains_object(text, obj):
        return False
    object_sentence = _sentence_with_object(text, obj)
    if not object_sentence:
        return False
    if is_negated_object(obj, object_sentence):
        return False
    aliases = r"(?:" + "|".join(re.escape(x) for x in _object_aliases_for_relation(obj)) + r")s?"
    positive_patterns = [
        r"\b" + aliases + r"\b[^.]{0,80}\b(?:visible|seen|present|inside|near|beside|behind|ahead|further back)\b",
        r"\b(?:visible|seen|present)\b[^.]{0,80}\b" + aliases + r"\b",
        r"\b(?:with|contains|containing|has|includes|reveals|revealing)\b[^.]{0,80}\b" + aliases + r"\b",
        r"\b" + aliases + r"\b[^.]{0,80}\b(?:is|are)\b[^.]{0,30}\b(?:visible|seen|present)\b",
    ]
    return any(re.search(pattern, object_sentence) for pattern in positive_patterns)


def _object_area_hint(text: str, obj: str) -> str:
    s = _norm_text(text)
    aliases = "|".join(re.escape(x) for x in _object_aliases_for_relation(obj))
    room_names = [
        ("living room", r"(?:living room|living area|lounge|sitting room)"),
        ("dining room", r"(?:dining room|dining area)"),
        ("bedroom", r"(?:bedroom|bed room|sleeping room)"),
        ("bathroom", r"(?:bathroom|restroom|washroom|toilet room)"),
        ("kitchen", r"(?:kitchen)"),
    ]
    for room_name, room_pat in room_names:
        patterns = [
            room_pat + r"[^.]{0,80}\b(?:" + aliases + r")s?\b",
            r"\b(?:" + aliases + r")s?\b[^.]{0,80}" + room_pat,
        ]
        if any(re.search(pattern, s) for pattern in patterns):
            return room_name
    return "unknown room"


def _sentence_with_object(text: str, obj: str) -> str:
    for sent in _split_sentences(text):
        if _contains_object(sent, obj):
            return _norm_text(sent)
    return ""


def _object_explicitly_tied_to_other_area(text: str, obj: str, current_room: str) -> Tuple[bool, str]:
    obj_sent = _sentence_with_object(text, obj)
    if not obj_sent:
        return False, "unknown room"
    hinted_room = _object_area_hint(obj_sent, obj)
    if hinted_room != "unknown room" and hinted_room != current_room:
        return True, hinted_room
    remote_object_phrases = [
        r"(?:through|beyond|past)\s+(?:an?\s+)?(?:open\s+)?(?:doorway|door|opening)[^.]{0,100}\bOBJ\b",
        r"\bOBJ\b[^.]{0,100}(?:through|beyond|past)\s+(?:an?\s+)?(?:open\s+)?(?:doorway|door|opening)",
        r"(?:adjacent|another)\s+room[^.]{0,100}\bOBJ\b",
        r"\bOBJ\b[^.]{0,100}(?:adjacent|another)\s+room",
        r"(?:room ahead|view into|looking into)[^.]{0,100}\bOBJ\b",
        r"\bOBJ\b[^.]{0,100}(?:room ahead|view into|looking into)",
    ]
    aliases = r"(?:" + "|".join(re.escape(x) for x in _object_aliases_for_relation(obj)) + r")s?"
    for pattern in remote_object_phrases:
        if re.search(pattern.replace("OBJ", aliases), obj_sent):
            return True, _object_area_hint(obj_sent, obj)
    return False, "unknown room"


def classify_object_relation_to_room(room_name, object_name, clean_summary) -> str:
    room = normalize_room_name(room_name)
    obj = normalize_target_object_name(object_name, context=clean_summary)
    text = _norm_text(sanitize_visual_summary_for_memory(clean_summary))
    if not obj or obj in STRUCTURAL_OBJECTS or not is_valid_object_name(obj):
        return "inside"
    if is_negated_object(obj, text):
        return "uncertain"
    likely_room = infer_likely_remote_room(obj, text)
    tied_remote, tied_room = _object_explicitly_tied_to_other_area(text, obj, room)
    if tied_remote:
        return "remote_visible"
    if room == likely_room or obj in ROOM_OBJECT_PRIORS.get(room, set()):
        object_sentence = _sentence_with_object(text, obj)
        if object_sentence and (
            room in object_sentence
            or any(k in object_sentence for k in [" with ", " contains ", " containing ", " has ", " includes ", " spacious ", " furnished "])
            or obj in ROOM_OBJECT_PRIORS.get(room, set())
        ):
            return "inside"
    has_remote = any(phrase in text for phrase in REMOTE_PHRASES)
    if has_remote:
        if room in CORRIDOR_ROOMS and obj in TARGET_OBJECTS:
            return "remote_visible"
        if likely_room != "unknown room" and likely_room != room and (obj in TARGET_OBJECTS or likely_room in likely_rooms_for_object(obj)):
            return "remote_visible"
        if obj in TARGET_OBJECTS and any(k in text for k in ["adjacent room", "another room", "through", "view into"]):
            return "remote_visible"
    direct = [
        (r"\bbedroom\b[^.]*\b(?:with|contains|containing|has)\b[^.]*\bbed\b", "bedroom", ["bed"]),
        (r"\bbathroom\b[^.]*\b(?:with|contains|containing|has)\b[^.]*\btoilet\b", "bathroom", ["toilet"]),
        (r"\bliving room\b[^.]*\b(?:with|contains|containing|has|furnished)\b[^.]*\b(?:sofa|couch|chair|plant|tv|television|tv screen)\b", "living room", ["sofa", "tv screen", "chair", "plant"]),
        (r"\bdining (?:room|area|table)\b[^.]*\b(?:chair|chairs|table)\b", "dining room", ["chair", "table"]),
        (r"\bkitchen\b[^.]*\b(?:with|contains|containing|has)\b[^.]*\b(?:cabinet|counter|sink|table|chair)\b", "kitchen", ["cabinet", "counter", "sink", "table", "chair"]),
    ]
    for pattern, expected_room, expected_objects in direct:
        if room == expected_room and obj in expected_objects and re.search(pattern, text):
            return "inside"
    if room in likely_rooms_for_object(obj) and any(k in text for k in [" with ", " contains ", " containing ", " has ", " visible"]) and not has_remote:
        return "inside"
    if room in CORRIDOR_ROOMS and obj in TARGET_OBJECTS:
        return "remote_visible"
    return "uncertain"


def is_remote_visible_context(room_name, visual_summary, object_name=None):
    return classify_object_relation_to_room(room_name, object_name, sanitize_visual_summary_for_memory(visual_summary)) == "remote_visible"


def _same_evidence_key(item: Dict[str, Any]) -> Tuple[Any, Any]:
    return (item.get("episode_id"), item.get("step_id"))


def _same_step_exists(items: Iterable[Dict[str, Any]], item: Dict[str, Any]) -> bool:
    key = _same_evidence_key(item)
    if key == (None, None):
        return False
    return any(_same_evidence_key(old) == key for old in items or [])


def _append_limited_unique(items: List[Dict[str, Any]], item: Dict[str, Any], limit: int, log_tag=None) -> bool:
    if _same_step_exists(items, item):
        if log_tag:
            logging.info("TOPO_MEMORY_CLEANUP_REMOVE_DOUBLE_WRITE kind=%s episode_id=%s step_id=%s", log_tag, item.get("episode_id"), item.get("step_id"))
        return False
    items.append(item)
    if len(items) > limit:
        del items[0 : len(items) - limit]
    return True


def _pose_distance(a, b) -> Optional[float]:
    if not isinstance(a, list) or not isinstance(b, list):
        return None
    try:
        n = min(len(a), len(b), 3)
        if n <= 0:
            return None
        return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(n)))
    except Exception:
        return None


def _edge_id(a, b):
    return "--".join(sorted([str(a), str(b)]))


class SceneTopoMemoryCleanV2Manager(BaseSceneTopoMemoryManager):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.success_candidate_room_threshold = 0.70
        self.create_confirmed_room_on_unlocalized_success = False
        self.corridor_pose_split_distance = 4.0
        self.corridor_max_degree_before_split_check = 8

    def _room_is_confirmed_v2(self, room):
        if not room:
            return False
        if hasattr(self, "_room_is_confirmed"):
            return bool(self._room_is_confirmed(room))
        return bool(room.get("confirmed")) or float(room.get("confidence", 0.0)) >= float(getattr(self, "localization_threshold", 0.60))

    def _observation_from_inputs(self, observation, vlm_description, step_info):
        step_info = step_info or {}
        desc_parts = []
        for item in [vlm_description, step_info.get("visual_summary"), step_info.get("subtask"), step_info.get("location_response")]:
            if item:
                desc_parts.append(str(item))
        raw_summary = _compact_summary(" ".join(desc_parts))
        clean_summary = _compact_summary(sanitize_visual_summary_for_memory(raw_summary))
        room_name = normalize_room_name(step_info.get("room_name") or extract_room_name(clean_summary))
        negated = extract_negated_objects(clean_summary)
        visible = []
        for item in _as_list(step_info.get("visible_objects")):
            obj = normalize_target_object_name(item, context=clean_summary)
            if obj and is_valid_object_name(obj) and obj not in negated and has_positive_object_evidence(obj, clean_summary) and obj not in visible:
                visible.append(obj)
        for obj in extract_visible_objects(clean_summary):
            if obj and is_valid_object_name(obj) and obj not in negated and has_positive_object_evidence(obj, clean_summary) and obj not in visible:
                visible.append(obj)
        if step_info.get("goal_visible"):
            obj = normalize_target_object_name(step_info.get("target_object"), context=clean_summary)
            if obj and obj not in negated and has_positive_object_evidence(obj, clean_summary) and obj not in visible:
                visible.append(obj)
        return {
            "room_name": room_name,
            "visible_objects": visible,
            "visual_summary": clean_summary,
            "visual_summary_raw": raw_summary,
            "visual_summary_clean": clean_summary,
            "negated_objects": sorted(negated),
            "episode_id": step_info.get("episode_id"),
            "step_id": step_info.get("step_id"),
            "position": _safe_pose(step_info.get("position")),
            "rotation": _safe_pose(step_info.get("rotation")),
            "prev_room_id": step_info.get("prev_room_id"),
            "last_action": step_info.get("last_action"),
            "target_object": normalize_target_object_name(step_info.get("target_object"), context=clean_summary),
            "goal_visible": bool(step_info.get("goal_visible")),
        }

    def _score_room(self, room, obs_info, prev_room_id=None):
        clean_info = dict(obs_info or {})
        clean_info["visual_summary"] = sanitize_visual_summary_for_memory(clean_info.get("visual_summary_clean") or clean_info.get("visual_summary") or "")
        score, comps, reason = super()._score_room(room, clean_info, prev_room_id=prev_room_id)
        if normalize_room_name(room.get("room_name")) in CORRIDOR_ROOMS:
            pos = clean_info.get("position")
            recent = [o.get("position") for o in room.get("observations", [])[-8:] if isinstance(o.get("position"), list)]
            dists = [d for d in (_pose_distance(pos, old) for old in recent) if d is not None]
            if dists and min(dists) > float(getattr(self, "corridor_pose_split_distance", 4.0)):
                score = max(0.0, score - 0.30)
                comps = dict(comps)
                comps["corridor_far_pose_penalty"] = -0.30
                reason = (reason + ", " if reason else "") + "corridor far pose penalty"
        return score, comps, reason

    def localize_current_room(self, observation, vlm_description=None):
        loc = super().localize_current_room(observation, vlm_description)
        room_id = loc.get("room_id")
        room = self.memory.get("rooms", {}).get(room_id) if room_id else None
        if not room or normalize_room_name(room.get("room_name")) not in CORRIDOR_ROOMS:
            return loc
        obs_info = loc.get("observation") or {}
        pos = obs_info.get("position")
        recent = [o.get("position") for o in room.get("observations", [])[-8:] if isinstance(o.get("position"), list)]
        dists = [d for d in (_pose_distance(pos, old) for old in recent) if d is not None]
        prev_room_id = obs_info.get("prev_room_id")
        topology_support = bool(prev_room_id and (prev_room_id == room_id or room_id in self.get_neighbor_rooms(prev_room_id)))
        if dists and min(dists) > float(getattr(self, "corridor_pose_split_distance", 4.0)) and not topology_support:
            loc["localized"] = False
            loc["tentative"] = True
            loc["status"] = "tentative_corridor_split_candidate"
            loc["reason"] = "corridor pose is far from existing instance; avoid super-corridor merge"
        return loc

    def _make_viewpoint(self, obs_info, room, obj, remote=False):
        clean = sanitize_visual_summary_for_memory(obs_info.get("visual_summary_clean") or obs_info.get("visual_summary") or "")
        raw = obs_info.get("visual_summary_raw") or obs_info.get("visual_summary") or clean
        hint = self._navigation_hint(room.get("room_name"), obj, clean)
        if remote:
            likely = infer_likely_remote_room(obj, clean)
            hint = "The %s was visible from the %s through a doorway/opening, likely inside a %s." % (obj, room.get("room_name"), likely)
        return {
            "episode_id": obs_info.get("episode_id"),
            "step_id": obs_info.get("step_id"),
            "position": obs_info.get("position"),
            "rotation": obs_info.get("rotation"),
            "visual_summary": clean,
            "visual_summary_raw": raw,
            "visual_summary_clean": clean,
            "navigation_hint": hint,
        }

    def _remove_same_step(self, entry, viewpoint):
        if not entry:
            return 0
        key = _same_evidence_key(viewpoint)
        if key == (None, None):
            return 0
        old = entry.get("viewpoints") or []
        kept = [vp for vp in old if _same_evidence_key(vp) != key]
        removed = len(old) - len(kept)
        if removed:
            entry["viewpoints"] = kept
            entry["seen_count"] = len(kept) + len(entry.get("success_records") or [])
        return removed

    def _update_object(self, room, object_name, obs_info, success=False):
        obj = normalize_target_object_name(object_name, context=obs_info.get("visual_summary", ""))
        clean = sanitize_visual_summary_for_memory(obs_info.get("visual_summary_clean") or obs_info.get("visual_summary") or "")
        if not is_valid_object_name(obj) or (not success and (is_negated_object(obj, clean) or not has_positive_object_evidence(obj, clean))):
            if obj:
                logging.info("TOPO_MEMORY_CLEANUP_ENUM_NEGATION room_id=%s object_name=%s", room.get("room_id"), obj)
            return None
        room.setdefault("objects", {})
        room.setdefault("visible_remote_objects", {})
        viewpoint = self._make_viewpoint(obs_info, room, obj, remote=False)
        remote_entry = room.get("visible_remote_objects", {}).get(obj)
        if self._remove_same_step(remote_entry, viewpoint):
            logging.info("TOPO_MEMORY_CLEANUP_REMOVE_DOUBLE_WRITE room_id=%s object_name=%s keep=objects", room.get("room_id"), obj)
            if remote_entry and not remote_entry.get("viewpoints"):
                room["visible_remote_objects"].pop(obj, None)
        entry = room["objects"].get(obj)
        if entry is None:
            entry = {
                "object_name": obj,
                "confidence": 0.75 if success else 0.55,
                "seen_count": 0,
                "first_seen_episode": obs_info.get("episode_id"),
                "last_seen_episode": obs_info.get("episode_id"),
                "viewpoints": [],
                "success_records": [],
            }
            room["objects"][obj] = entry
        if not _same_step_exists(entry.get("viewpoints", []), viewpoint):
            _append_limited_unique(entry.setdefault("viewpoints", []), viewpoint, self.max_viewpoints_per_object, log_tag="object_viewpoint")
        entry["last_seen_episode"] = obs_info.get("episode_id")
        entry["seen_count"] = len(entry.get("viewpoints") or []) + len(entry.get("success_records") or [])
        entry["confidence"] = min(1.0, 0.55 + 0.06 * len(entry.get("viewpoints") or []) + 0.20 * len(entry.get("success_records") or []) + (0.15 if success else 0.0))
        return entry

    def _verified_likely_room_id(self, observer_room_id, likely_room_name):
        likely = normalize_room_name(likely_room_name)
        candidates = []
        for nb in self.get_neighbor_rooms(observer_room_id):
            room = self.memory.get("rooms", {}).get(nb)
            if room and self._room_is_confirmed_v2(room) and normalize_room_name(room.get("room_name")) == likely:
                edge = self.memory.get("room_edges", {}).get(_edge_id(observer_room_id, nb), {})
                candidates.append((float(edge.get("confidence", 0.0)), int(edge.get("visit_count", 0)), nb))
        if len(candidates) == 1:
            return candidates[0][2]
        if len(candidates) > 1:
            candidates.sort(reverse=True)
            if candidates[0][:2] != candidates[1][:2]:
                return candidates[0][2]
        return None

    def _update_remote_visible_object(self, room, object_name, obs_info):
        obj = normalize_target_object_name(object_name, context=obs_info.get("visual_summary", ""))
        clean = sanitize_visual_summary_for_memory(obs_info.get("visual_summary_clean") or obs_info.get("visual_summary") or "")
        if not is_valid_object_name(obj) or is_negated_object(obj, clean) or not has_positive_object_evidence(obj, clean):
            if obj:
                logging.info("TOPO_MEMORY_CLEANUP_ENUM_NEGATION room_id=%s object_name=%s", room.get("room_id"), obj)
            return None
        room.setdefault("objects", {})
        room.setdefault("visible_remote_objects", {})
        viewpoint = self._make_viewpoint(obs_info, room, obj, remote=True)
        obj_entry = room.get("objects", {}).get(obj)
        if self._remove_same_step(obj_entry, viewpoint):
            logging.info("TOPO_MEMORY_CLEANUP_REMOVE_DOUBLE_WRITE room_id=%s object_name=%s keep=visible_remote_objects", room.get("room_id"), obj)
            if obj_entry and not obj_entry.get("viewpoints") and not obj_entry.get("success_records"):
                room["objects"].pop(obj, None)
        likely_room_name = infer_likely_remote_room(obj, clean)
        likely_room_id = self._verified_likely_room_id(room.get("room_id"), likely_room_name)
        entry = room["visible_remote_objects"].get(obj)
        if entry is None:
            entry = {
                "object_name": obj,
                "confidence": 0.45,
                "seen_count": 0,
                "relation": "visible_through_doorway" if "door" in _norm_text(clean) else "visible_from_adjacent_room",
                "likely_room_name": likely_room_name,
                "likely_room_id": likely_room_id,
                "observer_room_id": room.get("room_id"),
                "viewpoints": [],
            }
            room["visible_remote_objects"][obj] = entry
        entry["likely_room_name"] = likely_room_name
        if likely_room_id:
            entry["likely_room_id"] = likely_room_id
        elif entry.get("likely_room_id"):
            self._validate_remote_link(entry, room.get("room_id"), obj)
        if not _same_step_exists(entry.get("viewpoints", []), viewpoint):
            _append_limited_unique(entry.setdefault("viewpoints", []), viewpoint, self.max_viewpoints_per_object, log_tag="remote_viewpoint")
        entry["seen_count"] = len(entry.get("viewpoints") or [])
        linked = bool(entry.get("likely_room_id"))
        entry["confidence"] = min(0.85 if linked else 0.75, 0.45 + 0.04 * entry["seen_count"] + (0.10 if linked else 0.0))
        return entry

    def _update_room(self, room, obs_info, confidence_boost=0.03):
        episode_id = obs_info.get("episode_id")
        clean = sanitize_visual_summary_for_memory(obs_info.get("visual_summary_clean") or obs_info.get("visual_summary") or "")
        raw = obs_info.get("visual_summary_raw") or obs_info.get("visual_summary") or clean
        room.setdefault("objects", {})
        room.setdefault("visible_remote_objects", {})
        observation = {
            "episode_id": episode_id,
            "step_id": obs_info.get("step_id"),
            "visual_summary": clean,
            "visual_summary_raw": raw,
            "visual_summary_clean": clean,
            "visible_objects": list(obs_info.get("visible_objects") or []),
            "position": obs_info.get("position"),
            "rotation": obs_info.get("rotation"),
        }
        if not _same_step_exists(room.setdefault("observations", []), observation):
            _append_limited_unique(room["observations"], observation, self.max_observations_per_room, log_tag="room_observation")
            room["visit_count"] = int(room.get("visit_count", 0)) + 1
            room["last_seen_episode"] = episode_id
            if room.get("first_seen_episode") is None:
                room["first_seen_episode"] = episode_id
            room["confidence"] = min(1.0, float(room.get("confidence", 0.5)) + confidence_boost)
        negated = extract_negated_objects(clean)
        for raw_obj in obs_info.get("visible_objects") or []:
            obj = normalize_target_object_name(raw_obj, context=clean)
            if not is_valid_object_name(obj):
                logging.info("TOPO_MEMORY_CLEANUP_REMOVE_ROOM_AS_OBJECT room_id=%s object_name=%s", room.get("room_id"), obj)
                continue
            if obj in negated or is_negated_object(obj, clean):
                logging.info("TOPO_MEMORY_CLEANUP_ENUM_NEGATION room_id=%s object_name=%s", room.get("room_id"), obj)
                continue
            if not has_positive_object_evidence(obj, clean):
                logging.info("TOPO_MEMORY_CLEANUP_REMOVE_UNSUPPORTED_OBJECT room_id=%s object_name=%s", room.get("room_id"), obj)
                continue
            relation = classify_object_relation_to_room(room.get("room_name"), obj, clean)
            if relation == "remote_visible" or (relation == "uncertain" and normalize_room_name(room.get("room_name")) in CORRIDOR_ROOMS and obj in TARGET_OBJECTS):
                self._update_remote_visible_object(room, obj, obs_info)
            else:
                self._update_object(room, obj, obs_info, success=False)

    def _validate_remote_link(self, entry, observer_room_id=None, object_name=None):
        likely_id = entry.get("likely_room_id")
        if not likely_id:
            return False
        rooms = self.memory.get("rooms", {})
        likely_name = normalize_room_name(entry.get("likely_room_name"))
        room = rooms.get(likely_id)
        if not room or normalize_room_name(room.get("room_name")) != likely_name or not self._room_is_confirmed_v2(room):
            logging.info(
                "TOPO_MEMORY_REMOTE_LINK_REJECTED observer_room_id=%s object_name=%s likely_room_name=%s likely_room_id=%s",
                observer_room_id,
                object_name or entry.get("object_name"),
                likely_name,
                likely_id,
            )
            entry["likely_room_id"] = None
            return False
        return True

    def link_remote_visible_objects(self, room_id):
        room = self.memory.get("rooms", {}).get(room_id)
        if not room or not self._room_is_confirmed_v2(room):
            return
        room_name = normalize_room_name(room.get("room_name"))
        for nb in self.get_neighbor_rooms(room_id):
            observer = self.memory.get("rooms", {}).get(nb)
            if not observer or not self._room_is_confirmed_v2(observer):
                continue
            for obj, entry in observer.setdefault("visible_remote_objects", {}).items():
                if normalize_room_name(entry.get("likely_room_name")) != room_name:
                    continue
                if entry.get("likely_room_id") and not self._validate_remote_link(entry, nb, obj):
                    continue
                if not entry.get("likely_room_id"):
                    entry["likely_room_id"] = room_id
                    entry["confidence"] = min(0.85, float(entry.get("confidence", 0.45)) + 0.10)
                    logging.info("TOPO_MEMORY_REMOTE_OBJECT_LINKED observer_room_id=%s object_name=%s likely_room_id=%s", nb, obj, room_id)

    def update_from_observation(self, observation, vlm_description, step_info):
        out = super().update_from_observation(observation, vlm_description, step_info)
        self._warn_super_corridors()
        return out

    def _direct_in_room_success_evidence(self, target, room, clean_summary, goal_visible=False):
        relation = classify_object_relation_to_room(room.get("room_name"), target, clean_summary)
        if relation == "inside" and not is_negated_object(target, clean_summary):
            return True
        if goal_visible and relation != "remote_visible" and normalize_room_name(room.get("room_name")) in likely_rooms_for_object(target):
            return True
        return False

    def _select_success_room(self, target, clean_summary, trajectory_info):
        rooms = self.memory.get("rooms", {})
        for key in ["final_room_id", "current_room_id"]:
            rid = trajectory_info.get(key)
            room = rooms.get(rid)
            if room and self._room_is_confirmed_v2(room):
                return rid, room, "confirmed_" + key
        rid = trajectory_info.get("candidate_room_id")
        room = rooms.get(rid)
        threshold = float(getattr(self, "success_candidate_room_threshold", 0.70))
        if room and self._room_is_confirmed_v2(room) and float(room.get("confidence", 0.0)) >= threshold:
            if self._direct_in_room_success_evidence(target, room, clean_summary, bool(trajectory_info.get("goal_visible"))):
                return rid, room, "compatible_candidate_room"
        return None, None, "unlocalized"

    def update_after_success(self, target_object, final_observation, trajectory_info):
        trajectory_info = trajectory_info or {}
        target = normalize_target_object_name(target_object, context=str(final_observation or ""))
        raw_summary = trajectory_info.get("visual_summary") or str(final_observation or "")
        clean = sanitize_visual_summary_for_memory(raw_summary)
        room_id, room, reason = self._select_success_room(target, clean, trajectory_info)
        if not room_id:
            likely = (likely_rooms_for_object(target) or [extract_room_name(clean)])[0]
            record = {
                "episode_id": trajectory_info.get("episode_id"),
                "target_object": target,
                "success": True,
                "final_room_id": None,
                "final_step": trajectory_info.get("final_step"),
                "success_unlocalized": True,
                "likely_room_name": likely,
            }
            self.memory.setdefault("episode_history", []).append(record)
            item = self.memory.setdefault("tentative_success_rooms", {}).setdefault(likely, {"room_name": likely, "success_records": [], "objects": {}})
            item["success_records"].append(record)
            logging.info("TOPO_MEMORY_SUCCESS_UNLOCALIZED target_object=%s likely_room_name=%s", target, likely)
            return None
        obs_info = self._observation_from_inputs(
            final_observation,
            clean,
            {
                "episode_id": trajectory_info.get("episode_id"),
                "step_id": trajectory_info.get("final_step"),
                "position": trajectory_info.get("position"),
                "rotation": trajectory_info.get("rotation"),
                "visible_objects": [target],
                "target_object": target,
                "goal_visible": True,
                "room_name": room.get("room_name"),
                "visual_summary": clean,
            },
        )
        if not self._direct_in_room_success_evidence(target, room, clean, goal_visible=True):
            stripped = {k: v for k, v in trajectory_info.items() if k not in ["final_room_id", "current_room_id", "candidate_room_id"]}
            return self.update_after_success(target, final_observation, stripped)
        entry = self._update_object(room, target, obs_info, success=True)
        if entry is not None:
            record = {
                "episode_id": obs_info.get("episode_id"),
                "step_id": obs_info.get("step_id"),
                "success": True,
                "trajectory_hint": trajectory_info.get("trajectory_hint") or "The target %s was reached from the remembered trajectory." % target,
                "success_viewpoint": {
                    "target_object": target,
                    "final_room_id": room_id,
                    "final_pose": trajectory_info.get("position"),
                    "previous_pose": trajectory_info.get("previous_pose"),
                    "final_action": trajectory_info.get("final_action"),
                    "pre_success_action": trajectory_info.get("pre_success_action"),
                    "final_visual_summary_clean": clean,
                    "candidate_descriptions": trajectory_info.get("candidate_descriptions"),
                    "target_visible_direction": trajectory_info.get("target_visible_direction"),
                },
            }
            if not _same_step_exists(entry.setdefault("success_records", []), record):
                _append_limited_unique(entry["success_records"], record, self.max_viewpoints_per_object, log_tag="success_record")
            entry["seen_count"] = len(entry.get("viewpoints") or []) + len(entry.get("success_records") or [])
            entry["confidence"] = min(1.0, float(entry.get("confidence", 0.75)) + 0.20)
        self.memory.setdefault("episode_history", []).append(
            {
                "episode_id": trajectory_info.get("episode_id"),
                "target_object": target,
                "success": True,
                "final_room_id": room_id,
                "final_step": trajectory_info.get("final_step"),
                "success_unlocalized": False,
                "success_reason": reason,
            }
        )
        return room_id

    def _edge_degree(self, room_id):
        return len(self.get_neighbor_rooms(room_id))

    def _room_has_edges(self, room_id):
        return any(edge.get("room_a") == room_id or edge.get("room_b") == room_id for edge in self.memory.get("room_edges", {}).values())

    def find_merge_candidate_for_room(self, room_candidate):
        room_name = normalize_room_name(room_candidate.get("room_name"))
        candidate_objects = set((room_candidate.get("objects") or {}).keys())
        candidate_pos = [o.get("position") for o in room_candidate.get("observations", []) if isinstance(o.get("position"), list)]
        for rid, room in self.memory.get("rooms", {}).items():
            if rid == room_candidate.get("room_id") or normalize_room_name(room.get("room_name")) != room_name:
                continue
            if not self._room_is_confirmed_v2(room):
                continue
            objects = set((room.get("objects") or {}).keys())
            if candidate_objects and objects and len(candidate_objects & objects) / float(len(candidate_objects | objects)) < 0.5:
                continue
            poses = [o.get("position") for o in room.get("observations", []) if isinstance(o.get("position"), list)]
            close = any((_pose_distance(a, b) is not None and _pose_distance(a, b) <= 2.5) for a in candidate_pos for b in poses)
            weak_candidate = int(room_candidate.get("visit_count", 0)) == 0 or not self._room_has_edges(room_candidate.get("room_id")) or room_candidate.get("created_from_success_fallback")
            if close or weak_candidate:
                return rid
        return None

    def _merge_room_into(self, source_id, target_id):
        rooms = self.memory.get("rooms", {})
        source = rooms.get(source_id)
        target = rooms.get(target_id)
        if not source or not target:
            return False
        for key in ["objects", "visible_remote_objects"]:
            target.setdefault(key, {})
            for obj, entry in (source.get(key) or {}).items():
                dest = target[key].setdefault(obj, {"object_name": obj, "confidence": 0.0, "seen_count": 0, "viewpoints": [], "success_records": []})
                for vp in entry.get("viewpoints", []) or []:
                    _append_limited_unique(dest.setdefault("viewpoints", []), vp, self.max_viewpoints_per_object)
                for rec in entry.get("success_records", []) or []:
                    _append_limited_unique(dest.setdefault("success_records", []), rec, self.max_viewpoints_per_object)
                dest["seen_count"] = len(dest.get("viewpoints") or []) + len(dest.get("success_records") or [])
                dest["confidence"] = max(float(dest.get("confidence", 0.0)), float(entry.get("confidence", 0.0)))
        target["observations"] = ((target.get("observations") or []) + (source.get("observations") or []))[-self.max_observations_per_room :]
        target["visit_count"] = int(target.get("visit_count", 0)) + int(source.get("visit_count", 0))
        for hist in self.memory.get("episode_history", []):
            if hist.get("final_room_id") == source_id:
                hist["final_room_id"] = target_id
        for edge_id, edge in list(self.memory.get("room_edges", {}).items()):
            changed = False
            if edge.get("room_a") == source_id:
                edge["room_a"] = target_id
                changed = True
            if edge.get("room_b") == source_id:
                edge["room_b"] = target_id
                changed = True
            if edge.get("room_a") == edge.get("room_b"):
                self.memory["room_edges"].pop(edge_id, None)
            elif changed:
                new_id = _edge_id(edge.get("room_a"), edge.get("room_b"))
                edge["edge_id"] = new_id
                self.memory["room_edges"][new_id] = edge
                if new_id != edge_id:
                    self.memory["room_edges"].pop(edge_id, None)
        rooms.pop(source_id, None)
        logging.info("TOPO_MEMORY_ROOM_MERGED source_room_id=%s target_room_id=%s", source_id, target_id)
        return True

    def _demote_success_only_room(self, room_id, room):
        records = []
        for obj, entry in (room.get("objects") or {}).items():
            for rec in entry.get("success_records") or []:
                rec = dict(rec)
                rec["target_object"] = obj
                records.append(rec)
        if not records:
            return False
        target = records[0].get("target_object")
        likely = room.get("room_name") or (likely_rooms_for_object(target) or ["unknown room"])[0]
        tentative = self.memory.setdefault("tentative_success_rooms", {}).setdefault(likely, {"room_name": likely, "success_records": [], "objects": {}})
        tentative["success_records"].extend(records)
        for hist in self.memory.get("episode_history", []):
            if hist.get("final_room_id") == room_id:
                hist["final_room_id"] = None
                hist["success_unlocalized"] = True
                hist["likely_room_name"] = likely
        self.memory.get("rooms", {}).pop(room_id, None)
        logging.info("TOPO_MEMORY_ROOM_DEMOTED_SUCCESS_ONLY room_id=%s room_name=%s", room_id, likely)
        return True

    def _warn_super_corridors(self):
        threshold = int(getattr(self, "corridor_max_degree_before_split_check", 8))
        for rid, room in self.memory.get("rooms", {}).items():
            if normalize_room_name(room.get("room_name")) not in CORRIDOR_ROOMS:
                continue
            degree = self._edge_degree(rid)
            if degree > threshold:
                room["super_corridor_warning"] = True
                logging.info("TOPO_MEMORY_SUPER_CORRIDOR_WARNING room_id=%s degree=%d", rid, degree)

    def cleanup_memory_schema(self):
        if self.memory is None:
            return
        self.memory.setdefault("rooms", {})
        self.memory.setdefault("room_edges", {})
        self.memory.setdefault("episode_history", [])
        self.memory.setdefault("tentative_rooms", {})
        self.memory.setdefault("tentative_success_rooms", {})
        for room_id in list(self.memory.get("rooms", {}).keys()):
            room = self.memory["rooms"].get(room_id)
            if not room:
                continue
            room.setdefault("objects", {})
            room.setdefault("visible_remote_objects", {})
            for obs in room.get("observations", []) or []:
                raw = obs.get("visual_summary_raw") or obs.get("visual_summary") or ""
                clean = sanitize_visual_summary_for_memory(obs.get("visual_summary_clean") or raw)
                obs["visual_summary_raw"] = raw
                obs["visual_summary_clean"] = clean
                obs["visual_summary"] = clean
            for obj in list(room.get("objects", {}).keys()):
                entry = room["objects"].get(obj) or {}
                norm_obj = normalize_target_object_name(entry.get("object_name") or obj)
                if not is_valid_object_name(norm_obj):
                    room["objects"].pop(obj, None)
                    logging.info("TOPO_MEMORY_CLEANUP_REMOVE_ROOM_AS_OBJECT room_id=%s object_name=%s", room_id, norm_obj)
                    continue
                kept = []
                for vp in entry.get("viewpoints", []) or []:
                    raw = vp.get("visual_summary_raw") or vp.get("visual_summary") or ""
                    clean = sanitize_visual_summary_for_memory(vp.get("visual_summary_clean") or raw)
                    vp["visual_summary_raw"] = raw
                    vp["visual_summary_clean"] = clean
                    vp["visual_summary"] = clean
                    if is_negated_object(norm_obj, clean):
                        logging.info("TOPO_MEMORY_CLEANUP_ENUM_NEGATION room_id=%s object_name=%s", room_id, norm_obj)
                        continue
                    if not has_positive_object_evidence(norm_obj, clean):
                        logging.info("TOPO_MEMORY_CLEANUP_REMOVE_UNSUPPORTED_OBJECT room_id=%s object_name=%s", room_id, norm_obj)
                        continue
                    relation = classify_object_relation_to_room(room.get("room_name"), norm_obj, clean)
                    if relation == "remote_visible":
                        self._update_remote_visible_object(
                            room,
                            norm_obj,
                            {
                                "episode_id": vp.get("episode_id"),
                                "step_id": vp.get("step_id"),
                                "position": vp.get("position"),
                                "rotation": vp.get("rotation"),
                                "visual_summary": clean,
                                "visual_summary_raw": raw,
                                "visual_summary_clean": clean,
                            },
                        )
                        logging.info("TOPO_MEMORY_CLEANUP_MOVE_TO_REMOTE_VISIBLE room_id=%s object_name=%s", room_id, norm_obj)
                        continue
                    if not _same_step_exists(kept, vp):
                        kept.append(vp)
                entry["object_name"] = norm_obj
                entry["viewpoints"] = kept[-self.max_viewpoints_per_object :]
                entry["seen_count"] = len(entry.get("viewpoints") or []) + len(entry.get("success_records") or [])
                entry["confidence"] = min(1.0, 0.50 + 0.06 * len(entry.get("viewpoints") or []) + 0.20 * len(entry.get("success_records") or []))
                if not entry["viewpoints"] and not entry.get("success_records"):
                    room["objects"].pop(obj, None)
            for obj in list(room.get("visible_remote_objects", {}).keys()):
                entry = room["visible_remote_objects"].get(obj) or {}
                norm_obj = normalize_target_object_name(entry.get("object_name") or obj)
                if not is_valid_object_name(norm_obj):
                    room["visible_remote_objects"].pop(obj, None)
                    continue
                kept = []
                for vp in entry.get("viewpoints", []) or []:
                    raw = vp.get("visual_summary_raw") or vp.get("visual_summary") or ""
                    clean = sanitize_visual_summary_for_memory(vp.get("visual_summary_clean") or raw)
                    vp["visual_summary_raw"] = raw
                    vp["visual_summary_clean"] = clean
                    vp["visual_summary"] = clean
                    if is_negated_object(norm_obj, clean):
                        logging.info("TOPO_MEMORY_CLEANUP_ENUM_NEGATION room_id=%s object_name=%s", room_id, norm_obj)
                        continue
                    if not has_positive_object_evidence(norm_obj, clean):
                        logging.info("TOPO_MEMORY_CLEANUP_REMOVE_UNSUPPORTED_OBJECT room_id=%s object_name=%s", room_id, norm_obj)
                        continue
                    relation = classify_object_relation_to_room(room.get("room_name"), norm_obj, clean)
                    likely_same_room = normalize_room_name(entry.get("likely_room_name")) == normalize_room_name(room.get("room_name"))
                    if relation == "inside" or likely_same_room:
                        self._update_object(
                            room,
                            norm_obj,
                            {
                                "episode_id": vp.get("episode_id"),
                                "step_id": vp.get("step_id"),
                                "position": vp.get("position"),
                                "rotation": vp.get("rotation"),
                                "visual_summary": clean,
                                "visual_summary_raw": raw,
                                "visual_summary_clean": clean,
                            },
                            success=False,
                        )
                        logging.info("TOPO_MEMORY_CLEANUP_MOVE_TO_IN_ROOM room_id=%s object_name=%s", room_id, norm_obj)
                        continue
                    if not _same_step_exists(kept, vp):
                        kept.append(vp)
                entry["object_name"] = norm_obj
                entry["viewpoints"] = kept[-self.max_viewpoints_per_object :]
                entry["observer_room_id"] = entry.get("observer_room_id") or room_id
                entry["likely_room_name"] = normalize_room_name(entry.get("likely_room_name") or infer_likely_remote_room(norm_obj, ""))
                self._validate_remote_link(entry, room_id, norm_obj)
                linked = bool(entry.get("likely_room_id"))
                entry["seen_count"] = len(entry.get("viewpoints") or [])
                entry["confidence"] = min(0.85 if linked else 0.75, 0.45 + 0.04 * entry["seen_count"] + (0.10 if linked else 0.0))
                if not entry["viewpoints"]:
                    room["visible_remote_objects"].pop(obj, None)
            for obj in list(room.get("objects", {}).keys()):
                if obj in room.get("visible_remote_objects", {}):
                    obj_entry = room["objects"][obj]
                    remote_entry = room["visible_remote_objects"][obj]
                    remote_keys = {_same_evidence_key(vp) for vp in remote_entry.get("viewpoints") or []}
                    kept = []
                    for vp in obj_entry.get("viewpoints") or []:
                        if _same_evidence_key(vp) in remote_keys:
                            logging.info("TOPO_MEMORY_CLEANUP_REMOVE_DOUBLE_WRITE room_id=%s object_name=%s keep=visible_remote_objects", room_id, obj)
                            continue
                        kept.append(vp)
                    obj_entry["viewpoints"] = kept
                    obj_entry["seen_count"] = len(kept) + len(obj_entry.get("success_records") or [])
                    if not kept and not obj_entry.get("success_records"):
                        room["objects"].pop(obj, None)
        for room_id in list(self.memory.get("rooms", {}).keys()):
            room = self.memory["rooms"].get(room_id)
            if not room:
                continue
            if int(room.get("visit_count", 0)) == 0 and not room.get("observations") and not self._room_has_edges(room_id):
                success_records = sum(len((entry or {}).get("success_records") or []) for entry in (room.get("objects") or {}).values())
                if success_records <= 1:
                    merge_id = self.find_merge_candidate_for_room(room)
                    if merge_id:
                        self._merge_room_into(room_id, merge_id)
                    elif success_records == 1:
                        self._demote_success_only_room(room_id, room)
        self._warn_super_corridors()

    def load_or_create_memory(self):
        data = super().load_or_create_memory()
        self.cleanup_memory_schema()
        return data

    def save_memory(self):
        self.cleanup_memory_schema()
        return super().save_memory()

    def _neighbors_weighted(self, room_id):
        for edge in self.memory.get("room_edges", {}).values():
            a, b = edge.get("room_a"), edge.get("room_b")
            if a == room_id:
                other = b
            elif b == room_id:
                other = a
            else:
                continue
            rooms = self.memory.get("rooms", {})
            cost = 1.0 + max(0.0, 0.80 - float(edge.get("confidence", 0.5)))
            if rooms.get(room_id, {}).get("super_corridor_warning") or rooms.get(other, {}).get("super_corridor_warning"):
                cost += 0.75
            if edge.get("relation") == "remote_visible_only":
                cost += 0.50
            yield other, cost

    def find_weighted_room_path(self, source_room_id, target_room_id):
        if not source_room_id or not target_room_id:
            return None, None
        rooms = self.memory.get("rooms", {})
        if source_room_id not in rooms or target_room_id not in rooms:
            return None, None
        heap = [(0.0, source_room_id)]
        dist = {source_room_id: 0.0}
        prev = {source_room_id: None}
        while heap:
            cur_cost, rid = heapq.heappop(heap)
            if rid == target_room_id:
                break
            if cur_cost > dist.get(rid, float("inf")):
                continue
            for nb, weight in self._neighbors_weighted(rid):
                nd = cur_cost + weight
                if nd < dist.get(nb, float("inf")):
                    dist[nb] = nd
                    prev[nb] = rid
                    heapq.heappush(heap, (nd, nb))
        if target_room_id not in dist:
            return None, None
        path = []
        cur = target_room_id
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        return path, dist[target_room_id]

    def retrieve_target_memory(self, target_object, current_room=None):
        target = normalize_target_object_name(target_object)
        rooms = self.memory.get("rooms", {})
        current_room_id = current_room if current_room in rooms else None
        in_room_candidates = []
        remote_candidates = []
        for room_id, room in rooms.items():
            confirmed = self._room_is_confirmed_v2(room)
            obj = (room.get("objects") or {}).get(target)
            if confirmed and obj and (obj.get("viewpoints") or obj.get("success_records")):
                room_name = normalize_room_name(room.get("room_name"))
                if not (target == "toilet" and room_name != "bathroom" and not obj.get("success_records")):
                    if not (room_name in CORRIDOR_ROOMS and target in TARGET_OBJECTS and not obj.get("success_records")):
                        priority = 1 if obj.get("success_records") else 2
                        score = float(obj.get("confidence", 0.0)) + 0.20 * len(obj.get("success_records") or []) + 0.03 * len(obj.get("viewpoints") or [])
                        in_room_candidates.append((priority, -score, room, obj))
            remote = (room.get("visible_remote_objects") or {}).get(target)
            if confirmed and remote and remote.get("viewpoints"):
                self._validate_remote_link(remote, room_id, target)
                priority = 3 if remote.get("likely_room_id") else 4
                score = float(remote.get("confidence", 0.0)) + (0.10 if remote.get("likely_room_id") else 0.0)
                remote_candidates.append((priority, -score, room, remote))
        if in_room_candidates:
            in_room_candidates.sort(key=lambda x: (x[0], x[1]))
            priority, neg_score, room, obj = in_room_candidates[0]
            path = cost = None
            if current_room_id and current_room_id != room.get("room_id"):
                path, cost = self.find_weighted_room_path(current_room_id, room.get("room_id"))
            prior = self._build_navigation_prior(target, current_room_id, room, obj, path)
            return {
                "found_memory": True,
                "relation": "in_room",
                "target_room_id": room.get("room_id"),
                "target_room_name": room.get("room_name"),
                "object_memory": obj,
                "room_path": path,
                "weighted_room_path_cost": cost,
                "navigation_prior": prior,
                "confidence": min(1.0, max(0.0, -neg_score)),
                "success_backed": bool(obj.get("success_records")),
                "priority": priority,
            }
        if remote_candidates:
            remote_candidates.sort(key=lambda x: (x[0], x[1]))
            priority, neg_score, observer_room, remote_obj = remote_candidates[0]
            target_room_id = remote_obj.get("likely_room_id")
            route_goal = target_room_id or observer_room.get("room_id")
            path = cost = None
            if current_room_id and route_goal and current_room_id != route_goal:
                path, cost = self.find_weighted_room_path(current_room_id, route_goal)
            prior = self._stm2_remote_navigation_prior(target, current_room_id, observer_room, remote_obj, path) if hasattr(self, "_stm2_remote_navigation_prior") else ""
            return {
                "found_memory": True,
                "relation": "visible_remote",
                "observer_room_id": observer_room.get("room_id"),
                "target_room_id": target_room_id,
                "target_room_name": remote_obj.get("likely_room_name") or infer_likely_remote_room(target, ""),
                "object_memory": remote_obj,
                "room_path": path,
                "weighted_room_path_cost": cost,
                "navigation_prior": prior,
                "confidence": min(0.85, max(0.0, -neg_score)),
                "success_backed": False,
                "priority": priority,
            }
        hints = [h for h in self.memory.get("episode_history", []) if h.get("success") and h.get("target_object") == target and h.get("success_unlocalized")]
        if hints:
            return {
                "found_memory": True,
                "relation": "unlocalized_success_hint",
                "target_room_id": None,
                "target_room_name": hints[-1].get("likely_room_name"),
                "object_memory": None,
                "room_path": None,
                "weighted_room_path_cost": None,
                "navigation_prior": "A weak unlocalized success hint exists for %s, likely near a %s. Use only as a soft prior." % (target, hints[-1].get("likely_room_name")),
                "confidence": 0.35,
                "success_backed": False,
                "priority": 5,
            }
        return {
            "found_memory": False,
            "target_room_id": None,
            "target_room_name": None,
            "object_memory": None,
            "room_path": None,
            "weighted_room_path_cost": None,
            "navigation_prior": "No reliable target memory is available for %s." % target,
            "confidence": 0.0,
            "success_backed": False,
        }

    @staticmethod
    def _normalize_candidate_descriptions(candidate_descriptions, num_actions):
        if not candidate_descriptions:
            return {}
        result = {}
        if isinstance(candidate_descriptions, dict):
            for key, value in candidate_descriptions.items():
                if isinstance(value, dict):
                    value = value.get("description") or value.get("Explanation") or value.get("explanation") or value.get("reason") or value.get("Reason") or str(value)
                try:
                    idx = int(key)
                except Exception:
                    continue
                if 1 <= idx <= num_actions:
                    result[idx] = str(value)
        elif isinstance(candidate_descriptions, (list, tuple)):
            for idx, value in enumerate(candidate_descriptions, start=1):
                if idx > num_actions:
                    break
                if isinstance(value, dict):
                    value = value.get("description") or value.get("Explanation") or value.get("explanation") or value.get("reason") or value.get("Reason") or str(value)
                result[idx] = str(value)
        return result

    def shortcut_override_candidate(self, target_memory, localization, candidate_descriptions, original_action=None, num_actions=0, stable_steps=0, step_id=0, cfg=None):
        cfg = cfg or {}
        if not target_memory or not target_memory.get("found_memory") or not target_memory.get("success_backed"):
            return {"action": 0, "confidence": 0.0, "reject_reason": "not_success_backed", "scores": {}}
        if target_memory.get("relation") != "in_room":
            return {"action": 0, "confidence": 0.0, "reject_reason": "remote_visible_only", "scores": {}}
        if int(step_id or 0) < int(cfg.get("topo_memory_min_steps_before_override", 2)):
            return {"action": 0, "confidence": 0.0, "reject_reason": "too_early", "scores": {}}
        if not localization or not localization.get("localized") or stable_steps < int(cfg.get("topo_memory_required_stable_localization_steps", 2)):
            return {"action": 0, "confidence": 0.0, "reject_reason": "localization_unstable", "scores": {}}
        if float(localization.get("confidence") or 0.0) < float(cfg.get("topo_memory_min_localization_confidence_for_override", 0.75)):
            return {"action": 0, "confidence": 0.0, "reject_reason": "localization_unstable", "scores": {}}
        if float(target_memory.get("confidence") or 0.0) < float(cfg.get("topo_memory_min_target_memory_confidence_for_override", 0.75)):
            return {"action": 0, "confidence": 0.0, "reject_reason": "low_target_memory_confidence", "scores": {}}
        path = target_memory.get("room_path") or []
        if path and len(path) - 1 > int(cfg.get("topo_memory_shortcut_max_path_len", 2)):
            return {"action": 0, "confidence": 0.0, "reject_reason": "path_too_long", "scores": {}}
        cost = target_memory.get("weighted_room_path_cost")
        if cost is not None and float(cost) > float(cfg.get("topo_memory_shortcut_max_path_len", 2)) + 1.5:
            return {"action": 0, "confidence": 0.0, "reject_reason": "low_path_confidence", "scores": {}}
        descriptions = self._normalize_candidate_descriptions(candidate_descriptions, int(num_actions or 0))
        if not descriptions:
            return {"action": 0, "confidence": 0.0, "reject_reason": "missing_candidate_descriptions", "scores": {}}
        target_room = str(target_memory.get("target_room_name") or "").lower()
        obj = normalize_target_object_name((target_memory.get("object_memory") or {}).get("object_name") or "")
        words = set(_keywords(target_room)) | set(_keywords(obj)) | {"doorway", "door", "opening", "passage"}
        scores = {}
        best_action = 0
        best_score = 0.0
        best_evidence = ""
        for action, desc in descriptions.items():
            d = _norm_text(desc)
            score = 0.0
            if obj and re.search(r"\b" + re.escape(obj) + r"\b", d):
                score += 0.55
            if target_room and target_room in d:
                score += 0.45
            if any(k in d for k in ["doorway", "open door", "opening", "passage"]) and target_room:
                score += 0.25
            overlap = _keywords(d) & words
            score += min(0.30, 0.08 * len(overlap))
            if any(k in d for k in ["closed", "blocked", "wall", "stairs", "staircase"]):
                score -= 0.35
            score = max(0.0, min(1.0, score))
            scores[int(action)] = {"score": round(score, 4), "description": desc, "overlap": sorted(overlap)}
            if score > best_score:
                best_action, best_score, best_evidence = int(action), score, desc
        if original_action and int(original_action) in scores and scores[int(original_action)]["score"] >= float(cfg.get("topo_memory_override_threshold", 0.80)):
            return {"action": 0, "confidence": scores[int(original_action)]["score"], "reject_reason": "original_action_already_compatible", "scores": scores}
        threshold = float(cfg.get("topo_memory_override_threshold", 0.80))
        margin = float(cfg.get("topo_memory_override_margin", 0.25))
        original_score = scores.get(int(original_action or 0), {}).get("score", 0.0)
        if best_score < threshold or best_score - float(original_score or 0.0) < margin:
            return {"action": 0, "confidence": best_score, "reject_reason": "low_override_margin", "scores": scores, "original_action_memory_score": original_score}
        return {"action": best_action, "confidence": best_score, "evidence": best_evidence, "scores": scores, "original_action_memory_score": original_score, "reject_reason": None}
