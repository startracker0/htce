"""Deterministic tests for HTCE canonical route keys.

Verifies E_exact(pi1, pi2) = 1[sigma(pi1) == sigma(pi2)], where sigma is the
contracted role skeleton implemented by _homeo_path_skeleton() in
src/topo_memory/scene_topo_memory.py (role mapping via _homeo_room_role,
contraction via _homeo_contracted_roles).

These tests are deterministic and offline: they construct a minimal in-memory
room graph and call the canonicalizer directly. No VLM, simulator, or dataset.

Run from repo root:
    python tests/test_homeo_exact_key.py -v
"""
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from topo_memory.scene_topo_memory import (
    _homeo_path_skeleton,
    _homeo_skeleton_similarity,
    normalize_room_name,
)


class _FakeMemory:
    """Minimal stand-in exposing the attributes _homeo_path_skeleton needs."""

    def __init__(self, names):
        self.homeomorphic_transition_contraction_enabled = True
        self.memory = {"rooms": {}}
        for i, name in enumerate(names):
            rid = "r%02d" % i
            self.memory["rooms"][rid] = {"room_id": rid, "room_name": name}


def skeleton(names):
    """sigma(pi): canonical key of a route given as a list of room names."""
    mem = _FakeMemory(names)
    path = ["r%02d" % i for i in range(len(names))]
    return list(_homeo_path_skeleton(mem, path))


def same_key(a, b):
    return skeleton(a) == skeleton(b)


class TestExactKeyPairs(unittest.TestCase):
    """Paired routes from the manuscript's exact-key specification."""

    def test_1_transition_alias_same_key(self):
        # hallway and entryway are both transition roles
        self.assertTrue(same_key(
            ["living room", "hallway", "bedroom"],
            ["living room", "entryway", "bedroom"]))

    def test_2_transition_subdivision_same_key(self):
        self.assertTrue(same_key(
            ["living room", "hallway", "bedroom"],
            ["living room", "entryway", "corridor", "hallway", "bedroom"]))

    def test_3_repeated_anchor_same_key(self):
        self.assertTrue(same_key(
            ["living room", "living room", "hallway", "bedroom"],
            ["living room", "hallway", "bedroom"]))

    def test_4_anchor_replacement_different_key(self):
        self.assertFalse(same_key(
            ["living room", "hallway", "bedroom"],
            ["living room", "hallway", "kitchen"]))

    def test_5_direct_vs_transition_mediated_different_key(self):
        self.assertFalse(same_key(
            ["living room", "bedroom"],
            ["living room", "hallway", "bedroom"]))

    def test_6_anchor_order_change_different_key(self):
        self.assertFalse(same_key(
            ["kitchen", "hallway", "bedroom"],
            ["bedroom", "hallway", "kitchen"]))


class TestNormalization(unittest.TestCase):
    def test_underscores_case_spaces(self):
        self.assertEqual(
            skeleton(["Living_Room", "  HALLWAY ", "BEDROOM"]),
            skeleton(["living room", "hallway", "bedroom"]))

    def test_hall_alias(self):
        self.assertEqual(normalize_room_name("hall"), "hallway")
        self.assertTrue(same_key(
            ["living room", "hall", "bedroom"],
            ["living room", "hallway", "bedroom"]))

    def test_empty_and_uncertain_labels(self):
        # empty / uncertain labels normalize to 'unknown room', which is a
        # transition role in HOMEOMORPHIC_TRANSITION_ROOMS
        self.assertEqual(normalize_room_name(""), "unknown room")
        self.assertEqual(normalize_room_name("uncertain"), "unknown room")
        self.assertEqual(normalize_room_name(None), "unknown room")
        self.assertEqual(skeleton(["living room", "", "bedroom"]),
                         ["living room", "transition", "bedroom"])

    def test_anchorless_route_contracts_to_single_transition(self):
        self.assertEqual(skeleton(["hallway", "corridor", "entryway"]),
                         ["transition"])

    def test_single_anchor_route(self):
        self.assertEqual(skeleton(["bedroom"]), ["bedroom"])

    def test_rewrite_order_invariance(self):
        # adjacent duplicates and consecutive transitions collapse the same
        # way regardless of how many rewrite passes would be needed
        self.assertEqual(
            skeleton(["living room", "living room", "hallway", "hall",
                      "corridor", "bedroom", "bedroom"]),
            ["living room", "transition", "bedroom"])

    def test_idempotence(self):
        # sigma(sigma(pi)) == sigma(pi): feeding skeleton tokens back as room
        # names must reproduce the same skeleton
        for route in (
            ["living room", "hallway", "bedroom"],
            ["living room", "bedroom"],
            ["bedroom"],
            ["hallway", "corridor"],
            ["kitchen", "hallway", "living room", "entryway", "bedroom"],
        ):
            skel = skeleton(route)
            self.assertEqual(skeleton(skel), skel,
                             "not idempotent for %r" % (route,))


class TestExactVsApproximate(unittest.TestCase):
    """Documents that exact-key inequality does NOT imply low S_can.

    Anchor-replacement pairs have different exact keys but normalized edit
    similarity >= 0.6, so the 0.6-threshold table is an approximate-retrieval
    experiment and must stay separate from the exact-key proposition:
    sigma(pi1) != sigma(pi2) with S_can(pi1, pi2) >= 0.6 does not violate
    the exact-key identity.
    """

    def test_anchor_replacement_high_similarity(self):
        a = skeleton(["living room", "hallway", "bedroom"])
        b = skeleton(["living room", "hallway", "kitchen"])
        self.assertNotEqual(a, b)
        s = _homeo_skeleton_similarity(a, b)
        self.assertGreaterEqual(s, 0.6)


if __name__ == "__main__":
    unittest.main()
