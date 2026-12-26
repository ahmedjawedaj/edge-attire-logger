"""LooksGate with made-up looks: the crop is a colour name, its vector is that colour's axis."""
import unittest

import numpy as np

from src.looks_gate import LooksGate
from src.person_gate import Detection

AXIS = {"red": (1, 0, 0), "blue": (0, 1, 0), "red turned": (.5, 0, .75 ** .5)}  # "red turned" is only half like "red"


class Embed:
    def __init__(self):
        self.calls = 0

    def __call__(self, crop):
        self.calls += 1
        return np.array(AXIS[crop], float)


def person(x, colour, y=100, height=200, confidence=.9):
    return Detection((x, y, x + height * .4, y + height), confidence, colour)


def make(**kwargs):
    embed = Embed()
    return LooksGate(embed, capacity=8, max_wait=9., threshold=.5, hits=2, max_blind=3., **kwargs), embed


class LooksGateTests(unittest.TestCase):
    def ids(self, gate, frames):
        found = []
        for now, detections in frames:
            found += [e.track_id for e in gate.update(now, detections)[0]]
        return found

    def test_neighbour_does_not_inherit_a_track(self):
        gate, _ = make()
        frames = [(1., [person(100, "red")]), (1.25, [person(105, "red")]),
                  # red has left, blue stands almost where red was
                  (2., [person(110, "blue")]), (2.25, [person(112, "blue")])]
        self.assertEqual(len(self.ids(gate, frames)), 2)

    def test_single_person_may_turn_during_a_pause(self):
        gate, _ = make()
        frames = [(1., [person(100, "red")]), (1.25, [person(110, "red")]), (2.2, [person(120, "red turned")]), (2.45, [person(125, "red turned")])]
        self.assertEqual(len(self.ids(gate, frames)), 1)

    def test_the_same_change_next_to_somebody_else_is_a_new_person(self):
        gate, _ = make()
        blue = person(400, "blue")
        frames = [(1., [person(100, "red"), blue]), (1.25, [person(110, "red"), blue]),
                  (2.2, [person(120, "red turned"), blue]), (2.45, [person(125, "red turned"), blue])]
        self.assertEqual(len(self.ids(gate, frames)), 3)

    def test_crossing_people_keep_their_ids(self):
        gate, _ = make()
        self.ids(gate, [(1., [person(100, "red"), person(160, "blue")]), (1.25, [person(110, "red"), person(150, "blue")])])
        before = {gate.visible[k][0]: k for k in gate.visible}
        gate.update(1.75, [person(135, "blue"), person(128, "red")])
        after = {gate.visible[k][0]: k for k in gate.visible}
        self.assertEqual(before[110], after[128])
        self.assertEqual(before[150], after[135])

    def test_lost_person_comes_back_under_the_old_id(self):
        gate, _ = make()
        first = self.ids(gate, [(1., [person(100, "red")]), (1.25, [person(110, "red")]), (1.5, []), (2., []), (2.5, [])])
        again = self.ids(gate, [(3., [person(200, "red")]), (3.25, [person(210, "red")])])
        self.assertEqual((len(first), again, gate.merged), (1, [], 1))
        self.assertEqual(list(gate.visible), first)
        (join,) = gate.joins
        self.assertEqual((join["old_id"], join["likeness"], join["gap_s"], join["crop"]), (first[0], 1., 1.75, "red"))
        gate.update(3.5, [person(215, "red")])
        self.assertEqual(gate.joins, [])  # reported once

    def test_another_person_in_the_same_place_is_new(self):
        gate, _ = make()
        self.ids(gate, [(1., [person(100, "red")]), (1.25, [person(110, "red")]), (1.5, []), (2., []), (2.5, [])])
        self.assertEqual(len(self.ids(gate, [(3., [person(200, "blue")]), (3.25, [person(210, "blue")])])), 1)

    def test_a_later_visit_is_a_new_record(self):
        gate, _ = make()
        self.ids(gate, [(1., [person(100, "red")]), (1.25, [person(110, "red")])])
        self.assertEqual(len(self.ids(gate, [(9., [person(110, "red")]), (9.25, [person(115, "red")])])), 1)

    def test_two_people_on_screen_together_are_never_joined(self):
        gate, _ = make()
        frames = [(1., [person(100, "red"), person(400, "red")]), (1.25, [person(100, "red"), person(400, "red")]),
                  (1.5, [person(400, "red")]), (1.75, [person(400, "red")])]
        self.assertEqual(len(self.ids(gate, frames)), 2)
        self.assertEqual(gate.merged, 0)

    def test_one_clear_person_costs_no_look(self):
        gate, embed = make()
        self.ids(gate, [(1 + i / 4, [person(100 + 4 * i, "red")]) for i in range(8)])
        self.assertEqual(embed.calls, 0)

    def test_old_people_are_forgotten(self):
        gate, _ = make()
        for i in range(40):
            gate.update(1 + 10 * i, [person(100, "red")])
            gate.update(1.25 + 10 * i, [person(100, "red")])
        self.assertLess(len(gate._looks), 3)
        self.assertLess(len(gate._confirmed), 3)

    def test_half_likeness_is_not_enough_to_join(self):
        gate, _ = make()
        self.ids(gate, [(1., [person(100, "red")]), (1.25, [person(110, "red")]), (1.5, []), (2., []), (2.5, [])])
        self.assertEqual(len(self.ids(gate, [(3., [person(200, "red turned")]), (3.25, [person(210, "red turned")])])), 1)
        self.assertEqual(gate.joins, [])

    def test_time_must_go_forward(self):
        gate, _ = make()
        gate.update(1., [])
        with self.assertRaises(ValueError):
            gate.update(1., [])

    def test_group_mode_asks_for_three_sightings_only_in_a_group(self):
        gate, _ = make(group=2)
        red, blue = person(100, "red"), person(400, "blue")
        self.assertEqual(self.ids(gate, [(1., [red]), (1.25, [red])]), [1])  # alone: two sightings
        self.assertEqual(self.ids(gate, [(1.5, [red, blue]), (1.75, [red, blue])]), [])
        self.assertEqual(self.ids(gate, [(2., [red, blue])]), [2])
        self.assertEqual(self.ids(gate, [(20., [red]), (20.25, [red])]), [3])  # the group is long gone: two again

    def test_group_mode_continues_a_lost_person_who_looks_a_bit_different(self):
        for group, records in ((0, 3), (2, 2)):
            gate = LooksGate(lambda crop: np.array({"red": (1, 0, 0), "red later": (.8, .6, 0), "blue": (0, 0, 1)}[crop], float),
                             capacity=8, max_wait=9., threshold=.5, hits=2, group=group)
            blue = person(700, "blue")
            frames = [(1 + k / 4, [person(100 + 10 * k, "red"), blue]) for k in range(4)]
            frames += [(3 + k / 4, [blue]) for k in range(2)] + [(3.5 + k / 4, [person(180 + 10 * k, "red later"), blue]) for k in range(4)]
            self.assertEqual(len(self.ids(gate, frames)), records)


if __name__ == "__main__":
    unittest.main()
