import math
import unittest

from src import short_vlm_client as c


def choice(text, letters=None):
    content = [{"token": w, "logprob": 0.0} for w in text.split()]
    if letters:
        content[2]["top_logprobs"] = [{"token": " " + k, "logprob": math.log(p)} for k, p in letters.items()]
    return {"message": {"content": text}, "logprobs": {"content": content}}


class JointAnswer(unittest.TestCase):
    def test_forty_letters_cover_every_combination_once(self):
        self.assertEqual(len(c.JOINT), 40)
        self.assertEqual(len(set(c.JOINT.values())), 40)
        self.assertEqual(c.JOINT["A"], ("none", 0, 0, 0))
        self.assertEqual(c.JOINT["C"], ("none", 0, 1, 0))
        self.assertEqual(c.JOINT["o"], ("other", 1, 1, 1))

    def test_attribute_probability_is_summed_over_letters(self):
        # The single best letter has no glasses, but two others with glasses add up to more than half.
        person, extra = c.parse_joint(choice("grey blue A", {"A": .4, "C": .35, "D": .25}))
        self.assertEqual(person["glasses"], "present")
        self.assertEqual((person["upper_colour"], person["outerwear"], extra["hat"]), ("grey", "none", "absent"))

    def test_threshold_applies_to_the_summed_probability(self):
        ch = choice("multi black A", {"A": .7, "C": .3})
        self.assertEqual(c.parse_joint(ch)[0]["glasses"], "absent")
        self.assertEqual(c.parse_joint(ch, {"glasses": .25})[0]["glasses"], "present")
        self.assertEqual(c.parse_joint(ch)[0]["upper_colour"], "multicolour")

    def test_outerwear_kinds_add_up_before_the_decision(self):
        jacket, hoodie = "Y", "Q"
        self.assertEqual((c.JOINT[jacket][0], c.JOINT[hoodie][0]), ("jacket", "hoodie"))
        self.assertEqual(c.parse_joint(choice("black blue A", {"A": .45, jacket: .35, hoodie: .2}))[0]["outerwear"], "jacket")

    def test_grammar_forces_colour_colour_letter(self):
        ids = {}
        grammar = c.joint_grammar(lambda text: [ids.setdefault(text, len(ids) + 100)])
        groups = grammar.removeprefix("root ::= ").split(") (")
        self.assertEqual([g.count("<[") for g in groups], [len(c.COLOUR_WORDS), len(c.COLOUR_WORDS), 40])
        self.assertIn(f"<[{ids['nv']}]>", groups[0])
        self.assertIn(f"<[{ids[' nv']}]>", groups[1])  # legs out of view is a valid second word
        self.assertIn(f"<[{ids[' C']}]>", groups[2])
        self.assertNotIn(f"<[{ids[' C']}]>", groups[1])  # the letter can no longer take the place of the trouser colour

    def test_no_grammar_when_a_word_is_split_into_pieces(self):
        self.assertIsNone(c.joint_grammar(lambda text: [1, 2] if text == " purple" else [1]))

    def test_bad_answers_are_rejected(self):
        self.assertIsNone(c.parse_joint(choice("grey blue")))
        self.assertIsNone(c.parse_joint(choice("grey blue none")))


if __name__ == "__main__":
    unittest.main()
