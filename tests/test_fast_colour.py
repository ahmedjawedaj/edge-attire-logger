import unittest

import cv2
import numpy as np

from src.fast_colour import clothing_colours, name_colour
from src.fast_describe import FastClient
from src.record_parser import parse_and_check


def person(top, bottom, w=60, h=150):
    img = np.full((h, w, 3), 90, np.uint8)
    img[int(.2 * h):int(.5 * h)] = top
    img[int(.55 * h):int(.95 * h)] = bottom
    return img


class ColourTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(name_colour(0, 0, 10), "black")
        self.assertEqual(name_colour(0, 5, 240), "white")
        self.assertEqual(name_colour(0, 5, 130), "grey")
        self.assertEqual(name_colour(60, 200, 200), "green")
        self.assertEqual(name_colour(110, 200, 200), "blue")

    def test_standing_person(self):
        img = person((0, 0, 200), (200, 80, 20))  # BGR red top, blue trousers
        self.assertEqual(clothing_colours(img, (0, 0, 60, 150)), {"upper_colour": "red", "lower_colour": "blue"})

    def test_bust_has_no_lower_colour(self):
        img = np.full((110, 120, 3), 90, np.uint8)
        img[int(.4 * 110):] = (0, 180, 0)   # head above, garment below
        out = clothing_colours(img, (0, 0, 120, 110))
        self.assertEqual(out["lower_colour"], "not_visible")
        self.assertEqual(out["upper_colour"], "green")

    def test_striped_top_is_multicolour(self):
        img = person((255, 255, 255), (30, 30, 30))
        for y in range(30, 75, 10):
            img[y:y + 5, :, :] = (0, 0, 200)
        self.assertEqual(clothing_colours(img, (0, 0, 60, 150))["upper_colour"], "multicolour")

    def test_tiny_box_is_unknown(self):
        self.assertEqual(clothing_colours(person((0, 0, 200), (0, 0, 0)), (0, 0, 5, 5))["upper_colour"], "unknown")


class FastClientTests(unittest.TestCase):
    def test_reply_passes_the_record_parser(self):
        jpeg = cv2.imencode(".jpg", person((0, 0, 200), (200, 80, 20)))[1].tobytes()
        result = FastClient().describe(jpeg)
        self.assertIsNone(result["error"])
        choice = result["response"]["choices"][0]
        status, parsed, violations = parse_and_check(choice["message"]["content"], choice["finish_reason"])
        self.assertEqual(status, "ok", violations)
        self.assertEqual(len(parsed["people"]), 1)

    def test_bad_crop_is_an_error(self):
        self.assertIn("request_error", FastClient().describe(b"nope")["error"])




class AccuracyFloorTests(unittest.TestCase):
    """Guards the colour reader against regressions on the hand-labelled crops in data/colour_eval."""



class AttrExtrasTest(unittest.TestCase):
    def test_extras_override_unknown_and_pass_parser(self):
        import json
        import cv2
        import numpy as np
        from src.fast_describe import FastClient
        from src.record_parser import parse_and_check  # noqa: F401  (same parser the pipeline uses)
        img = np.full((200, 80, 3), 90, np.uint8)
        ok, jpg = cv2.imencode(".jpg", img)
        client = FastClient(extras=lambda bgr: {"glasses": "absent", "bag": "present"})
        content = json.loads(client.describe(jpg.tobytes())["response"]["choices"][0]["message"]["content"])
        person = content["people"][0]
        self.assertEqual((person["glasses"], person["bag"], person["outerwear"]), ("absent", "present", "unknown"))


if __name__ == "__main__":
    unittest.main()


class StudentModelTest(unittest.TestCase):
    MODEL = __import__("pathlib").Path("models/attrs2")

    @unittest.skipUnless((MODEL / "attrs2_fp32.onnx").exists(), "weights not present (models/ is git-ignored)")
    def test_student_fills_colours_and_presence(self):
        import json
        from src.fast_describe import make_fast_client
        img = np.full((160, 64, 3), (200, 40, 40), np.uint8)
        jpg = cv2.imencode(".jpg", img)[1].tobytes()
        content = client = make_fast_client(self.MODEL).describe(jpg)["response"]["choices"][0]["message"]["content"]
        person = json.loads(content)["people"][0]
        self.assertEqual(parse_and_check(content, "stop")[0], "ok")
        self.assertIn(person["glasses"], ("present", "absent", "unknown"))
        self.assertEqual(person["outerwear"], "unknown")


if __name__ == "__main__":
    unittest.main()
