import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.frame_source import ReplaySource
from src.group_live import GroupDashboard, run
from src.live_clothing_bridge import list_people_cards
from src.person_gate import Detection, PersonGate
from src.vlm_client import MockVLM


def jpeg(color):
    buf = io.BytesIO()
    Image.new("RGB", (240, 160), color).save(buf, "JPEG")
    return buf.getvalue()


class LiveTests(unittest.TestCase):
    def test_group_cards_and_ambiguous_results(self):
        attrs = dict(upper_colour="blue", lower_colour="unknown", outerwear="none",
                     bag="present", glasses="not_visible")
        for count in (1, 2):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root/"source").write_bytes(jpeg("black"))
                source = ReplaySource(dict(stream_id="live", fps=1,
                    frames=[dict(t=t, path="source") for t in (0, .02, .04)]), root)
                client = MockVLM(answer=json.dumps(dict(people=[attrs]*count)))
                dashboard = GroupDashboard(root, 3, "test")
                dets = [Detection((5, 25, 85, 150), .9, jpeg("red")),
                        Detection((130, 35, 215, 155), .9, jpeg("blue"))]
                run(source, lambda frame: dets, PersonGate(), client, dashboard.run_dir, {}, dashboard)
                self.assertEqual(client.calls, 2)
                stats = json.loads((root/"pipeline_stats.json").read_text())
                self.assertEqual(stats["queue_len"], 0)
                self.assertFalse(stats["running"])
                self.assertGreaterEqual(stats["last_vlm"]["queue_s"], 0)
                cards = list_people_cards(root)
                preview = Image.open(root/"frame.jpg")
                for d in dets:
                    self.assertGreater(max(preview.getpixel(d.box[:2])), 80)
                if count == 1:
                    self.assertEqual(len({c["person_id"] for c in cards}), 2)
                    saved = {(root/c["frames"][0]).read_bytes() for c in cards}
                    self.assertEqual(saved, {d.crop for d in dets})
                    self.assertGreaterEqual(stats["last_vlm"]["e2e_job_s"], stats["last_vlm"]["wall_s"])
                else:
                    self.assertEqual(cards, [])
                    self.assertEqual(stats["last_vlm"]["status"], "ambiguous_crop")

    def test_monitor_fails_closed(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from src.group_live import monitor
        with tempfile.TemporaryDirectory() as td:
            args = SimpleNamespace(out=Path(td), max_fps=3, onnx_model="missing.onnx")
            with patch("src.group_live.CameraCaptureThread") as capture:
                with self.assertRaises(FileNotFoundError):
                    monitor(args)
                capture.assert_not_called()
            stats = json.loads((Path(td)/"pipeline_stats.json").read_text())
            self.assertFalse(stats["running"])
            self.assertIn("missing.onnx", stats["error"])

    def test_camera_adapter_reports_overflow(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from src.group_live import monitor

        class Capture:
            ident = 42
            width, height = 240, 160
            error = None

            def __init__(self, hub, **kwargs):
                self.hub = hub
                self.i = 0
                self.image = jpeg("black")

            def start(self):
                self.hub.get_process = self.read

            def read(self):
                import time
                self.i += 1
                return self.image, self.i, time.monotonic()

            def stop(self):
                self.stopped = True

            def join(self, timeout):
                assert self.stopped

        attrs = dict(upper_colour="unknown", lower_colour="unknown", outerwear="unknown",
                     bag="unknown", glasses="not_visible")
        dets = [Detection((5, 25, 85, 150), .9, jpeg("red")),
                Detection((130, 35, 215, 155), .9, jpeg("blue"))]
        client = MockVLM(answer=json.dumps(dict(people=[attrs])))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args = SimpleNamespace(out=root, max_fps=50, onnx_model="test.onnx",
                                   queue_bound=1, max_wait=5, vlm_url="mock", vlm_max_tokens=128,
                                   vlm_timeout=10, device="mock", preview_fps=50, duration=.3)
            with patch("src.group_live.CameraCaptureThread", Capture), \
                    patch("src.group_live.YoloCrops", return_value=lambda frame: dets), \
                    patch("src.group_live.make_client", return_value=client):
                self.assertEqual(monitor(args), 0)
            stats = json.loads((root/"pipeline_stats.json").read_text())
            self.assertEqual((stats["posted"], stats["dropped_jobs"], client.calls), (1, 1, 1))
            events = list(map(json.loads, (root/"events.jsonl").read_text().splitlines()))
            self.assertEqual([e["status"] for e in events],
                             ["queued", "queued", "overflow", "describing", "posted"])
