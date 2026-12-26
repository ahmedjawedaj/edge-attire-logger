"""The small model server in native/ must keep the words of the client, stay local, and patch only the llama.cpp source it knows."""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.short_vlm_client import COLOUR_WORDS, JOINT_LETTERS

NATIVE = Path(__file__).resolve().parents[1] / "native"
SERVER = (NATIVE / "edge_vlm_server.cpp").read_text()
# the three places of clip.cpp that encoder_repack.py changes
CLIP = """struct clip_ctx {
    ggml_backend_buffer_ptr buf;
};
            ctx_clip.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_clip.ctx_data.get(), buft));
                    if (ggml_backend_buft_is_host(buft)) {
                        // for the CPU and Metal backend, we can read directly into the tensor
"""


def repack(source):
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "clip.cpp", Path(d) / "out.cpp"
        a.write_text(source)
        run = subprocess.run([sys.executable, str(NATIVE / "encoder_repack.py"), str(a), str(b)], capture_output=True, text=True)
        return run.returncode, b.read_text() if b.exists() else None


class OnePassServer(unittest.TestCase):
    def test_same_words_and_letters_as_the_client(self):
        words = re.search(r"WORDS = \{(.*?)\};", SERVER).group(1)
        self.assertEqual(tuple(re.findall(r'"(\w+)"', words)), COLOUR_WORDS)
        self.assertEqual(re.search(r'LETTERS = "(\w+)"', SERVER).group(1), JOINT_LETTERS)

    def test_listens_only_on_this_machine(self):
        self.assertEqual(re.findall(r'http\.listen\("([^"]+)"', SERVER), ["127.0.0.1"])

    def test_answers_the_calls_of_the_client(self):
        for path in ("/health", "/props", "/tokenize", "/v1/chat/completions"):
            self.assertIn(f'"{path}"', SERVER)

    def test_encoder_patch(self):
        code, out = repack(CLIP)
        self.assertEqual(code, 0)
        self.assertIn("ggml_backend_buffer_ptr buf_fast; ggml_backend_buffer_ptr buf;", out)
        self.assertIn("ggml_backend_buffer_is_host(cur->buffer)", out)
        self.assertLess(out.index("CPU_REPACK"), out.index("ctx_clip.buf.reset"))

    def test_encoder_patch_refuses_an_unknown_source(self):
        code, out = repack(CLIP.replace("ctx_clip.buf.reset", "ctx_clip.other.reset"))
        self.assertNotEqual(code, 0)
        self.assertIsNone(out)


if __name__ == "__main__":
    unittest.main()
