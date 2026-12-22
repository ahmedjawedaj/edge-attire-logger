"""Write the single-paste Kaggle notebook for the VLM fine-tune.

  python training/build_vlm_script.py <market_attr.json> <vlm_labels.b64> <out.py> <out.ipynb>
"""
import base64, json, sys, zlib
from pathlib import Path

here = Path(__file__).parent
need = set("upblack upwhite upgray upred upyellow upgreen upblue uppurple downblack downwhite downgray downpink downyellow downgreen downblue downpurple downbrown bag backpack handbag hat".split())
full = json.loads(Path(sys.argv[1]).read_text())
small = {sp: dict(ids=v["ids"], cols={n: "".join(str(x) for x in c) for n, c in v["cols"].items() if n in need}) for sp, v in full.items()}
attr_blob = base64.b64encode(zlib.compress(json.dumps(small, separators=(",", ":")).encode(), 9)).decode()
kd = (here / "kaggle_kd.py").read_text().replace('ATTR_BLOB = ""', f'ATTR_BLOB = "{attr_blob}"', 1)
kd = kd[:kd.index("\ndef main():")]
vlm = (here / "kaggle_vlm_lora.py").read_text().replace('LABEL_BLOB = ""', f'LABEL_BLOB = "{Path(sys.argv[2]).read_text().strip()}"', 1)
Path(sys.argv[3]).write_text(kd + "\n\n" + vlm)
cells = [
    "!pip install -q -U transformers peft accelerate 2>&1 | tail -2",
    "import os, sys; os.environ['USE_HUB_KERNELS'] = 'NO'; sys.argv = ['vlm', '--base', 'Qwen/Qwen3.5-0.8B', '--size', '96x192', '--bs', '8', '--accum', '1', '--lr', '1e-4', '--fmt', 'v3', '--oversample']  # add '--smoke' for a 2 minute check",
    Path(sys.argv[3]).read_text(),
]
nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c.splitlines(True)} for c in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(sys.argv[4]).write_text(json.dumps(nb))
print(Path(sys.argv[3]).stat().st_size, "bytes")
