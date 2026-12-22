"""Write a single-file copy of kaggle_kd.py with the Market-1501 attribute json embedded (zlib + base64)."""
import base64, sys, zlib
from pathlib import Path

import json
need = set("upblack upwhite upgray upred upyellow upgreen upblue uppurple downblack downwhite downgray downpink downyellow downgreen downblue downpurple downbrown bag backpack handbag hat".split())
full = json.loads(Path(sys.argv[1]).read_text())
small = {sp: dict(ids=v["ids"], cols={n: "".join(str(x) for x in c) for n, c in v["cols"].items() if n in need}) for sp, v in full.items()}
attr = json.dumps(small, separators=(",", ":")).encode()
blob = base64.b64encode(zlib.compress(attr, 9)).decode()
src = Path(__file__).with_name("kaggle_kd.py").read_text()
out = src.replace('ATTR_BLOB = ""', f'ATTR_BLOB = "{blob}"', 1)
Path(sys.argv[2]).write_text(out)
print(len(out), "bytes")
