#!/usr/bin/env python3
"""Passage inspection page (spec section 6.1: "inspect every selected passage manually").

Shows one filmstrip per candidate passage (ground-truth face span plus 2 s before and after),
plus full-frame navigation across the recording, and records:
usable or not, second person visible, exact first/last frame where the person is visible,
and a note. This is NOT attribute labelling: clothing is annotated later, blind to model outputs.

    python scripts/inspect_passages.py --frames D:/A2_data/chokepoint/frames --cameras P1E:C1 P1L:C1 ...
    then open http://127.0.0.1:8095/

Results are saved after every passage to the chosen --out file (by default
data/manifests/passages_inspection_v1.csv). Use --blind and a separate --out file for an independent
reviewer; the page then shows only that reviewer's own decisions. Re-saving a passage overwrites its row.

/save validates with the composer's shared validator (src/data/passage_validation.py): enums, real ordered
in-range frame boundaries whose frame files exist, and agreement between the submitted passage id and the
selected row. The browser checks are only a convenience; the server is the authority and answers an invalid
save with HTTP 400 listing every reason, writing nothing.
"""
import argparse
import csv
import datetime
import html
import json
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from data.passage_validation import Problem, validate_passage_row  # noqa: E402

CANDIDATES = REPO / "data" / "manifests" / "passages_candidates_v1.csv"
OUT = REPO / "data" / "manifests" / "passages_inspection_v1.csv"
FIELDS = ["passage_id", "usable", "second_person", "first_visible_frame", "last_visible_frame", "note",
          "inspector", "inspected_at"]
PAD_FRAMES = 60   # 2 s each side of the ground-truth span
STEP = 6          # one thumbnail every 6 frames (5 per second)

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Passage check</title><style>
body{font:14px system-ui;margin:12px;background:#f6f6f6;color:#222}
.strip{display:flex;flex-wrap:wrap;gap:4px}
.t{position:relative;cursor:pointer;border:3px solid transparent}
.t img{width:150px;display:block}
.t span{position:absolute;left:2px;top:2px;background:#000a;color:#fff;font-size:11px;padding:0 3px}
.t.gt{border-color:#4a90d9}.t.first{border-color:#2a2}.t.last{border-color:#d22}
.bar{position:sticky;top:0;background:#fff;padding:8px;border:1px solid #ccc;margin-bottom:8px;z-index:2}
.viewer{background:#fff;border:1px solid #ccc;padding:10px;margin-bottom:10px}
.viewer img{display:block;max-width:95vw;max-height:65vh;object-fit:contain;margin:8px 0}
button{font-size:14px;padding:6px 12px;margin-right:6px}
label{margin-right:14px}
</style></head><body>
<div class="bar">
<b>%(idx1)d / %(total)d</b> &middot; %(pid)s &middot; subject %(subject)s &middot; %(portal)s%(direction)s camera C%(camera)s
&middot; day %(day)s &middot; done: %(done)d
<div style="margin-top:6px">
<label><input type="radio" name="u" value="yes" %(u_yes)s> usable</label>
<label><input type="radio" name="u" value="no" %(u_no)s> unusable</label>
<label><input type="checkbox" id="second" %(second)s> second person visible</label>
first visible: <b id="fv">%(fv)s</b> &middot; last visible: <b id="lv">%(lv)s</b>
&middot; note <input id="note" size="30" value="%(note)s">
</div><div style="margin-top:6px">
<button onclick="save(-1)">&larr; prev</button><button onclick="save(1)"><b>save &amp; next &rarr;</b></button>
<span id="msg" role="alert" style="color:#b3261e;font-weight:700"></span>
<span style="color:#666">Use full-frame boundary buttons; thumbnail click = first, shift+click = last &middot; blue = face labelled in ground truth
&middot; keys: u usable, x unusable, s second person, Enter save&amp;next</span>
</div></div>
<div class="viewer">
<b>Full-frame review:</b> <span id="current-label"></span> of %(recording_first)d–%(recording_last)d
· %(stored_frames)d stored frames (gaps are skipped)
<div><button onclick="stepTo(%(recording_first)d)">start</button><button onclick="step(-60)">-60</button>
<button onclick="step(-10)">-10</button><button onclick="step(-1)">previous frame</button>
<button onclick="step(1)">next frame</button><button onclick="step(10)">+10</button>
<button onclick="step(60)">+60</button><button onclick="stepTo(%(recording_last)d)">end</button>
<button id="play" onclick="togglePlay()">play</button>
<input id="jump" type="number" min="%(recording_first)d" max="%(recording_last)d" value="%(start_frame)d" size="8">
<button onclick="stepTo(document.getElementById('jump').value)">go to frame</button></div>
<img id="large" alt="Full camera frame" src="/img?rec=%(recording_url)s&amp;f=%(start_frame)d">
<a id="full-size" target="_blank" rel="noopener" href="/img?rec=%(recording_url)s&amp;f=%(start_frame)d">open original pixels</a>
<button onclick="fv=current;mark()">set first visible to this frame</button>
<button onclick="lv=current;mark()">set last visible to this frame</button>
<span>Arrow keys step one stored frame; a jump to a missing number selects the nearest stored frame.
Space plays or pauses. Use the thumbnails for a quick overview.</span>
</div>
<div class="strip">%(thumbs)s</div>
<script>
let fv=%(fv_js)s, lv=%(lv_js)s;
const rec=%(recording_js)s, frames=%(frames_js)s;
let current=%(start_frame)d, frameIndex=frames.indexOf(current), timer=null;
function nearestIndex(n){let lo=0,hi=frames.length;
 while(lo<hi){const mid=Math.floor((lo+hi)/2);if(frames[mid]<n)lo=mid+1;else hi=mid;}
 if(lo===0)return 0;if(lo===frames.length)return frames.length-1;
 return n-frames[lo-1]<=frames[lo]-n?lo-1:lo;}
function showFrame(){current=frames[frameIndex];
 const source='/img?rec='+encodeURIComponent(rec)+'&f='+current;
 document.getElementById('large').src=source;
 document.getElementById('full-size').href=source;
 document.getElementById('current-label').textContent=current;
 document.getElementById('jump').value=current;}
function stepTo(raw){const n=Number(raw);if(!Number.isInteger(n))return;
 frameIndex=nearestIndex(n);showFrame();}
function step(delta){frameIndex=Math.max(0,Math.min(frames.length-1,frameIndex+delta));showFrame();}
function togglePlay(){const button=document.getElementById('play');
 if(timer){clearInterval(timer);timer=null;button.textContent='play';return;}
 timer=setInterval(()=>{if(frameIndex>=frames.length-1){togglePlay();return;}step(1);},200);
 button.textContent='pause';}
function mark(){document.querySelectorAll('.t').forEach(e=>{const f=+e.dataset.f;
 e.classList.toggle('first',f===fv);e.classList.toggle('last',f===lv);});
 document.getElementById('fv').textContent=fv===null?'-':fv;document.getElementById('lv').textContent=lv===null?'-':lv;}
document.querySelectorAll('.t').forEach(e=>e.onclick=ev=>{const f=+e.dataset.f;stepTo(f);
 if(ev.shiftKey)lv=f;else fv=f;mark();});
stepTo(current);mark();
function save(dir){const u=document.querySelector('input[name=u]:checked');const m=document.getElementById('msg');
 if(!u){m.textContent='Choose usable or unusable first.';return;}
 if(u.value==='yes'&&(fv===null||lv===null)){m.textContent='Usable passage: click the FIRST visible frame and Shift+click the LAST visible frame before saving.';return;}
 if(u.value==='yes'&&fv>lv){m.textContent='First visible frame is after the last one. Click again to fix.';return;}
 const q=new URLSearchParams({pid:'%(pid)s',usable:u.value,second:document.getElementById('second').checked?'yes':'no',
  fv:fv===null?'':fv,lv:lv===null?'':lv,note:document.getElementById('note').value,dir:dir,idx:%(idx)d});
 location='/save?'+q.toString();}
document.onkeydown=e=>{if(['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName))return;
 if(e.key==='u')document.querySelector('input[value=yes]').checked=true;
 if(e.key==='x')document.querySelector('input[value=no]').checked=true;
 if(e.key==='s')document.getElementById('second').click();
 if(e.key==='ArrowLeft'){e.preventDefault();step(-1);}
 if(e.key==='ArrowRight'){e.preventDefault();step(1);}
 if(e.key===' '){e.preventDefault();togglePlay();}
 if(e.key==='Enter')save(1);};
</script></body></html>"""


def load_results(path=OUT):
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [row["passage_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} contains duplicate passage IDs; resolve them before reviewing")
    return dict(zip(ids, rows))


def save_results(results, path=OUT):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for pid in sorted(results):
            w.writerow(results[pid])
    tmp.replace(path)


def reviewer_output(out_path, inspector, blind=False, explicit_out=False):
    """Resolve one reviewer's file without showing another reviewer's decisions."""
    path = Path(out_path).expanduser().resolve()
    if not inspector or not inspector.strip():
        raise ValueError("--inspector must identify the reviewer")
    if blind:
        if not explicit_out or path == OUT.resolve():
            raise ValueError("blind review needs a separate --out file, not the primary inspection file")
        existing = load_results(path)
        other = {row.get("inspector") for row in existing.values()} - {inspector}
        if other:
            raise ValueError(f"blind review file contains another reviewer's decisions: {sorted(other)}")
    return path


def _integer_field(query, name, problems, allowed=None):
    """Parse one integer query parameter, reporting a validation problem instead of raising on text."""
    raw = query.get(name, "")
    try:
        value = int(str(raw).strip())
    except ValueError:
        problems.append(Problem("not_an_integer", name, f"{name} must be an integer, got {raw!r}"))
        return None
    if allowed is not None and value not in allowed:
        problems.append(Problem("out_of_range", name,
                                f"{name} must be one of {sorted(allowed)}, got {value}"))
        return None
    return value


def validate_save(query, passages, frames_root=None):
    """Check one /save request. Returns (idx, direction, row, problems); problems empty means safe to write.

    The row is validated with the same shared validator the composer uses (src/data/passage_validation.py),
    so the page cannot save a row that composition would later reject, and malformed query text produces a
    validation problem rather than an exception.
    """
    problems = []
    idx = _integer_field(query, "idx", problems)
    if idx is not None and not 0 <= idx < len(passages):
        problems.append(Problem("index_out_of_range", "idx",
                                f"idx {idx} is outside the inspected passages (0-{len(passages) - 1})"))
        idx = None
    direction = _integer_field(query, "dir", problems, allowed={-1, 0, 1})
    pid = str(query.get("pid", "")).strip()
    if not pid:
        problems.append(Problem("passage_id_missing", "pid", "pid (passage id) missing"))
    row = {"passage_id": pid, "usable": query.get("usable"), "second_person": query.get("second"),
           "first_visible_frame": query.get("fv", ""), "last_visible_frame": query.get("lv", ""),
           "note": query.get("note", "")}
    if idx is not None:
        problems += validate_passage_row(row, passages[idx], frames_root=frames_root,
                                         expect_passage_id=pid or None)
    return idx, direction, row, problems


def problem_report(problems, pid):
    """The 400 body: every reason, with its stable code, and an explicit 'nothing was written'."""
    lines = [f"Not saved: {len(problems)} problem(s) with passage {pid or '(no id)'}:"]
    lines += [f"  - {p.message} [{p.code}]" for p in problems]
    lines.append("Nothing was written. Go back, fix the passage check and save again.")
    return "\n".join(lines) + "\n"


def build_handler(frames_root, passages, results, inspector, out_path=OUT, now=None):
    """The inspection page's request handler, independent of argparse so it can be served and tested."""
    frames_root = Path(frames_root)
    timestamp = now or (lambda: datetime.datetime.now().isoformat(timespec="seconds"))

    def frame_dir(p):
        return frames_root / p["recording"]

    frame_cache = {}

    def stored_frames(p):
        recording = p["recording"]
        if recording not in frame_cache:
            frame_cache[recording] = sorted(int(path.stem) for path in frame_dir(p).glob("*.jpg")
                                            if path.stem.isdigit())
        return frame_cache[recording]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype="text/html; charset=utf-8", code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def bad_request(self, msg):
            return self.send(msg.encode(), "text/plain; charset=utf-8", 400)

        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            q = dict(urllib.parse.parse_qsl(url.query, keep_blank_values=True))  # empty note/frames are valid
            if url.path == "/img":
                rec = q.get("rec", "")
                try:
                    number = int(str(q.get("f", "")).strip())
                except ValueError:
                    return self.bad_request(f"f must be an integer, got {q.get('f')!r}")
                if not rec:
                    return self.bad_request("rec (recording) missing")
                path = (frames_root / rec / f"{number:08d}.jpg").resolve()
                if frames_root.resolve() not in path.parents or not path.exists():
                    return self.send(b"not found", "text/plain", 404)
                return self.send(path.read_bytes(), "image/jpeg")
            if url.path == "/save":
                idx, direction, row, problems = validate_save(q, passages, frames_root)
                if problems:
                    return self.bad_request(problem_report(problems, row["passage_id"]))
                previous = results.get(row["passage_id"])
                results[row["passage_id"]] = {**{k: "" for k in FIELDS}, **row,
                                              "inspector": inspector, "inspected_at": timestamp()}
                try:
                    save_results(results, out_path)
                except OSError as exc:
                    if previous is None:
                        results.pop(row["passage_id"], None)
                    else:
                        results[row["passage_id"]] = previous
                    return self.bad_request(f"cannot save passage: {exc}; nothing was saved")
                nxt = max(0, min(len(passages) - 1, idx + direction))
                self.send_response(302)
                self.send_header("Location", f"/?i={nxt}")
                return self.end_headers()
            if url.path == "/":
                if "i" in q:
                    try:
                        i = int(str(q["i"]).strip())
                    except ValueError:
                        return self.bad_request(f"i must be an integer, got {q['i']!r}")
                    if not 0 <= i < len(passages):
                        return self.bad_request(f"i {i} is outside the inspected passages "
                                                f"(0-{len(passages) - 1})")
                else:  # resume at the first passage not yet inspected
                    i = next((k for k, p in enumerate(passages) if p["passage_id"] not in results), 0)
                p = passages[i]
                r = results.get(p["passage_id"], {})
                available = stored_frames(p)
                if not available:
                    return self.bad_request(f"no JPEG frames found for {p['recording']} under {frames_root}")
                gt0, gt1 = int(p["gt_first_frame"]), int(p["gt_last_frame"])
                lo = max(int(p["recording_first_frame"]), gt0 - PAD_FRAMES)
                hi = min(int(p["recording_last_frame"]), gt1 + PAD_FRAMES)
                thumbs = []
                overview = [number for number in available if lo <= number <= hi]
                for fnum in overview[::STEP]:
                    cls = "t gt" if gt0 <= fnum <= gt1 else "t"
                    thumbs.append(f'<div class="{cls}" data-f="{fnum}"><img loading="lazy" '
                                  f'src="/img?rec={urllib.parse.quote(p["recording"])}&f={fnum}"><span>{fnum}</span></div>')
                fv, lv = r.get("first_visible_frame") or "", r.get("last_visible_frame") or ""
                requested_start = int(fv) if fv else lo
                start_frame = min(available, key=lambda number: (abs(number - requested_start), number))
                body = PAGE % {
                    "idx": i, "idx1": i + 1, "total": len(passages), "pid": html.escape(p["passage_id"]),
                    "subject": p["subject_id"],
                    "portal": p["portal"], "direction": p["direction"], "camera": p["camera"],
                    "day": p["recording_day"], "done": sum(1 for x in passages if x["passage_id"] in results),
                    "recording_first": available[0], "recording_last": available[-1],
                    "stored_frames": len(available), "frames_js": json.dumps(available),
                    "recording_js": json.dumps(p["recording"]).replace("<", "\\u003c"),
                    "recording_url": html.escape(urllib.parse.quote(p["recording"])),
                    "start_frame": start_frame,
                    "u_yes": "checked" if r.get("usable") == "yes" else "",
                    "u_no": "checked" if r.get("usable") == "no" else "",
                    "second": "checked" if r.get("second_person") == "yes" else "",
                    "fv": fv or "-", "lv": lv or "-", "fv_js": json.dumps(int(fv) if fv else None),
                    "lv_js": json.dumps(int(lv) if lv else None), "note": html.escape(r.get("note", "")),
                    "thumbs": "\n".join(thumbs) or "<p>No frames found for this passage (check --frames).</p>",
                }
                return self.send(body.encode())
            self.send(b"not found", "text/plain", 404)

    return Handler


def load_candidates(cameras, subjects, candidates_path=CANDIDATES, passage_ids=None):
    """Candidate passages for the requested portal/direction:camera pairs and subject split, sorted by id."""
    wanted = {tuple(x.split(":")) for x in cameras}
    with open(candidates_path, newline="") as f:
        passages = [r for r in csv.DictReader(f) if (r["portal"] + r["direction"], f"C{r['camera']}") in wanted]
    if subjects != "all":
        split = json.loads((REPO / "data" / "manifests" / "split_v1.json").read_text())
        keep = set(split[f"{subjects}_subjects"])
        passages = [r for r in passages if r["subject_id"] in keep]
    if passage_ids is not None:
        keep_ids = set(passage_ids)
        passages = [r for r in passages if r["passage_id"] in keep_ids]
    passages.sort(key=lambda r: r["passage_id"])
    return passages


def read_passage_ids(path):
    """One passage_id per non-empty, non-comment line."""
    ids = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(line.split(",")[0].strip())
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, type=Path, help="root with <recording>/<frame>.jpg folders")
    ap.add_argument("--cameras", nargs="+", required=True,
                    help="portal+direction:camera to inspect, e.g. P1E:C1 P1L:C1 P2E:C2 P2L:C1")
    ap.add_argument("--subjects", choices=["test", "dev", "all"], default="test",
                    help="which split's subjects to inspect (B0 streams use test subjects only)")
    ap.add_argument("--candidates", type=Path, default=CANDIDATES,
                    help="candidate CSV (use the DATA-02 pilot subset for a fixed 12-passage list)")
    ap.add_argument("--passage-ids", type=Path, default=None,
                    help="optional text file of passage_id lines to keep (e.g. data02_pilot_v12/passage_ids.txt)")
    ap.add_argument("--inspector", default="annotator1")
    ap.add_argument("--out", type=Path, default=None,
                    help="this reviewer's CSV; use a different file for each independent reviewer")
    ap.add_argument("--blind", action="store_true",
                    help="require a separate output and refuse to show another reviewer's decisions")
    ap.add_argument("--port", type=int, default=8095)
    args = ap.parse_args()

    passage_ids = read_passage_ids(args.passage_ids) if args.passage_ids else None
    passages = load_candidates(args.cameras, args.subjects, candidates_path=args.candidates,
                               passage_ids=passage_ids)
    if not passages:
        ap.error("no passages matched the selected cameras and subjects")
    if passage_ids is not None and len(passages) != len(set(passage_ids)):
        missing = sorted(set(passage_ids) - {p["passage_id"] for p in passages})
        ap.error(f"--passage-ids requested {len(set(passage_ids))} ids but matched {len(passages)}; missing: {missing}")
    try:
        out_path = reviewer_output(args.out or OUT, args.inspector, args.blind,
                                   explicit_out=args.out is not None)
    except ValueError as exc:
        ap.error(str(exc))
    results = load_results(out_path)
    handler = build_handler(args.frames, passages, results, args.inspector, out_path=out_path)
    print(f"{len(passages)} passages to inspect ({sum(1 for p in passages if p['passage_id'] in results)} done); "
          f"answers -> {out_path}; open http://127.0.0.1:{args.port}/")
    ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
