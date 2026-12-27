"""Score a VLM on every labelled ChokePoint visit, not only the 11 minute test video.

  python -m scripts.bench_visits crops  FRAMES_DIR GROUNDTRUTH_DIR detector.onnx OUT_DIR
  python -m scripts.bench_visits ask    OUT_DIR TAG --server http://127.0.0.1:8082
  python -m scripts.bench_visits score  OUT_DIR TAG

`crops` runs the real person gate at 4 fps (two hits, better of the two crops) and keeps the first crop of each
visit whose box holds the labelled person's eyes. Each visit is run at four start phases, because a camera can
catch a person at any moment. `score` resamples whole outfits for the 95 percent interval.
FRAMES_DIR holds one folder per recording (P1E_S1_C1, P2L_S1_C1.1, ...) with the original JPEG names.
"""
import argparse
import csv
import json
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLOTHING = ROOT / "data/manifests/clothing"
LABELS = (CLOTHING / "attributes_suite_agreed41_v1.json", CLOTHING / "attributes_previewer_v1.json")  # later files win
PASSAGES = ROOT / "data/manifests/passages_candidates_v1.csv"
FIELDS = ["upper_colour", "lower_colour", "outerwear", "bag", "glasses"]
VIDEO_PEOPLE = {f"{i:04d}" for i in range(20, 28)}  # the 11 minute test video, P1E camera 1
PHASES = (0, 2, 4, 6)
CORRECTIONS = LABELS[0].parent / "glasses_corrections_v1.json"


def norm(value):
    return re.sub(r"\bgray\b", "grey", str(value).lower().strip())


def load_labels(paths=LABELS, corrected=False):
    labels = {(k["subject_id"], k["view"]): dict(k["attributes"]) for p in paths for k in json.loads(p.read_text())["keys"]}
    for c in json.loads(CORRECTIONS.read_text())["corrections"] if corrected else []:
        label = labels[(c["subject_id"], c["view"])]
        assert label[c["field"]] == c["from"], c
        label[c["field"]] = c["to"]
    return labels


def view_of(recording):
    parts = recording.split(".")[0].split("_")
    return f"{parts[0]}_{parts[2]}"


def correct(field, label, answer, strict=False):
    """Outerwear is scored as worn or not worn. Strict also rejects "unknown" when something is worn."""
    label, answer = norm(label), norm(answer)
    if field != "outerwear":
        return label == answer
    if label == "none":
        return answer in ("none", "")
    return answer not in ("none", "", "absent") and not (strict and answer in ("unknown", "not_visible"))


def read_eyes(xml_path):
    eyes = {}
    for frame in ET.parse(xml_path).getroot().iter("frame"):
        for p in frame.iter("person"):
            left, right = p.find("leftEye"), p.find("rightEye")
            if left is not None and right is not None:
                xy = [(float(left.get(a)) + float(right.get(a))) / 2 for a in "xy"]
                eyes.setdefault(int(frame.get("number")), {})[p.get("id")] = xy
    return eyes


def nearest_eyes(eyes, pid, frame, reach=20):
    found = [(abs(n - frame), n) for n in range(frame - reach, frame + reach + 1) if pid in eyes.get(n, {})]
    return eyes[min(found)[1]][pid] if found else None


def first_crop(folder, first, last, phase, detect, eyes, pid):
    from src.person_gate import PersonGate
    gate, frame_of = PersonGate(threshold=.5, hits=2, best_crop=True), {}
    for k in np.arange(first - 15 + phase, last + 1, 7.5).astype(int):
        path = folder / f"{k:08d}.jpg"
        if not path.exists():
            continue
        dets = detect(path)
        frame_of.update({d.box: int(k) for d in dets})
        for event in gate.update(1 + k / 30, dets)[0]:
            box = event.detection.box
            xy = nearest_eyes(eyes, pid, frame_of[box])
            if xy and box[0] - 10 <= xy[0] <= box[2] + 10 and box[1] - 10 <= xy[1] <= (box[1] + box[3]) / 2:
                return event.detection
    return None


def make_crops(args):
    from src.group_replay import YoloCrops
    labels, detector, cache = load_labels(), YoloCrops(args.detector), {}
    (args.out / "crops").mkdir(parents=True, exist_ok=True)

    def detect(path):
        if path not in cache:
            cache[path] = detector(path.read_bytes())
        return cache[path]

    with (args.out / "visits.jsonl").open("w") as out:
        for r in csv.DictReader(PASSAGES.open()):
            rec, pid = r["recording"], r["subject_id"]
            folder = args.frames / rec
            if (pid, view_of(rec)) not in labels or not folder.is_dir():
                continue
            first, last = int(r["gt_first_frame"]), int(r["gt_last_frame"])
            eyes, files = read_eyes(args.groundtruth / f"{rec}.xml"), []
            cache.clear()
            for phase in PHASES:
                d = first_crop(folder, first, last, phase, detect, eyes, pid)
                name = f"{rec}_{pid}_{first}_{phase}.jpg" if d else None
                if d:
                    (args.out / "crops" / name).write_bytes(d.crop)
                files.append(name)
            out.write(json.dumps(dict(recording=rec, view=view_of(rec), person=pid, first=first, crops=files)) + "\n")


def ask(args):
    from src.short_vlm_client import make_short_client
    for name, value in dict(VLM_PROMPT="v4", VLM_FOVEA="1", VLM_THR="glasses=0.5,hat=0.5,coat=0.5,bag=0.5").items():
        os.environ.setdefault(name, value)  # v3 for run B, v5 and VLM_HEAD for a model with the head locator
    client = make_short_client(args.server)
    with (args.out / f"answers_{args.tag}.jsonl").open("w") as out:
        for visit in map(json.loads, (args.out / "visits.jsonl").open()):
            for name in filter(None, visit["crops"]):
                r = client.describe((args.out / "crops" / name).read_bytes())
                if r["error"]:
                    raise SystemExit(r["error"])
                person = json.loads(r["response"]["choices"][0]["message"]["content"])["people"][0]
                out.write(json.dumps(dict(file=name, answer=person)) + "\n")


def score_visits(visits, answers, labels):
    """Return {group: [(outfit, matrix)]}, matrix is phase x (lenient, strict) x field with NaN where not scored."""
    groups = defaultdict(list)
    for v in visits:
        label = labels[(v["person"], v["view"])]
        rows = [[[correct(f, label[f], answers[n][f], s) if n and norm(label[f]) != "unknown" else np.nan
                  for f in FIELDS] for s in (False, True)] for n in v["crops"]]
        video = v["view"] == "P1E_C1" and v["person"] in VIDEO_PEOPLE
        outfit = v["person"] + json.dumps(label, sort_keys=True)
        groups["11 minute video" if video else v["view"]].append((outfit, np.array(rows, float)))
    return groups


def summarise(rows, draws=10000, seed=0):
    m = np.array([x for _, x in rows])
    keys = [k for k, _ in rows]
    outfits, count = sorted(set(keys)), Counter(keys)
    mean = np.array([np.nanmean(m[[i for i, k in enumerate(keys) if k == o]][:, :, 0]) for o in outfits])
    weight = np.array([count[o] for o in outfits])
    pick = np.random.default_rng(seed).integers(0, len(outfits), (draws, len(outfits)))
    boot = (mean[pick] * weight[pick]).sum(1) / weight[pick].sum(1)
    pct = lambda x: round(100 * float(x), 1)
    return dict(visits=len(rows), outfits=len(outfits), overall=pct(np.nanmean(m[:, :, 0])),
                low=pct(np.percentile(boot, 2.5)), high=pct(np.percentile(boot, 97.5)),
                strict=pct(np.nanmean(m[:, :, 1])),
                **{f: pct(np.nanmean(m[:, :, 0, i])) for i, f in enumerate(FIELDS)})


def per_value(visits, answers, labels):
    """{field: {label value: [share of right answers, one per visit]}}. Unknown labels are skipped."""
    table = {f: defaultdict(list) for f in FIELDS}
    for v in visits:
        label, names = labels[(v["person"], v["view"])], [n for n in v["crops"] if n]
        for f in FIELDS:
            if names and norm(label[f]) != "unknown":
                table[f][norm(label[f])].append(np.mean([correct(f, label[f], answers[n][f]) for n in names]))
    return table


def sanity(table):
    """commonest: score of always giving the commonest label. balanced: every label value counts the same."""
    share = [max(map(len, t.values())) / sum(map(len, t.values())) for t in table.values()]
    recall = {f: {k: round(100 * float(np.mean(x))) for k, x in t.items()} for f, t in table.items()}
    even = [np.mean([np.mean(x) for x in t.values()]) for t in table.values()]
    return dict(commonest=round(100 * float(np.mean(share)), 1), balanced=round(100 * float(np.mean(even)), 1), recall=recall)


def score(args):
    visits = [json.loads(line) for line in (args.out / "visits.jsonl").open()]
    answers = {d["file"]: d["answer"] for d in map(json.loads, (args.out / f"answers_{args.tag}.jsonl").open())}
    video = [v for v in visits if v["view"] == "P1E_C1" and v["person"] in VIDEO_PEOPLE]
    for corrected in (False, True):
        labels = load_labels(corrected=corrected)
        print("two glasses labels corrected" if corrected else "team labels")
        groups = score_visits(visits, answers, labels)
        groups["all new"] = [x for g, rows in groups.items() if g != "11 minute video" for x in rows]
        groups["all"] = groups["all new"] + groups.get("11 minute video", [])
        for name, rows in groups.items():
            if rows:
                print(name, json.dumps(summarise(rows)))
        for name, some in (("all new", [v for v in visits if v not in video]), ("all", visits)):
            print(name, "check", json.dumps(sanity(per_value(some, answers, labels))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops")
    for name in ("frames", "groundtruth", "detector", "out"):
        c.add_argument(name, type=Path)
    for cmd in ("ask", "score"):
        s = sub.add_parser(cmd)
        s.add_argument("out", type=Path)
        s.add_argument("tag")
        if cmd == "ask":
            s.add_argument("--server", default="http://127.0.0.1:8080")
    args = ap.parse_args()
    dict(crops=make_crops, ask=ask, score=score)[args.cmd](args)


if __name__ == "__main__":
    main()
