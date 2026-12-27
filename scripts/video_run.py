"""Run the group pipeline on a video file and summarise people logged and latency.

  python -m scripts.video_run clip.mp4 detector.onnx out/run --fast --fps 4
  python -m scripts.video_run clip.mp4 detector.onnx out/run --server http://127.0.0.1:8080 --model-id x
  python -m scripts.video_run camera:0 detector.onnx out/live --short --serial --consent-confirmed   (USB camera, Ctrl+C ends it)
"""
import argparse
import json
import statistics
from pathlib import Path

from src.check_gate import CheckGate
from src.fast_describe import make_fast_client
from src.short_vlm_client import make_short_client
from src.group_live import GroupDashboard
from src.group_replay import YoloCrops, make_client, run
from src.looks_gate import LooksGate, OsnetLooks
from src.motion_first import MotionFirst
from src.person_gate import PersonGate
from src.returning import Returning
from src.track_merge import MergingGate
from src.video_source import LiveCamera, VideoSource


def summarise(out):
    events = [json.loads(l) for l in (Path(out) / "events.jsonl").read_text().splitlines()]
    frames = [e for e in events if e["kind"] == "frame"]
    results = [e for e in events if e["kind"] == "result"]
    cands = [e for e in events if e["kind"] == "candidate"]
    drops = [e for e in events if e["kind"] == "drop"]
    lat = [r["first_seen_to_post_s"] for r in results if r.get("first_seen_to_post_s") is not None]
    people = [p for r in results for p in r["people"]]
    refined = [e["first_seen_to_refined_s"] for e in events if e["kind"] == "refined" and e["people"]]
    pq = lambda v, q: round(sorted(v)[min(len(v) - 1, int(q * len(v)))], 2) if v else None
    return dict(frames=len(frames), detector_ms_median=round(1000 * statistics.median([f["detector_s"] for f in frames]), 1) if frames else None,
                max_people_in_frame=max((f["detections"] for f in frames), default=0), candidates=len(cands),
                logged=len(lat), dropped=len(drops), latency_s_median=pq(lat, .5), latency_s_p95=pq(lat, .95),
                latency_s_max=round(max(lat), 2) if lat else None,
                joined=sum(e["kind"] == "reid" for e in events),
                returned=sum(e.get("status") == "returned" for e in results), same_visit=sum(e.get("status") == "same_visit" for e in results),
                refined=len(refined), refined_s_median=pq(refined, .5), refined_s_p95=pq(refined, .95),
                colours=[(p["upper_colour"], p["lower_colour"]) for p in people])


class Console:
    """Prints one line for each answer while a camera runs."""

    def notify(self, kind, fields):
        if kind in ("result", "refined"):
            for p in fields.get("people") or []:
                print(kind, fields.get("job_id"), ", ".join(f"{k}: {v}" for k, v in p.items()),
                      f"(less sure, cut off: {', '.join(fields['cut_off'])})" if fields.get("cut_off") else "", flush=True)

    def preview(self, *_):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="a video file, or camera:0 for the first USB camera (camera:/dev/video2 for a path)")
    ap.add_argument("--consent-confirmed", action="store_true", help="needed for a camera: everybody in view has agreed")
    ap.add_argument("detector")
    ap.add_argument("out", type=Path)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--attrs")
    ap.add_argument("--short", action="store_true", help="fine-tuned short-answer VLM (llama-server)")
    ap.add_argument("--serial", action="store_true", help="pause detection while a describe job runs (shared cores)")
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--model-id", default="fast-colour")
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--max-width", type=int)
    ap.add_argument("--max-wait", type=float, default=8.0)
    ap.add_argument("--threshold", type=float, default=.5)
    ap.add_argument("--hits", type=int, default=2)
    ap.add_argument("--merge", action="store_true", help="merge re-found tracks into one id")
    ap.add_argument("--merge-sim", type=float, default=0.80)
    ap.add_argument("--looks", help="OSNet x0.25 ONNX file: keep people in a group apart by their looks, replaces --merge")
    ap.add_argument("--dashboard", type=Path, help="folder that dashboard/app.py --live-dir shows, the run files go there too")
    ap.add_argument("--motion", action="store_true", help="run the person detector only when something moved or somebody is in view")
    ap.add_argument("--reid", help="OSNet x0.25 ONNX file: people who come back get their old answer, without a model call")
    ap.add_argument("--reid-same", type=float, default=.80, help="with --reid: how alike two pictures of one person must be")
    ap.add_argument("--check-server", help="with --short: a second model server that checks every answer when nobody is in view")
    ap.add_argument("--check-size", default="96x192", help="picture size of the check model")
    ap.add_argument("--check-two", action="store_true", help="with --check-server and --second-look: the check model sees both pictures of a person")
    ap.add_argument("--check-gate", help="with --check-server: file from training/fit_check_gate.py, check only the answers that are worth it")
    ap.add_argument("--second-look", type=float, default=0., help="with --serial --short: look at each person again after this many seconds, 0 is off")
    ap.add_argument("--max-looks", type=int, default=2, help="with --second-look: pictures of one person the model may see in all")
    ap.add_argument("--mean-colours", action="store_true", help="with --second-look: average the colours of all looks too, not only the first one")
    ap.add_argument("--crowd", type=int, default=0, help="with --serial: keep detecting while the model runs from this many people in view, 0 is off")
    ap.add_argument("--group", action="store_true", help="with --serial --looks: from two people in view keep looking while the model runs "
                    "and drop nobody. More people get a record, in a crowd it comes later")
    ap.add_argument("--edge-wait", type=float, default=0., help="with --looks: wait up to this many seconds for a picture that does not cut the person "
                    "off at the left, right or top edge, and mark the record if there is none. 0 is off, 2 is a good start for a close camera")
    ap.add_argument("--camera-size", default="800x600", help="picture size asked from the camera. 1280x720 shows more to the sides on a wide camera")
    ap.add_argument("--camera-rotate", type=int, default=0, choices=[0, 90, 180, 270], help="turn the camera picture clockwise by this many "
                    "degrees. A camera mounted on its side gets a standing person into the picture from a shorter distance")
    ap.add_argument("--max-blind", type=float, default=3.0, help="with --serial: keep a visible person's track through a pause this long")
    args = ap.parse_args()
    camera = args.video.startswith("camera:")
    if camera and not args.consent_confirmed:
        ap.error("a camera needs --consent-confirmed, because pictures of people are saved in the output folder")
    try:
        size = tuple(int(v) for v in args.camera_size.split("x"))
        assert len(size) == 2 and min(size) > 0
    except (ValueError, AssertionError):
        ap.error("--camera-size must look like 1280x720")
    if args.edge_wait and not args.looks:
        ap.error("--edge-wait needs --looks")
    if args.group and not (args.serial and args.looks):
        ap.error("--group needs --serial and --looks")
    if args.group:
        args.crowd, args.max_wait = 2, 120.
    client = make_fast_client(args.attrs) if args.fast else (make_short_client(args.server) if args.short else make_client(args.server))
    check = make_short_client(args.check_server, args.check_size) if args.check_server else None
    if args.mean_colours:
        for c in filter(None, (client, check)):
            c.mean_colours = True
    gate = dict(capacity=64 if args.group else 8, max_wait=args.max_wait, threshold=args.threshold, hits=args.hits, best_crop=True,
                max_blind=args.max_blind if args.serial else 0.)
    if args.looks:
        gate = LooksGate(OsnetLooks(args.looks), group=2 if args.group else 0, edge_wait=args.edge_wait, **gate)
    else:
        gate = MergingGate(min_similarity=args.merge_sim, **gate) if args.merge else PersonGate(**gate)
    source = (LiveCamera(args.video.split(":", 1)[1], args.fps, args.max_seconds, args.max_width, size=size, rotate=args.camera_rotate) if camera
              else VideoSource(args.video, args.fps, max_seconds=args.max_seconds, max_width=args.max_width))
    detector, board = YoloCrops(args.detector), None
    if args.motion:
        detector = MotionFirst(detector, lambda: bool(gate._tracks), args.fps)
    if args.dashboard:
        args.dashboard.mkdir(parents=True, exist_ok=True)
        board = GroupDashboard(args.dashboard, args.fps, args.detector)
        args.out = board.run_dir
    try:
        run(source, detector, gate, client, args.out, dict(detector=args.detector, vlm=args.model_id),
            dashboard=board or (Console() if camera else None), serial=args.serial, second_look=args.second_look, max_looks=args.max_looks, crowd=args.crowd,
            returning=Returning(OsnetLooks(args.reid), args.reid_same) if args.reid else None,
            check=check, check_two=args.check_two,
            check_gate=CheckGate.load(args.check_gate) if args.check_gate else None)
    except KeyboardInterrupt:
        if not camera:
            raise
    print(json.dumps(dict(summarise(args.out), detector_skipped=getattr(detector, "skipped", 0))))
