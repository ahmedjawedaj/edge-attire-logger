"""Opt-in live adapter for the measured group pipeline."""
import io
import json
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from .frame_source import Frame, ReplaySource, SourceStats
from .vlm_client import MockVLM
from .record_parser import ALLOWED
from .group_replay import YoloCrops, make_client, run
from .live_cctv_preview import CameraCaptureThread, FrameHub
from .live_clothing_bridge import (ClothingEvent, append_event, assign_person_and_save_frame,
                                   format_people, now_iso, save_frame)
from .person_gate import PersonGate


class CameraFrames:
    def __init__(self, hub, capture, duration, fps):
        if duration <= 0 or fps <= 0:
            raise ValueError("duration and FPS must be positive")
        self.hub, self.capture = hub, capture
        self.duration, self.period = duration, 1/fps
        self.stats = SourceStats()

    def __iter__(self):
        start = time.monotonic()
        last, index = None, -1
        while time.monotonic()-start < self.duration:
            if self.capture.error:
                raise RuntimeError(self.capture.error)
            jpeg, i, stamp = self.hub.get_process()
            if time.monotonic() - (stamp or start) > 5:
                raise RuntimeError("camera stalled")
            if not jpeg or i == index or (last is not None and stamp-last < self.period):
                time.sleep(.005)
                continue
            index, last = i, stamp
            yield Frame(f"camera:{i}", "camera", stamp-start, stamp, now_iso(),
                        self.capture.width, self.capture.height, data=jpeg)
        if last is None:
            raise RuntimeError("camera produced no frames")


class GroupDashboard:
    def __init__(self, out, fps, model):
        self.out = Path(out)
        self.run_dir = self.out/"group_runs"/uuid.uuid4().hex
        self.stats = dict(group_mode=True, sample_fps=fps, detector_name=Path(model).name,
                          queue_len=0, dropped_jobs=0, frames_to_vlm=0, posted=0,
                          running=True, tracks=[], active_job=None, recent=[], failures=0,
                          latencies=[], lat_median=None, lat_p95=None, process_fps=None, merged=0)
        self.status = {}
        self._frame_times = deque(maxlen=20)
        self._lock = threading.RLock()  # events come from the frame loop and from the describe worker

    def flush(self):
        with self._lock:
            return self._flush()

    def _flush(self):
        tmp = self.out/".group_stats.tmp"
        tmp.write_text(json.dumps(self.stats))
        tmp.replace(self.out/"pipeline_stats.json")

    def notify(self, kind, row):
        with self._lock:
            return self._notify(kind, row)

    def _notify(self, kind, row):
        stats = self.stats
        if kind == "frame":
            stats.update(last_detector_ms=row["detector_s"]*1000,
                         last_tracker_ms=row["tracker_s"]*1000, queue_len=row["depth"])
            self._frame_times.append(time.monotonic())
            if len(self._frame_times) > 3:
                stats["process_fps"] = (len(self._frame_times)-1)/(self._frame_times[-1]-self._frame_times[0])
            return
        if kind == "end":
            stats.update(running=False, queue_len=0, tracks=[])
            self.flush()
            return
        job = row["job_id"]
        track = int(job.split("-")[-1])
        if kind == "reid":  # somebody already on the list was lost for a moment, the model is not called again
            for entry in stats["recent"]:
                if entry["id"] == track:
                    entry["seen_again"] = entry.get("seen_again", 0) + 1
            append_event(ClothingEvent(now_iso(), "track", "re-id",
                                       f'Track {track} · seen again after {row["gap_s"]:.1f}s · likeness {row["likeness"]:.2f}'
                                       ' · no new model call', people=[], person_id=f"G{self.run_dir.name[:10]}-{track}",
                                       frame_rel=None, claim_level="experimental_group"), self.out)
            self.flush()
            return
        if kind == "refined":  # a second look at someone already on the list
            if row["people"]:
                for entry in stats["recent"]:
                    if entry["id"] == track:
                        entry["people"] = row["people"]
            self.flush()
            return
        person = f"G{self.run_dir.name[:10]}-{track}"
        people, rel = [], None
        known = kind == "result" and row["status"] in ("returned", "same_visit")  # recognised: no model call, no model answer on disk
        if kind == "candidate":
            state = "queued"
        elif kind == "dispatch":
            state = "describing"
            stats["active_job"] = track
            stats["frames_to_vlm"] += 1
            stats["queue_len"] = row["depth"]
        elif kind == "drop":
            state = row["reason"]
            stats["dropped_jobs"] += 1
            stats["queue_len"] = row["depth"]
        else:
            state = "posted" if row["records"] else row["status"]
            stats["failures"] += int(not row["records"] and not known)
            stats["active_job"] = None
            stats["posted"] += row["records"]
            stats["returned"] = stats.get("returned", 0) + int(known)
            stats["last_vlm"] = dict(wall_s=row["vlm_s"], queue_s=row["queue_s"],
                                     e2e_job_s=row["first_seen_to_post_s"], posted=bool(row["records"]),
                                     track_id=track, status=state)
            if row["records"]:
                lat = stats["latencies"] = (stats["latencies"]+[round(row["first_seen_to_post_s"], 3)])[-60:]
                ranked = sorted(lat)
                stats.update(lat_median=ranked[len(ranked)//2], lat_p95=ranked[min(len(ranked)-1, int(.95*len(ranked)))])
                people = row["people"]
                crop = (self.run_dir/"frames"/f"{job}.jpg").read_bytes()
                _, rel, _ = assign_person_and_save_frame(
                    crop, people=people, detail=format_people(people).partition(": ")[2],
                    out_dir=self.out, person_id=person, update_preview=False, evidence_by_field={})
        self.status[track] = state
        previous = next((r for r in stats["recent"] if r["id"] == track), {})
        info = dict(previous, id=track, status=state)
        if kind == "result":
            info.update(stats["last_vlm"], people=people, crop=rel)
            info["status"] = state
            answer = self.run_dir/"responses"/f"{job}.json"
            response = json.loads(answer.read_text()) if not known else {}
            try:
                content = response["choices"][0]["message"]["content"]
                info["raw"] = str(content)[:2048]
            except (KeyError, IndexError, TypeError):
                info["raw"] = ""
        stats["recent"] = [info]+[r for r in stats["recent"] if r["id"] != track][:19]
        detail = f"Track {track} · {state}"
        if kind == "result":
            detail += (f' · back again, answer of {row["returned_from"]} · likeness {row["likeness"]:.2f}' if known
                       else f' · queue {row["queue_s"]:.2f}s · VLM {row["vlm_s"]:.2f}s')
            if people:
                detail += f' · first seen to post {row["first_seen_to_post_s"]:.2f}s'
                detail += " · "+format_people(people).partition(": ")[2]
        append_event(ClothingEvent(now_iso(), "description" if kind == "result" else "track",
                                   state, detail, people=people, person_id=person, frame_rel=rel,
                                   claim_level="experimental_group"), self.out)
        self.flush()

    def preview(self, jpeg, visible, merged=0):
        with self._lock:
            return self._preview(jpeg, visible, merged)

    def _preview(self, jpeg, visible, merged=0):
        from PIL import Image, ImageDraw
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        pen = ImageDraw.Draw(image)
        tracks = []
        for track, box in visible.items():
            state = self.status.get(track, "confirming")
            tracks.append(dict(id=track, bbox=box, status=state))
            color = {"posted":"#54e59e", "describing":"#7ad6ff", "queued":"#ffd866",
                     "confirming":"#e2e8f0"}.get(state, "#ff867f")
            pen.rectangle(box, outline=color, width=3)
            label = f"#{track} {state}"
            x, y = max(0, min(box[0], image.width-pen.textlength(label)-8)), max(0, box[1]-19)
            pen.rectangle((x, y, x+pen.textlength(label)+8, y+18), fill=color)
            pen.text((x+4, y+2), label, fill="#101824")
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=85)
        save_frame(buf.getvalue(), self.out, sync=False)
        self.stats["tracks"] = tracks
        self.stats["merged"] = merged
        self.flush()


def monitor(args):
    dashboard = GroupDashboard(args.out, args.max_fps, args.onnx_model)
    capture = None
    try:
        detector = YoloCrops(args.onnx_model)
        if getattr(args, "fast", False):
            # same settings as scripts/video_run.py, which the latency numbers were measured with
            from .track_merge import MergingGate
            gate = MergingGate(capacity=args.queue_bound, max_wait=min(args.max_wait, 1.5), threshold=.5, hits=3,
                               best_crop=True)
        else:
            gate = PersonGate(capacity=args.queue_bound, max_wait=args.max_wait)
        if getattr(args, "replay_manifest", None):
            source = ReplaySource(args.replay_manifest, args.replay_manifest.parent)
            dashboard.stats.update(sample_fps=source.fps, replay=True)
        else:
            hub = FrameHub()
            capture = CameraCaptureThread(hub, device=args.device, target_fps=args.preview_fps)
            source = CameraFrames(hub, capture, args.duration, args.max_fps)
            capture.start()
        if getattr(args, "fast", False):
            from .fast_describe import make_fast_client
            client = make_fast_client(getattr(args, "attrs", None))
            dashboard.stats["fast"] = True
        elif getattr(args, "mock", False):
            client = MockVLM(answer=json.dumps({"people": [{k:"unknown" for k in ALLOWED}]}))
            dashboard.stats["mock"] = True
        else:
            client = make_client(args.vlm_url, args.vlm_max_tokens, args.vlm_timeout)
        run(source, detector, gate, client, dashboard.run_dir,
            dict(detector=str(args.onnx_model), vlm=args.vlm_url or "mock"), dashboard)
        return 0
    except Exception as exc:
        dashboard.stats["error"] = str(exc)
        raise
    finally:
        if capture and capture.ident is not None:
            capture.stop()
            capture.join(timeout=2)
        dashboard.stats.update(running=False, tracks=[])
        dashboard.flush()
