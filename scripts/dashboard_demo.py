"""Feed the group dashboard from a video file, so it can be seen and screenshotted without a camera.

  python -m scripts.dashboard_demo clip.mp4 detector.onnx /tmp/live --attrs models/attrs2
  python -m dashboard.app --live-dir /tmp/live --port 8090        # in another shell, open http://127.0.0.1:8090
"""
import argparse
from pathlib import Path

from src.fast_describe import make_fast_client
from src.group_live import GroupDashboard
from src.group_replay import YoloCrops, run
from src.person_gate import PersonGate
from src.track_merge import MergingGate
from src.video_source import VideoSource

ap = argparse.ArgumentParser()
ap.add_argument("video", type=Path)
ap.add_argument("detector")
ap.add_argument("live_dir", type=Path)
ap.add_argument("--attrs")
ap.add_argument("--fps", type=float, default=5.0)
ap.add_argument("--speed", type=float, default=1.0)
ap.add_argument("--max-seconds", type=float)
ap.add_argument("--max-width", type=int, default=960)
ap.add_argument("--no-merge", action="store_true")
args = ap.parse_args()
args.live_dir.mkdir(parents=True, exist_ok=True)
board = GroupDashboard(args.live_dir, args.fps, args.detector)
board.stats.update(fast=True, replay=True)
Gate = PersonGate if args.no_merge else MergingGate
run(VideoSource(args.video, args.fps, speed=args.speed, max_seconds=args.max_seconds, max_width=args.max_width),
    YoloCrops(args.detector), Gate(capacity=8, max_wait=1.5, threshold=.5, hits=3, best_crop=True),
    make_fast_client(args.attrs), board.run_dir, dict(detector=args.detector, vlm="fast"), board)
