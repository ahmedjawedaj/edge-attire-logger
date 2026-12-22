# Live person gate v1 — anti-repeat + size (2026-11-24)

**Claim level:** live-demo diagnostic. Tip stays `B0_teacher`. Not a measured ledger keep vs B0.

## Problems addressed

| Problem | v1 control |
|---------|------------|
| Same person described again and again | Burst → **one** VLM → WAIT_CLEAR (static streak) → **revisit cooldown 60 s** → same clothing → **suppressed** (no new card) |
| Tiny / edge / half-visible person | **Presence gate**: min height 22% of frame, min area 4%; edge-only partial rejected; optional OpenCV HOG; **padded crop** to VLM |

## Flow

```
camera → motion gate → quality → presence (blob / HOG)
 → burst best frames → (optional crop) → VLM once
 → post | suppress(same clothes) | empty
 → wait clear + revisit cooldown
```

## CLI (live monitor)

```bash
PYTHONPATH=src python3 scripts/live_clothing_monitor.py --camera ... \
 --revisit-cooldown 60 \
 --min-person-height 0.22 \
 --min-person-area 0.04 \
 --clear-streak 8 \
 --presence-crop
```

## Still missing (planned + )

- Real ONNX person detector + tracker IDs on Pi
- True “best frame while track alive” (largest box over time)
- Multi-person slots (today first person only)
- Measured keep/discard vs B0 on frozen streams

## Code

| Piece | Path |
|-------|------|
| Presence / crop | `src/gate/presence.py` |
| Visit-once guard | `src/live_visit_guard.py` |
| Session | `src/live_capture_session.py` |
| Monitor wiring | `scripts/live_clothing_monitor.py` |
| Tests | `tests/test_gate_presence.py`, `tests/test_live_visit_guard.py` |
