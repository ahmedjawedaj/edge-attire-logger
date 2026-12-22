"""Child-process control and untrusted-artifact reading, shared by the characterization wrappers.

Both BASE-04 (`characterize_resolution.py`) and BASE-05 (`characterize_pipeline.py`) start one `run.py`
child at a time and then read whatever that child saved. Two things must be right in both, so they live
here instead of being written twice:

* **Stopping exactly our own child, and everything it started.** The child is started in its own
  session, so a fault, a timeout or Ctrl-C in the parent can stop that child *and its descendants*
  through its process group, with a bounded SIGINT -> terminate -> kill escalation. Each wait is
  satisfied only when the direct child has been reaped **and** the owned group holds no more
  processes: a grandchild that ignores SIGINT and SIGTERM must not be abandoned just because the
  direct child exited first. SIGINT comes first because `run.py` handles KeyboardInterrupt by closing
  its manifest with a termination reason, which keeps the evidence usable. Only the group we created
  is ever signalled (`owned_group` refuses anything else), a process that is merely waiting to be
  reaped is not mistaken for a survivor, and whatever is still alive at the end is reported rather
  than dropped. Nothing here signals by name or pattern: no `pkill`, no "python" sweep, no touching of
  another developer's run.
* **Reading evidence we do not control.** A child can die half-way through writing a file, a build can
  omit fields and a JSONL line can be truncated. The loaders here return `(value, problem)` instead of
  raising, enforce the shape the caller expects (object, list of objects) and reject non-finite numbers,
  so a wrapper reports `null` plus a reason rather than crashing or printing a NaN as a measurement.

Standard library only; it runs on a fresh Pi.
"""
import hashlib
import json
import math
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path

# A child that ignores SIGINT gets terminate(), then kill(); each wait is bounded so the parent can
# always finish its report. The SIGINT grace is deliberately generous: a measured Pi B0 run that was
# deliberately stopped mid-request needed about 32 s to finish (scheduler drain ~7 s, then runtime
# stop, model hashing and manifest finalization ~16 s, ~32.4 s end to end). Anything near that would
# hard-kill a healthy cleanup and leave the child's manifest unfinalized, so the window is minutes,
# not seconds. Tests override it to keep themselves fast.
GRACE_S = 120.0
KILL_WAIT_S = 30.0
REAP_WAIT_S = 10.0
# A descendant that outlives a child which already exited on its own is a stray, not a cleanup in
# progress: there is nothing left to finalize, so it gets a short bounded chance to go quietly.
LEAK_GRACE_S = 10.0
LEAK_KILL_WAIT_S = 5.0
# A process that has exited but not yet been reaped still answers a signal probe. Treat the group as
# occupied only if it is still occupied after this long, so a zombie about to be reaped by init is
# not reported as a surviving process.
SETTLE_S = 0.5
POLL_S = 0.05

# Safer defaults for long BASE-04/05/06 characterization parents (B0 config stays at 85 C / 60 s).
# Soft temperature-limit-now bit from `vcgencmd get_throttled` (Pi firmware).
SOFT_TEMP_LIMIT_NOW = 0x20000
CHAR_THERMAL_DEFAULTS = {
    "thermal_c": 80.0,
    "thermal_hold_s": 15.0,
    "start_max_c": 75.0,
    "abort_on_throttle": True,
    "poll_s": 2.0,
}


# ---- Pi board thermal guard (parent-side; works even when child has no telemetry) --------------

def read_board_thermals():
    """(temp_c, throttled_hex, problem). Uses vcgencmd; problem set when unavailable (e.g. laptop)."""
    try:
        temp_out = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True, check=True,
                                  timeout=5).stdout.strip()
        thr_out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, check=True,
                                 timeout=5).stdout.strip()
        temp_c = float(temp_out.split("=")[1].rstrip("'C"))
        throttled_hex = thr_out.split("=")[1].strip()
        return temp_c, throttled_hex, None
    except FileNotFoundError:
        return None, None, "vcgencmd not found (not a Pi, or firmware tools missing)"
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError) as exc:
        return None, None, f"could not read board thermals ({type(exc).__name__}: {exc})"


def preflight_board_cool_enough(start_max_c=None, log=print):
    """Refuse to start a characterization run if the SoC is already hot. Returns a status dict."""
    import os

    # P2: host/Mac CI can skip Pi sensor access. Production Pi must leave this unset.
    if os.environ.get("EDGELOG_SKIP_PI_THERMAL", "").strip() in {"1", "true", "yes"}:
        return {
            "ok": False,
            "skipped": True,
            "reason": "EDGELOG_SKIP_PI_THERMAL set (host skip; unset on Pi for --run)",
            "temp_c": None,
            "throttled_hex": None,
        }
    limit = CHAR_THERMAL_DEFAULTS["start_max_c"] if start_max_c is None else float(start_max_c)
    temp_c, throttled_hex, problem = read_board_thermals()
    if problem:
        # Host/plan-only machines have no vcgencmd; characterization --run on a Pi must see it.
        return {"ok": False, "reason": problem, "temp_c": None, "throttled_hex": None}
    try:
        thr = int(str(throttled_hex), 16)
    except (TypeError, ValueError):
        thr = 0
    if thr & 0x1:
        return {"ok": False, "reason": f"under-voltage now (throttled={throttled_hex})",
                "temp_c": temp_c, "throttled_hex": throttled_hex}
    if temp_c >= limit:
        return {"ok": False,
                "reason": f"board already {temp_c:.1f} C (>= start limit {limit:g} C); cool down first",
                "temp_c": temp_c, "throttled_hex": throttled_hex}
    log(f"thermal preflight ok: {temp_c:.1f} C, throttled={throttled_hex}, start_max={limit:g} C")
    return {"ok": True, "reason": None, "temp_c": temp_c, "throttled_hex": throttled_hex}


def board_thermal_fault(temp_c, throttled_hex, hot_since, now, thermal_c, thermal_hold_s,
                        abort_on_throttle=True):
    """Return (fault_dict_or_None, updated_hot_since). Pure logic for tests."""
    try:
        thr = int(str(throttled_hex), 16)
    except (TypeError, ValueError):
        thr = 0
    if thr & 0x1:
        return ({"reason": "power_fault",
                 "detail": f"under-voltage bit set (throttled={throttled_hex})",
                 "temp_c": temp_c, "throttled_hex": throttled_hex}, None)
    if abort_on_throttle and (thr & SOFT_TEMP_LIMIT_NOW):
        return ({"reason": "thermal_throttle",
                 "detail": f"soft temperature limit active now (throttled={throttled_hex})",
                 "temp_c": temp_c, "throttled_hex": throttled_hex}, None)
    if temp_c is not None and temp_c >= thermal_c:
        hot_since = now if hot_since is None else hot_since
        if now - hot_since >= thermal_hold_s:
            return ({"reason": "thermal_fault",
                     "detail": f">= {thermal_c:g} C for {now - hot_since:.0f} s (board {temp_c:.1f} C)",
                     "temp_c": temp_c, "throttled_hex": throttled_hex}, hot_since)
        return None, hot_since
    return None, None


# ---- reading artifacts we do not control -------------------------------------------------------

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    """(object, problem): never raises for a missing, unreadable or malformed child artifact."""
    path = Path(path)
    try:
        return json.loads(path.read_text()), None
    except OSError as exc:
        return None, f"{path.name} cannot be read ({type(exc).__name__}: {exc})"
    except ValueError as exc:
        return None, f"{path.name} is not valid JSON ({exc})"


def read_json_object(path):
    """(dict, problem): like read_json, but a non-object file is a problem, not a surprise later."""
    value, problem = read_json(path)
    if problem:
        return {}, problem
    if not isinstance(value, dict):
        return {}, f"{Path(path).name} is not a JSON object (got {type(value).__name__})"
    return value, None


def read_jsonl_objects(path, max_problems=10):
    """(list of dicts, problems): skip and report malformed or non-object lines instead of raising."""
    path = Path(path)
    if not path.exists():
        return [], [f"{path.name} does not exist"]
    try:
        text = path.read_text()
    except OSError as exc:
        return [], [f"{path.name} cannot be read ({type(exc).__name__}: {exc})"]
    rows, problems = [], []

    def note(msg):
        if len(problems) < max_problems:
            problems.append(msg)
        elif len(problems) == max_problems:
            problems.append("... more line problems not shown")

    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except ValueError as exc:
            note(f"{path.name} line {number} is not valid JSON ({exc}); the line was skipped")
            continue
        if not isinstance(value, dict):
            note(f"{path.name} line {number} is a {type(value).__name__}, not an object; it was skipped")
            continue
        rows.append(value)
    return rows, problems


def finite(value):
    """value as a float when it is a real finite number (booleans excluded), else None.

    A NaN or infinity in a child artifact is a broken measurement, not a measurement.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return None if math.isnan(number) or math.isinf(number) else number


def dict_rows(value):
    """The dict entries of something that should be a list of objects; anything else is dropped."""
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


# ---- identifying the child's own run folder ----------------------------------------------------

def inventory(results_dir):
    """Names of the run folders that exist right now (so a new one can be identified afterwards)."""
    results_dir = Path(results_dir)
    return {p.name for p in results_dir.iterdir() if p.is_dir()} if results_dir.exists() else set()


def discover_child(results_dir, before, marker):
    """(run_dir, problem): the run folder this step created, identified by its own recorded note.

    A new folder counts only when its run_manifest.json carries this step's unique marker, so a stale
    folder, a leftover from an earlier step, or a parallel run by someone else can never be adopted.
    """
    new = sorted(inventory(results_dir) - set(before))
    matched = []
    for name in new:
        manifest, _ = read_json_object(Path(results_dir) / name / "run_manifest.json")
        if marker in str(manifest.get("note") or ""):
            matched.append(name)
    if len(matched) == 1:
        return Path(results_dir) / matched[0], None
    if not new:
        return None, ("the child run created no results folder (it exited before starting); "
                      "see its log for the output")
    if not matched:
        return None, (f"none of the new results folders {new} carries this run's note marker "
                      f"{marker!r}; refusing to adopt a run that may not be ours")
    return None, f"{len(matched)} results folders carry the marker {marker!r}: {matched}"


# ---- starting and stopping exactly our own child -----------------------------------------------

def _exited(proc, timeout_s):
    """True when the child exited within the bound; a Ctrl-C here belongs to the caller."""
    try:
        proc.wait(timeout=timeout_s)
        return True
    except subprocess.TimeoutExpired:
        return False


def _exited_during_stop(proc, timeout_s):
    """_exited while stopping: a second Ctrl-C only speeds the escalation up, it never aborts it."""
    try:
        return _exited(proc, timeout_s)
    except KeyboardInterrupt:
        return False


def _nap(seconds):
    """Sleep while stopping; a Ctrl-C here only shortens the wait, it never aborts the escalation."""
    try:
        time.sleep(seconds)
    except KeyboardInterrupt:
        pass


def owned_group(proc):
    """The process group this parent created for `proc`, or None when there is no group of our own.

    Only a group whose id is the child's own pid is ours: `start_new_session=True` makes the child the
    leader of a brand-new session and group, so every descendant it spawns lands in that group and
    nothing else does. Any other group id would mean signalling processes we did not start, so we
    refuse it and fall back to signalling the direct child alone. Read this while the child is still
    alive: once it is reaped its pid is gone (and could in principle be reused), so the caller keeps
    the value it read at start-up rather than looking it up again later.
    """
    if proc is None or not hasattr(os, "getpgid") or not hasattr(os, "killpg"):
        return None
    try:
        pgid = os.getpgid(proc.pid)
        if pgid != proc.pid or pgid == os.getpgid(0):
            return None
    except (ProcessLookupError, PermissionError, OSError):
        return None
    return pgid


def group_members_remain(pgid):
    """(remains, note): does our owned process group still hold a process we could signal?

    `killpg(pgid, 0)` only performs the existence and permission check, so the group is never
    disturbed by asking. A process that has exited but not yet been reaped still answers, which is
    why callers go through the settle window below instead of trusting a single probe.
    """
    if pgid is None:
        return False, None
    try:
        os.killpg(pgid, 0)
        return True, None
    except ProcessLookupError:
        return False, None
    except PermissionError:
        # The id now belongs to a group that is not ours (a recycled pid): stop touching it.
        return False, (f"process group {pgid} is no longer ours (permission denied); "
                       f"it was not signalled again")
    except OSError as exc:
        return False, f"could not probe process group {pgid} ({type(exc).__name__}: {exc})"


def _group_settled_gone(pgid, settle_s=SETTLE_S):
    """(gone, note): the group counts as occupied only if it is still occupied after a short settle.

    A descendant whose parent has just died is a zombie for a moment until init reaps it; without this
    window that transient would be reported as a surviving process.
    """
    deadline = time.monotonic() + max(0.0, settle_s)
    while True:
        remains, note = group_members_remain(pgid)
        if not remains:
            return True, note
        if time.monotonic() >= deadline:
            return False, note
        _nap(POLL_S)


def _group_gone_within(pgid, timeout_s):
    """(gone, note): wait up to timeout_s for the owned group to empty, zombie-settled at the end."""
    if pgid is None:
        return True, None
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        remains, note = group_members_remain(pgid)
        if not remains:
            return True, note
        if time.monotonic() >= deadline:
            return _group_settled_gone(pgid)
        _nap(POLL_S)


# How each escalation step is delivered when there is no owned group to signal (Windows, or a child
# that was not started in its own session).
_DIRECT_ACTIONS = {
    "SIGINT": lambda proc: proc.send_signal(getattr(signal, "SIGINT", signal.SIGTERM)),
    "terminate": lambda proc: proc.terminate(),
    "kill": lambda proc: proc.kill(),
}


def _send(proc, group, step, escalation):
    """Deliver one escalation step to the whole owned group, or to the direct child when we have none."""
    try:
        if group is not None:
            os.killpg(group, {"SIGINT": signal.SIGINT, "terminate": signal.SIGTERM,
                              "kill": getattr(signal, "SIGKILL", signal.SIGTERM)}[step])
            escalation.append(f"{step} to the child's own process group {group}")
        elif proc is not None and proc.poll() is None:
            _DIRECT_ACTIONS[step](proc)
            escalation.append(f"{step} to the child process {proc.pid}")
    except (ProcessLookupError, PermissionError, OSError) as exc:
        escalation.append(f"{step} could not be delivered ({type(exc).__name__}: {exc})")


def _stopped_within(proc, group, wait_s):
    """(stopped, note): the direct child reaped *and* the owned group empty, within the bound.

    Both halves matter: the direct child exiting first is exactly how a signal-ignoring grandchild
    used to be left behind.
    """
    deadline = time.monotonic() + max(0.0, wait_s)
    if proc is not None and proc.poll() is None:
        _exited_during_stop(proc, max(0.0, deadline - time.monotonic()))
        if proc.poll() is None:
            return False, None
    return _group_gone_within(group, max(0.0, deadline - time.monotonic()))


def survivors(proc, group):
    """(direct child still running, descendants still in the owned group, note), after the settle."""
    direct = proc is not None and proc.poll() is None
    if group is None:
        return direct, False, None
    gone, note = _group_settled_gone(group)
    return direct, not gone, note


def _what_remains(proc, group):
    """Plain description of whatever is still alive, for the escalation log."""
    parts = []
    if proc is not None and proc.poll() is None:
        parts.append(f"the child process {proc.pid} is still running")
    if group is not None and group_members_remain(group)[0]:
        parts.append(f"process group {group} still holds at least one member")
    return " and ".join(parts) or "a process in the child's group is still running"


def stop_child(proc, grace_s=GRACE_S, kill_wait_s=KILL_WAIT_S, group=None):
    """Stop the child we started *and every descendant in its own process group*.

    SIGINT, then terminate, then kill, each with a bounded wait. A wait ends only when the direct
    child has been reaped **and** its owned process group holds no more processes, so a grandchild
    that ignores SIGINT and SIGTERM is escalated to SIGKILL instead of being abandoned the moment the
    direct child exits. Nothing outside the group we created is ever signalled (see `owned_group`),
    a zombie about to be reaped is not mistaken for a survivor (see `_group_settled_gone`), and
    anything still alive after the whole escalation is reported rather than quietly dropped.

    `group` is the pgid read at start-up; pass it when the direct child may already be reaped.
    Returns the escalation steps actually taken, for the run report.
    """
    if group is None:
        group = owned_group(proc)
    escalation = []
    # While the direct child is alive there is nothing to decide: signal first, ask questions later.
    # The settle window only matters when the child is already gone and the group might be empty.
    if proc is None or proc.poll() is not None:
        gone, note = _group_settled_gone(group)
        if note:
            escalation.append(note)
        if gone:
            escalation.append("child had already exited")
            return escalation
    for step, wait_s in (("SIGINT", grace_s), ("terminate", kill_wait_s), ("kill", REAP_WAIT_S)):
        _send(proc, group, step, escalation)
        stopped, note = _stopped_within(proc, group, wait_s)
        if note:
            escalation.append(note)
        if stopped:
            return escalation
        escalation.append(f"{wait_s:g} s after {step}, {_what_remains(proc, group)}; escalating")
    direct, members, note = survivors(proc, group)
    if note:
        escalation.append(note)
    if direct or members:
        escalation.append(
            f"after SIGINT, terminate and kill, {_what_remains(proc, group)}"
            + ("; a descendant is ignoring every signal we may send" if members and not direct else "")
            + ". It is reported here, not hidden")
    return escalation


def run_child(command, log_path, timeout_s=None, cwd=None, env=None, progress_s=60.0, log=print,
              header=(), grace_s=GRACE_S, kill_wait_s=KILL_WAIT_S, leak_grace_s=LEAK_GRACE_S,
              leak_kill_wait_s=LEAK_KILL_WAIT_S, thermal_guard=None):
    """Run one child to completion with its own session, a bound and a usable terminal status.

    Returns {"returncode", "status", "detail", "escalation", "child_still_running",
    "descendants_still_running", "process_group", "wall_s"} where status is "completed" (the child
    exited on its own, whatever its code), "timeout" (the bound was reached and the child was stopped),
    "thermal_stop" (parent board guard fired), or "interrupted" (Ctrl-C in the parent).

    `thermal_guard` is an optional dict with thermal_c / thermal_hold_s / abort_on_throttle / poll_s.
    When set, the parent polls `vcgencmd` and stops the whole child process group before sustained
    overheating. This does not change frozen B0 config defaults; it is an outer safety net for
    BASE-04/05/06 characterization. A Pi that cannot read vcgencmd logs once and continues (host).

    Even a child that exits on its own can leave a descendant behind in the session we created, so
    that case is checked too and the strays are stopped on a short bound instead of being leaked
    silently. The caller always gets control back with the child reaped, so it can write its report.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    status, detail, escalation = "completed", None, []
    guard = None if thermal_guard is None else {**CHAR_THERMAL_DEFAULTS, **thermal_guard}
    hot_since = None
    next_thermal_poll = 0.0
    thermal_unavailable_logged = False
    with open(log_path, "w", encoding="utf-8") as child_log:
        child_log.write(shlex.join([str(part) for part in command]) + "\n")
        for line in header:
            child_log.write(f"{line}\n")
        if guard:
            child_log.write(
                f"parent thermal guard: stop at >={guard['thermal_c']:g} C for "
                f"{guard['thermal_hold_s']:g} s"
                + ("; also abort if soft-temp throttle bit is set now"
                   if guard.get("abort_on_throttle") else "")
                + "\n")
        child_log.write("\n")
        child_log.flush()
        proc = subprocess.Popen([str(part) for part in command],
                                cwd=None if cwd is None else str(cwd), env=env,
                                stdout=child_log, stderr=subprocess.STDOUT,
                                start_new_session=hasattr(os, "setsid"))
        # Read while the child is alive: after it is reaped its pid, and with it the group id, is gone.
        group = owned_group(proc)
        started = time.monotonic()
        next_progress = started + progress_s
        try:
            while True:
                wait_s = min(progress_s, 5.0)
                if guard:
                    wait_s = min(wait_s, float(guard.get("poll_s") or CHAR_THERMAL_DEFAULTS["poll_s"]))
                if _exited(proc, wait_s):
                    break
                now = time.monotonic()
                if timeout_s is not None and now - started >= timeout_s:
                    status = "timeout"
                    detail = (f"the child exceeded the {timeout_s:g} s bound and was stopped; "
                              f"its partial evidence is kept")
                    log(f"TIMEOUT: {detail}")
                    escalation = stop_child(proc, grace_s, kill_wait_s, group=group)
                    break
                if guard and now >= next_thermal_poll:
                    next_thermal_poll = now + float(guard.get("poll_s") or CHAR_THERMAL_DEFAULTS["poll_s"])
                    temp_c, throttled_hex, problem = read_board_thermals()
                    if problem:
                        if not thermal_unavailable_logged:
                            log(f"thermal guard: {problem} (continuing without board abort)")
                            thermal_unavailable_logged = True
                    else:
                        fault, hot_since = board_thermal_fault(
                            temp_c, throttled_hex, hot_since, now,
                            float(guard["thermal_c"]), float(guard["thermal_hold_s"]),
                            abort_on_throttle=bool(guard.get("abort_on_throttle", True)))
                        if fault:
                            status = "thermal_stop"
                            detail = (f"parent thermal guard stopped the child: {fault['reason']} "
                                      f"({fault['detail']}); partial evidence is kept")
                            log(f"THERMAL STOP: {detail}")
                            escalation = stop_child(proc, grace_s, kill_wait_s, group=group)
                            escalation.append(f"thermal_guard:{fault['reason']}:{fault['detail']}")
                            break
                if now >= next_progress:
                    next_progress = now + progress_s
                    bound = "no bound" if timeout_s is None else f"bound {timeout_s:g}s"
                    log(f"  child running {now - started:.0f}s ({bound})")
        except KeyboardInterrupt:
            status = "interrupted"
            detail = ("interrupted by the user; SIGINT was forwarded to the child so it could close "
                      "its own manifest")
            log(f"INTERRUPTED: {detail}")
            escalation = stop_child(proc, grace_s, kill_wait_s, group=group)
    direct, members, note = survivors(proc, group)
    if note:
        escalation.append(note)
    if members and not direct:
        # The child finished (or was stopped) but something it started is still in our session.
        leak = ("the child is gone but its own process group still has members; stopping the strays "
                f"on a short bound ({leak_grace_s:g} s, then {leak_kill_wait_s:g} s)")
        log(f"STRAY DESCENDANT: {leak}")
        escalation.append(leak)
        escalation += stop_child(proc, leak_grace_s, leak_kill_wait_s, group=group)
        direct, members, _ = survivors(proc, group)
    if direct or members:
        left = []
        if direct:
            left.append("the child process")
        if members:
            left.append(f"a descendant in process group {group}")
        detail = (f"{detail or 'the child was stopped'}; WARNING: {' and '.join(left)} "
                  f"{'are' if len(left) > 1 else 'is'} still running")
    return {"returncode": proc.returncode, "status": status, "detail": detail,
            "escalation": escalation, "child_still_running": direct,
            "descendants_still_running": members, "process_group": group,
            "wall_s": round(time.monotonic() - started, 1)}
