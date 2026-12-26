"""Write jobs and posted records to disk (raw JSONL; post time = completed, synced write).

jobs.jsonl     one line per description job (timestamps, stage costs, parse status, error)
records.jsonl  one line per returned person, every duplicate kept; only from parseable output
requests/ + responses/  the exact request (image elided) and the raw server response per job
frames/        the exact bytes a camera job sent to the model (local only, never in Git)

Ownership: exactly one writer (the scheduler's worker) calls `save_exchange`, `save_input_frame` and
`post`; the owner of the run calls `seal()`/`close()`, possibly from another thread. Every write of
required evidence goes through `_save`/`_append`, so a failure always raises `EvidenceWriteError` naming
the stage, job, path and original error (FIX-01): the scheduler classifies persistence failures by type,
never by matching error text.

Stage-by-stage sealing (FIX-02). One call can write several files or lines - `save_exchange` writes a
request *and* a response, `post` a records line *and* a job line - so authorisation is per stage, not per
call: `_authorise_stage` is checked immediately before each individual file or append. `seal()` refuses
every stage that has not begun, at once and from any thread, so a call that is held inside its first
stage cannot start a second one afterwards. `close()` seals and closes the files, never blocking and never
closing a file underneath its own writer: a stage already running keeps its files open and closes them
when it returns. A refused stage raises `SinkSealed` and has written nothing. What cannot be revoked is the
one I/O operation already handed to the operating system: it finishes, so the scheduler must count and
report nothing from the call it belonged to.
"""
import json
import os
import threading
import time
from pathlib import Path

#: Stages of required run evidence, in the order one job writes them.
EVIDENCE_STAGES = ("input_frame", "request", "response", "records", "jobs")


class EvidenceWriteError(Exception):
    """Required run evidence could not be written.

    Carries `stage` (one of EVIDENCE_STAGES, or `queue_trace` for the scheduler's own queue trace),
    `job_id`, `path` and the original `error` so the run can be stopped with a fatal reason that says
    where evidence was lost.
    """

    def __init__(self, stage, job_id, path, error):
        self.stage = stage
        self.job_id = job_id
        self.path = None if path is None else str(path)
        self.error = error
        super().__init__(f"cannot write {stage} evidence for job {job_id} at {self.path}: "
                         f"{type(error).__name__}: {error}")


class SinkSealed(EvidenceWriteError):
    """This evidence stage was refused because the sink is sealed or closed: the run was already
    finalized, and *nothing was written* for this stage.

    It is an `EvidenceWriteError` so no caller can ignore it, but a distinct type so the scheduler can
    tell "the run is over" apart from "this run just lost evidence it needs".
    """


class RecordSink:
    def __init__(self, out_dir, run_id, config_id, model_ids, clock=time):
        self.out = Path(out_dir)
        (self.out / "requests").mkdir(parents=True, exist_ok=True)
        (self.out / "responses").mkdir(parents=True, exist_ok=True)
        self.run_id, self.config_id, self.model_ids = run_id, config_id, model_ids
        self.clock = clock
        self.jobs_f = open(self.out / "jobs.jsonl", "a", encoding="utf-8")
        self.records_f = open(self.out / "records.jsonl", "a", encoding="utf-8")
        self.n_records = 0
        self.sealed = False
        self.closed = False
        self._state = threading.Lock()   # guards the flags below only; never held across a write
        self._writing = 0
        self._close_requested = False

    @staticmethod
    def _sync(f):
        f.flush()
        os.fsync(f.fileno())

    # ---- per-stage authorisation and owner hand-off ------------------------------------------------
    def _authorise_stage(self, stage, job_id, path):
        """Authorise one individual file or appended line, immediately before writing it.

        Raises SinkSealed (nothing written) once the sink is sealed or closed, so a call already inside
        its first stage can never start a second one.
        """
        with self._state:
            if self.closed:
                raise SinkSealed(stage, job_id, path, ValueError("sink already closed"))
            if self.sealed:
                raise SinkSealed(stage, job_id, path, ValueError("sink sealed: the run was finalized"))
            self._writing += 1

    def _finish_stage(self):
        with self._state:
            self._writing -= 1
            close_now = self._close_requested and not self._writing
        if close_now:
            self._close_files()

    def _close_files(self):
        self.sealed = self.closed = True
        self.jobs_f.close()
        self.records_f.close()

    def seal(self):
        """Refuse every evidence stage that has not begun yet; returns at once, from any thread.

        The run owner calls this when the run is finalized: files stay open (a stage already running
        finishes and keeps its files valid), but no new file or line may be started.
        """
        with self._state:
            self.sealed = True

    def close(self):
        """Seal the sink and close the result files; returns at once, never blocks.

        A stage already running keeps its files open and closes them when it returns, so no file is ever
        closed underneath its own writer. No further stage is authorised after this call.
        """
        with self._state:
            self.sealed = self.closed = True
            if self._writing:
                self._close_requested = True
                return
        self._close_files()

    # ---- evidence writing -------------------------------------------------------------------------
    def _write(self, path, payload):
        """The only filesystem call for whole-file evidence (tests substitute a failing device here)."""
        if isinstance(payload, bytes):
            Path(path).write_bytes(payload)
        else:
            Path(path).write_text(payload, encoding="utf-8")

    def _save(self, stage, job_id, path, payload):
        """Write one whole file of required evidence: one authorised stage."""
        self._authorise_stage(stage, job_id, path)
        try:
            self._write(path, payload)
        except EvidenceWriteError:
            raise
        except Exception as exc:
            raise EvidenceWriteError(stage, job_id, path, exc) from exc
        finally:
            self._finish_stage()

    def _save_json(self, stage, job_id, path, obj):
        try:
            payload = json.dumps(obj, indent=2)
        except Exception as exc:   # unserialisable evidence is lost evidence, not a formatting detail
            raise EvidenceWriteError(stage, job_id, path, exc) from exc
        self._save(stage, job_id, path, payload)

    def _append(self, stage, job_id, path, f, text):
        """Append one line to an open JSONL file and sync it: one authorised stage."""
        self._authorise_stage(stage, job_id, path)
        try:
            f.write(text)
            self._sync(f)
        except Exception as exc:
            raise EvidenceWriteError(stage, job_id, path, exc) from exc
        finally:
            self._finish_stage()

    def save_exchange(self, job_id, request, response):
        """Persist the raw request and the raw response of one job (two authorised stages)."""
        self._save_json("request", job_id, self.out / "requests" / f"{job_id}.json", request)
        self._save_json("response", job_id, self.out / "responses" / f"{job_id}.json", response)

    def save_input_frame(self, job_id, jpeg):
        """Keep exactly what the model saw for a camera job (local only, never in Git)."""
        frames = self.out / "frames"
        path = frames / f"{job_id}.jpg"
        try:
            frames.mkdir(exist_ok=True)
        except Exception as exc:
            raise EvidenceWriteError("input_frame", job_id, frames, exc) from exc
        self._save("input_frame", job_id, path, jpeg)
        return path

    def post(self, job, parsed):
        """Write the person records of one job, then the job line (two authorised stages); returns the
        post monotonic time."""
        job_id = job["job_id"]
        people = (parsed or {}).get("people") or [] if job["parse_status"] in ("ok", "ok_schema_violation") else []
        lines = []
        for idx, person in enumerate(people):
            rec = {"record_id": f"{self.run_id}/{job['job_id']}/{idx}", "run_id": self.run_id,
                   "config_id": self.config_id, "model": self.model_ids, "job_id": job["job_id"],
                   "frame_id": job["frame_id"], "source_id": job["source_id"], "source_ts": job["source_ts"],
                   "capture_wall": job["capture_wall"], "parse_status": job["parse_status"],
                   "schema_valid": job["parse_status"] == "ok", "person_index": idx, "attributes": person}
            if job.get("returned_from"):
                rec["returned_from"] = job["returned_from"]
            if job.get("cut_off"):  # no picture showed the whole person, so the record is less sure
                rec["cut_off"] = job["cut_off"]
            lines.append(json.dumps(rec) + "\n")
        self._append("records", job_id, self.out / "records.jsonl", self.records_f, "".join(lines))
        job["post_mono"] = self.clock.monotonic()
        job["post_wall"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        job["n_records_posted"] = len(people)
        self.n_records += len(people)
        self._append("jobs", job_id, self.out / "jobs.jsonl", self.jobs_f, json.dumps(job) + "\n")
        return job["post_mono"]
