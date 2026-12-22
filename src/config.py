"""Load and validate run configs; enforce the B0 baseline (spec section 5, Gate B item 5).

load_config() accepts only the keys listed in ALLOWED_KEYS, so a new optimization knob cannot be added
silently. validate_b0() rejects every pre-applied optimization under a B0 config id. validate_launch()
and validate_request() check what is actually sent to llama-server, not just what the YAML says.
"""
import hashlib
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent

ALLOWED_KEYS = {
    "config_id": None, "status": None, "assignment": None,
    "platform": {"board", "ram_gb", "architecture", "deployed_inference_location", "cooling", "power_supply"},
    "model": {"family", "source_repository", "source_revision", "language_size", "language_storage_precision",
              "vision_storage_precision", "language_artifact_file", "language_artifact_sha256",
              "vision_artifact_file", "vision_artifact_sha256", "model_manifest", "weight_quantization",
              "vision_quantization", "pruning_or_finetuning"},
    "runtime": {"engine", "commit", "patches", "binary", "backend", "lifecycle_policy", "prompt_cache",
                "image_feature_reuse", "chat_history_reuse", "use_model_default_chat_template", "thinking_enabled",
                "schema_constrained_generation", "sampling", "context_size", "parallel_slots", "threads",
                "core_affinity"},
    "source": {"mode", "stream_manifest", "replay_speed", "source_sampled_fps", "frame_mode",
               "description_interval_seconds", "source_resolution", "preprocessing", "person_or_doorway_crop",
               "replay_waits_for_inference"},
    "scheduler": {"description_job_queue_bound", "drop_policy", "log_offered_accepted_failed_pending",
                  "log_source_and_busy_drops", "detector_enabled", "tracker_enabled", "event_gate_enabled",
                  "novelty_suppression_enabled", "best_frame_selection"},
    "output": {"request_every_visible_person", "retain_all_returned_person_records",
               "retain_raw_reasoning_and_response", "prompt_file", "prompt_sha256", "schema_validation_file",
               "schema_sha256", "repair_invalid_output"},
    "measurement": {"collector_interval_ms", "power_method", "stage_timing", "image_token_count", "memory_scope",
                    "preserve_terminated_runs"},
    "run_limits": {"max_tokens", "request_timeout_seconds", "run_wall_limit_seconds"},
    "fault_stop": {"thermal_c", "thermal_hold_s", "fan_min_temp_c", "fan_hold_s"},
    "addons": {"directional_counts", "occupancy", "visit_matching", "visit_duration", "reid_model"},
    # OPT-01: lineage is allowed on non-B0 configs only; B0 configs omit it.
    "lineage": {"parent_config_id", "experiment_id", "ledger_entry_id", "parent_ledger_entry_id"},
}
SAMPLING_KEYS = {"temperature", "top_k", "top_p", "min_p", "presence_penalty", "repeat_penalty"}

# B0 values fixed by the specification's starting point or our recorded decisions (D6, D9, D10).
B0_SAMPLING = {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0,
               "repeat_penalty": 1.0}
B0_MAX_TOKENS = 4096
B0_COMMIT = "620d2225cc436ab0b001e3200e590e3b286ef9ab"
B0_PATCH = ("patches/llama.cpp/0001-mtmd-stage-timing.patch",
            "b9205fee511869a5a78cd674d48cf3cd430d000d6b520d89a5d130571d6a0807")

# Launch flags that would change model behaviour or reuse work; never allowed in B0.
FORBIDDEN_FLAG_PREFIXES = ("--grammar", "--json-schema", "--chat-template", "--reasoning-budget", "--reasoning-effort",
                           "--image-min-tokens", "--image-max-tokens", "--cache-reuse", "--cache-type",
                           "--model-draft", "-md", "--spec", "--draft", "--lora", "--control-vector", "--swa-full")
REQUIRED_FLAGS = [["--no-cache-prompt"], ["--cache-ram", "0"], ["--ctx-checkpoints", "0"], ["-np", "1"],
                  ["--reasoning-format", "none"]]
FORBIDDEN_REQUEST_KEYS = {"grammar", "json_schema", "response_format", "cache_prompt_reuse", "chat_template_kwargs",
                          "reasoning_budget", "id_slot", "lora", "n_probs_cache"}


class ConfigError(Exception):
    pass


def load_config(path):
    """Load a YAML config and reject unknown sections or keys (closed key set)."""
    cfg = yaml.safe_load(Path(path).read_text())
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path}: not a mapping")
    errors = []
    for section, value in cfg.items():
        if section not in ALLOWED_KEYS:
            errors.append(f"unknown section '{section}'")
        elif ALLOWED_KEYS[section] is not None:
            if not isinstance(value, dict):
                errors.append(f"section '{section}' must be a mapping")
                continue
            errors += [f"unknown key '{section}.{k}'" for k in value if k not in ALLOWED_KEYS[section]]
    sampling = (cfg.get("runtime") or {}).get("sampling")
    if isinstance(sampling, dict):
        errors += [f"unknown key 'runtime.sampling.{k}'" for k in sampling if k not in SAMPLING_KEYS]
    if errors:
        raise ConfigError("; ".join(errors))
    return cfg


def sha256_of(rel_path):
    return hashlib.sha256((REPO / rel_path).read_bytes()).hexdigest()


def validate_b0(cfg):
    """Return a list of reasons this config is not the prescribed B0 baseline (empty list = valid B0)."""
    e = []

    def need(cond, msg):
        if not cond:
            e.append(msg)

    if not str(cfg.get("config_id", "")).startswith("B0"):
        return []  # not a B0 config: B0 rules do not apply
    p, m, r = cfg.get("platform", {}), cfg.get("model", {}), cfg.get("runtime", {})
    s, q, o = cfg.get("source", {}), cfg.get("scheduler", {}), cfg.get("output", {})
    lim, add = cfg.get("run_limits", {}), cfg.get("addons", {})

    need(p.get("board") == "Raspberry_Pi_5" and p.get("ram_gb") == 8, "platform must be the Raspberry Pi 5 8 GB")
    need(p.get("deployed_inference_location") == "pi", "inference must run on the Pi")

    need(m.get("language_size") == "2B", "language model must be the 2B member")
    need(m.get("language_storage_precision") == "BF16", "language decoder must be BF16")
    need(m.get("vision_storage_precision") == "F16", "vision encoder must be F16")
    for flag in ("weight_quantization", "vision_quantization", "pruning_or_finetuning"):
        need(m.get(flag) is False, f"model.{flag} must be false in B0")
    models = json.loads((REPO / "manifests" / "models.json").read_text())
    by_role = {a["role"]: a for a in models["artifacts"]}
    lang, vis = by_role["baseline_language_decoder"], by_role["baseline_vision_encoder_projector"]
    need(m.get("language_artifact_file") == lang["file"] and m.get("language_artifact_sha256") == lang["sha256"],
         "language artifact does not match manifests/models.json (BF16 file + hash)")
    need(m.get("vision_artifact_file") == vis["file"] and m.get("vision_artifact_sha256") == vis["sha256"],
         "vision artifact does not match manifests/models.json (F16 mmproj + hash)")

    need(r.get("engine") == "llama.cpp" and r.get("commit") == B0_COMMIT, "runtime must be the pinned llama.cpp commit")
    patches = [(x.get("file"), x.get("sha256")) for x in (r.get("patches") or [])]
    need(patches == [B0_PATCH], "only the timing patch 0001 (exact hash) is allowed in B0")
    need(r.get("backend") == "cpu", "backend must be cpu")
    for flag in ("prompt_cache", "image_feature_reuse", "chat_history_reuse", "schema_constrained_generation"):
        need(r.get(flag) is False, f"runtime.{flag} must be false in B0")
    need(r.get("use_model_default_chat_template") is True, "default chat template must be used")
    need(r.get("thinking_enabled") is True, "thinking must stay enabled in B0")
    need(r.get("sampling") == B0_SAMPLING, f"sampling must equal the declared D10 values {B0_SAMPLING}")
    need(r.get("parallel_slots") == 1, "exactly one server slot")
    need(r.get("core_affinity") is None, "no core affinity tuning in B0")

    need(s.get("frame_mode") == "full_frame", "B0 input must be the full frame")
    need(s.get("person_or_doorway_crop") is False, "no person/doorway crop in B0")
    need(s.get("replay_waits_for_inference") is False, "replay must not wait for inference")
    need(s.get("description_interval_seconds") == 30, "fixed description interval must be 30 s")
    need(s.get("preprocessing") == "model_runtime_defaults", "image preprocessing must be the runtime default")

    need(q.get("description_job_queue_bound") is None, "B0 job queue must be unbounded")
    need(q.get("drop_policy") == "none_for_accepted_baseline_jobs", "B0 must not drop accepted jobs")
    for flag in ("detector_enabled", "tracker_enabled", "event_gate_enabled", "novelty_suppression_enabled",
                 "best_frame_selection"):
        need(q.get(flag) is False, f"scheduler.{flag} must be false in B0")

    need(o.get("request_every_visible_person") is True, "prompt must ask for every visible person")
    need(o.get("retain_all_returned_person_records") is True, "every returned record must be kept")
    need(o.get("repair_invalid_output") is False, "invalid output must never be repaired")
    for key, file_key in (("prompt_sha256", "prompt_file"), ("schema_sha256", "schema_validation_file")):
        try:
            need(o.get(key) == sha256_of(o.get(file_key)), f"output.{file_key} hash mismatch")
        except (OSError, TypeError):
            e.append(f"output.{file_key} missing")

    need(lim.get("max_tokens") == B0_MAX_TOKENS, f"max_tokens must be {B0_MAX_TOKENS} (decision D10)")
    need(not any(v for v in add.values()), "add-ons must be off in B0")
    return e


def validate_optimized(cfg):
    """Rules for optimized (non-B0) configs. Empty list = OK. Never applied to B0 ids.

    Optimized configs reuse the same closed key set as B0 but must declare an OPT_ id and
    lineage that points at a previous accepted parent. validate_b0() stays untouched.
    """
    e = []
    cid = str(cfg.get("config_id", ""))
    if cid.startswith("B0"):
        return []
    if not cid.startswith("OPT_"):
        e.append("optimized config_id must start with OPT_ (never reuse a B0 id)")
    lineage = cfg.get("lineage")
    if not isinstance(lineage, dict):
        e.append("optimized configs require a lineage mapping")
    else:
        for key in ("parent_config_id", "experiment_id", "ledger_entry_id"):
            if not lineage.get(key):
                e.append(f"lineage.{key} is required")
        parent = lineage.get("parent_config_id")
        if parent == cid:
            e.append("lineage.parent_config_id must differ from config_id")
    return e


def validate_launch(cmd):
    """Reasons the actual llama-server command line is not B0 (empty list = OK)."""
    e = [f"forbidden launch flag {a}" for a in cmd if a.startswith(FORBIDDEN_FLAG_PREFIXES)]
    for flag in REQUIRED_FLAGS:
        n = len(flag)
        if not any(cmd[i:i + n] == flag for i in range(len(cmd) - n + 1)):
            e.append(f"missing launch flag {' '.join(flag)}")
    return e


def validate_request(body):
    """Reasons a request body is not B0 (empty list = OK)."""
    e = [f"forbidden request key {k}" for k in body if k in FORBIDDEN_REQUEST_KEYS]
    if body.get("cache_prompt") is not False:
        e.append("request must set cache_prompt=false")
    if body.get("max_tokens") != B0_MAX_TOKENS:
        e.append(f"request max_tokens must be {B0_MAX_TOKENS}")
    return e
