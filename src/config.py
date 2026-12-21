"""Strict configuration loading without a mandatory third-party dependency.

The shipped .yaml files use JSON syntax, a valid YAML subset. Optional PyYAML
is used only when a user supplies conventional YAML instead.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from src.contracts import ConfigurationError, exact_keys, require_mapping


def canonical_hash(value) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_config(path: Path) -> dict:
    if not path.is_file():
        raise ConfigurationError("Configuration file not found: {}".format(path))
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ConfigurationError("Configuration is empty: {}".format(path))
    try:
        value = json.loads(text)
    except json.JSONDecodeError as json_error:
        try:
            import yaml
        except ImportError:
            raise ConfigurationError(
                "{} is not JSON-compatible YAML ({}). Restore the shipped file; "
                "ordinary YAML requires optional PyYAML.".format(path, json_error))
        try:
            value = yaml.safe_load(text)
        except Exception as error:
            raise ConfigurationError("Cannot parse {}: {}".format(path, error))
    value = dict(require_mapping(value, str(path)))
    if value.get("schema_version") != 1:
        raise ConfigurationError("Unsupported schema_version in {}".format(path))
    return value


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _number(value, low, high, name, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError("{} must be numeric".format(name))
    if not math.isfinite(value) or not low <= value <= high:
        raise ConfigurationError("{} is outside [{}, {}]".format(name, low, high))
    if integer and not isinstance(value, int):
        raise ConfigurationError("{} must be an integer".format(name))


def load_configuration(root: Path, project_path: Path, device_override=None, stage_override=None) -> dict:
    project = read_config(project_path)
    paths_doc = read_config(root / "configs" / "paths.yaml")
    suite = read_config(root / "configs" / "experiments" / "paper_suite.yaml")
    exact_keys(project, {"schema_version", "project_name", "stage", "execution",
                        "logging", "audit"},
               {"schema_version", "project_name", "stage", "execution", "logging", "audit"}, "project")
    if not isinstance(project["project_name"], str) or not project["project_name"].strip():
        raise ConfigurationError("project_name must be nonempty text")
    stage = stage_override or project["stage"]
    supported = {"project_setup_and_run_records", "verified_data_and_causal_imu_foundation", "pme_gsd_and_frozen_reference_reproduction", "learning_baselines_and_matched_controls", "published_comparators_and_external_readiness", "registered_full_experiments_and_results_release", "independent_detector_comparisons", "urbannav_preprocessing_and_transfer_readiness", "urbannav_method_and_independent_baseline_evaluation", "texcup_contribution_ablations", "texcup_gsd_tradeoff_and_guard_mechanisms", "texcup_effect_across_backbones", "texcup_published_detector_comparisons", "texcup_parameter_sensitivity"}
    if stage not in supported:
        raise ConfigurationError("This stage is not implemented: " + str(stage))
    project["stage"] = stage
    execution = require_mapping(project["execution"], "execution")
    exact_keys(execution, {"device", "seed", "deterministic_probe"},
               {"device", "seed", "deterministic_probe"}, "execution")
    device = device_override if device_override is not None else execution["device"]
    if not isinstance(device, str) or re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", device) is None:
        raise ConfigurationError("device must be auto, cpu, cuda, or cuda:N")
    _number(execution["seed"], 0, 2**32 - 1, "seed", integer=True)
    if not isinstance(execution["deterministic_probe"], bool):
        raise ConfigurationError("deterministic_probe must be boolean")
    project["execution"] = dict(execution, device=device)
    logging_cfg = require_mapping(project["logging"], "logging")
    exact_keys(logging_cfg, {"utc_offset_minutes"}, {"utc_offset_minutes"}, "logging")
    _number(logging_cfg["utc_offset_minutes"], -720, 840, "utc_offset_minutes", integer=True)
    audit = require_mapping(project["audit"], "audit")
    audit_keys = {"torch_probe_timeout_seconds", "nvidia_smi_timeout_seconds",
                  "max_protected_entries", "max_source_files", "max_source_file_bytes"}
    exact_keys(audit, audit_keys, audit_keys, "audit")
    for name, limits in {"torch_probe_timeout_seconds": (1, 300),
                         "nvidia_smi_timeout_seconds": (1, 60),
                         "max_protected_entries": (1, 10000),
                         "max_source_files": (1, 20000),
                         "max_source_file_bytes": (1024, 100000000)}.items():
        _number(audit[name], limits[0], limits[1], name, integer=True)

    exact_keys(paths_doc, {"schema_version", "paths", "required_existing"},
               {"schema_version", "paths", "required_existing"}, "paths config")
    paths = require_mapping(paths_doc["paths"], "paths")
    path_keys = {"data", "legacy_test", "verification_tests", "models", "outputs", "logs"}
    exact_keys(paths, path_keys, path_keys, "paths")
    resolved_paths = {}
    for key, raw in paths.items():
        if not isinstance(raw, str) or not raw.strip():
            raise ConfigurationError("Path {} must be nonempty text".format(key))
        path = Path(raw).expanduser()
        resolved_paths[key] = str((path if path.is_absolute() else root / path).resolve())
    # Fixed write destinations match the agreed scaffold and permit early logs.
    for key in ("outputs", "logs"):
        if Path(resolved_paths[key]) != (root / key).resolve():
            raise ConfigurationError("Project setup keeps {} at project/{}/".format(key, key))
    if resolved_paths["legacy_test"] == resolved_paths["verification_tests"]:
        raise ConfigurationError("test/ and tests/ must be different folders")
    for writable in ("outputs", "logs"):
        for protected in ("data", "legacy_test", "verification_tests", "models"):
            if is_within(Path(resolved_paths[writable]), Path(resolved_paths[protected])):
                raise ConfigurationError("{} overlaps protected {}".format(writable, protected))
    required = paths_doc["required_existing"]
    if not isinstance(required, list) or any(x not in path_keys for x in required):
        raise ConfigurationError("required_existing must list valid path keys")

    suite_keys = {"schema_version", "suite_id", "implemented_stages", "stages",
                  "scaffold", "experiment_contract"}
    exact_keys(suite, suite_keys, suite_keys, "paper_suite")
    if suite["implemented_stages"] != ["project_setup_and_run_records", "verified_data_and_causal_imu_foundation", "pme_gsd_and_frozen_reference_reproduction", "learning_baselines_and_matched_controls", "published_comparators_and_external_readiness", "registered_full_experiments_and_results_release", "independent_detector_comparisons", "urbannav_preprocessing_and_transfer_readiness", "urbannav_method_and_independent_baseline_evaluation", "texcup_contribution_ablations", "texcup_gsd_tradeoff_and_guard_mechanisms", "texcup_effect_across_backbones", "texcup_published_detector_comparisons", "texcup_parameter_sensitivity"]:
        raise ConfigurationError("Implemented stage registry differs from this release")
    if not isinstance(suite["stages"], list) or len(suite["stages"]) != 14:
        raise ConfigurationError("paper_suite must retain the six accepted stages and eight registered extensions")
    if [x.get("id") for x in suite["stages"] if isinstance(x, dict)] != ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14"]:
        raise ConfigurationError("Stage identities/order are invalid")
    if not isinstance(suite["scaffold"], dict) or not isinstance(suite["scaffold"].get("expected_files"), list):
        raise ConfigurationError("Missing scaffold expected_files")
    for name in suite["scaffold"]["expected_files"]:
        if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ConfigurationError("Unsafe scaffold path")
    contract = require_mapping(suite["experiment_contract"], "experiment_contract")
    f5 = require_mapping(contract.get("F5_declared_span_scale_check"), "F5_declared_span_scale_check")
    if f5.get("status") not in ("REGISTERED_NOT_EXECUTED", "EXECUTED_IN_ACCEPTED_PARENTS_RECHECK_AT_RELEASE"):
        raise ConfigurationError("The F5 measurement is registered, not executed, during project setup")
    bundle = {"project": project, "path_configuration": paths_doc,
              "resolved_paths": resolved_paths, "suite": suite}
    # Also rejects NaN/Infinity anywhere in the resolved JSON/YAML structure.
    bundle["resolved_config_sha256"] = canonical_hash(bundle)
    return bundle
