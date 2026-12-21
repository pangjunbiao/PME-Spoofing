"""Small information-boundary contracts; raw-data loading belongs to Verified Data and Causal IMU Foundation."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

OPERATIONAL_FIELDS = frozenset({
    "timestamp_ns", "sensor_id", "frame_id", "gnss_position_en_m",
    "imu_specific_force_mps2", "imu_angular_rate_radps", "receiver_quality",
    "support",
})
OFFLINE_ONLY_FIELDS = frozenset({
    "reference", "reference_position", "reference_velocity", "ground_truth",
    "label", "labels", "attack_onset", "onset", "injected_offset",
    "attack_direction", "attack_rate", "paired_clean", "evaluator_only",
})


class ConfigurationError(ValueError):
    """A configuration cannot be used without changing the declared contract."""


def require_mapping(value: Any, name: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ConfigurationError("{} must be a mapping/object".format(name))
    return value


def exact_keys(value: Mapping, allowed, required, name: str) -> None:
    unknown = set(value) - set(allowed)
    missing = set(required) - set(value)
    if unknown or missing:
        raise ConfigurationError("{}: unknown keys {}; missing keys {}".format(
            name, sorted(unknown), sorted(missing)))


def validate_operational_payload(payload: Mapping) -> None:
    """Fail closed on top-level fields and reject offline keys at any depth.

    This establishes a boundary helper, not a claim that raw data have been
    audited. Verified Data and Causal IMU Foundation will validate the actual loaders and physical field units.
    """
    require_mapping(payload, "operational payload")
    unknown = set(payload) - OPERATIONAL_FIELDS
    if unknown:
        raise ValueError("Non-operational top-level fields: {}".format(sorted(unknown)))

    def visit(value, location):
        if isinstance(value, Mapping):
            for key, item in value.items():
                if str(key).casefold() in OFFLINE_ONLY_FIELDS:
                    raise ValueError("Offline-only field at {}.{}".format(location, key))
                visit(item, "{}.{}".format(location, key))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, "{}[{}]".format(location, index))

    visit(payload, "runtime")


def boundary_smoke_check() -> dict:
    validate_operational_payload({"timestamp_ns": 1, "support": {"imu": True}})
    rejected = []
    for payload in ({"timestamp_ns": 1, "label": 1},
                    {"timestamp_ns": 1, "receiver_quality": {"attack_onset": 2}}):
        try:
            validate_operational_payload(payload)
        except ValueError:
            rejected.append(True)
        else:
            rejected.append(False)
    ok = not (OPERATIONAL_FIELDS & OFFLINE_ONLY_FIELDS) and all(rejected)
    if not ok:
        raise RuntimeError("Information-boundary smoke check failed")
    return {"passed": True, "valid_example_accepted": True,
            "top_level_offline_field_rejected": rejected[0],
            "nested_offline_field_rejected": rejected[1],
            "scope": "schema helper only; no dataset or detector was tested"}
