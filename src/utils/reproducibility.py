"""Read-only environment/GPU audit with PyTorch isolated in a child process."""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

PACKAGES = ("numpy", "torch", "scipy", "scikit-learn", "pandas", "matplotlib",
            "ncps", "PyYAML", "psutil", "setuptools", "pip")
ENV_KEYS = ("CONDA_DEFAULT_ENV", "CONDA_PREFIX", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES",
            "PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG")
PROBE_MARKER = "GNSS_ENVIRONMENT_PROBE_JSON="


def installed_packages() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    all_versions = []
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            all_versions.append((name, dist.version))
    return {"selected": versions, "all": sorted(set(all_versions), key=lambda x: x[0].casefold())}


def _torch_probe(requested_device, seed, deterministic):
    """Runs in a separate interpreter; no dataset or model is loaded."""
    report = {"torch_import_ok": False, "numpy_import_ok": False,
              "cuda_available": False, "cuda_smoke_test": {"status": "not_run"},
              "requested_device": requested_device}
    try:
        import numpy as np
        report.update(numpy_import_ok=True, numpy_version=np.__version__,
                      numpy_smoke_passed=bool(np.arange(256, dtype=np.int64).sum() == 32640))
    except Exception as error:
        report["numpy_error"] = repr(error)
    try:
        import torch
        report.update(torch_import_ok=True, torch_version=str(torch.__version__),
                      torch_cuda_build=str(torch.version.cuda) if torch.version.cuda else None,
                      cudnn_version=torch.backends.cudnn.version(),
                      cuda_available=bool(torch.cuda.is_available()))
        torch.manual_seed(seed)
        if deterministic:
            if hasattr(torch, "use_deterministic_algorithms"):
                torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        report["torch_cpu_smoke_passed"] = bool(torch.arange(256, dtype=torch.int64).sum().item() == 32640)
        report["cuda_devices"] = []
        if report["cuda_available"]:
            count = torch.cuda.device_count()
            report["cuda_device_count"] = count
            for index in range(count):
                try:
                    p = torch.cuda.get_device_properties(index)
                    report["cuda_devices"].append({"index": index, "name": p.name,
                        "total_memory_bytes": p.total_memory, "capability": [p.major, p.minor],
                        "multiprocessors": p.multi_processor_count})
                except Exception as error:
                    report["cuda_devices"].append({"index": index, "error": repr(error)})
            if requested_device == "cpu":
                report["cuda_smoke_test"] = {"status": "skipped_by_cpu_request"}
            else:
                index = int(requested_device.split(":", 1)[1]) if ":" in requested_device else 0
                if index >= count:
                    raise RuntimeError("Requested CUDA index {} but only {} devices visible".format(index, count))
                device = "cuda:{}".format(index)
                start = time.perf_counter()
                x = torch.arange(1, 257, dtype=torch.float32, device=device).reshape(16, 16)
                y = x @ torch.eye(16, dtype=torch.float32, device=device)
                torch.cuda.synchronize(index)
                error = float((y - x).abs().max().item())
                total = float(y.sum().item())
                passed = bool(torch.isfinite(y).all().item()) and error <= 1e-6 and total == 32896.0
                report["cuda_smoke_test"] = {"status": "passed" if passed else "failed",
                    "device": device, "max_abs_error": error, "sum": total,
                    "elapsed_seconds": time.perf_counter() - start,
                    "scope": "16x16 tensor identity-product smoke test; no training"}
        report["deterministic_probe"] = bool(deterministic)
    except Exception as error:
        report["torch_or_cuda_error"] = repr(error)
        report["probe_traceback"] = traceback.format_exc()
        if report["cuda_available"] and requested_device != "cpu":
            report["cuda_smoke_test"] = {"status": "failed", "error": repr(error)}
    return report


def audit_environment(root: Path, execution: dict, audit: dict) -> dict:
    requested = execution["device"]
    seed = execution["seed"]
    random.seed(seed)
    packages = installed_packages()
    report = {"python": {"version": sys.version, "executable": sys.executable,
                          "implementation": platform.python_implementation()},
              "platform": {"system": platform.system(), "release": platform.release(),
                           "machine": platform.machine(), "processor": platform.processor(),
                           "cpu_logical_count": os.cpu_count()},
              "packages": packages, "environment": {k: os.environ[k] for k in ENV_KEYS if k in os.environ},
              "requested_device": requested, "seed": seed,
              "scope": "environment audit and tiny tensor checks only; no detector, dataset experiment or training",
              "warnings": []}
    code = ("import json; from src.utils.reproducibility import _torch_probe, PROBE_MARKER; "
            "print(PROBE_MARKER+json.dumps(_torch_probe(" + repr(requested) + "," + str(seed) + "," +
            repr(execution["deterministic_probe"]) + "),allow_nan=False))")
    child_env = os.environ.copy()
    child_env["PYTHONHASHSEED"] = str(seed)
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    child_env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(root), env=child_env,
                              capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=audit["torch_probe_timeout_seconds"])
        report["probe_exit_code"] = proc.returncode
        report["probe_stdout_tail"] = proc.stdout[-8000:]
        report["probe_stderr_tail"] = proc.stderr[-12000:]
        lines = [x[len(PROBE_MARKER):] for x in proc.stdout.splitlines() if x.startswith(PROBE_MARKER)]
        if proc.returncode == 0 and lines:
            report["torch_probe"] = json.loads(lines[-1])
        else:
            report["torch_probe"] = {"torch_import_ok": False,
                                     "error": "child probe failed or returned no report"}
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        report["torch_probe"] = {"torch_import_ok": False, "error": repr(error)}
    smi = shutil.which("nvidia-smi")
    if not smi and os.name == "nt":
        candidate = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        if candidate.is_file():
            smi = str(candidate)
    report["nvidia_smi"] = {"available": bool(smi)}
    if smi:
        try:
            result = subprocess.run([smi, "--query-gpu=index,name,driver_version,memory.total",
                                     "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                    encoding="utf-8", errors="replace",
                                    timeout=audit["nvidia_smi_timeout_seconds"])
            report["nvidia_smi"].update(exit_code=result.returncode, stdout=result.stdout[-8000:],
                                        stderr=result.stderr[-4000:])
        except (OSError, subprocess.SubprocessError) as error:
            report["nvidia_smi"]["error"] = repr(error)
    probe = report["torch_probe"]
    cuda_ok = probe.get("cuda_smoke_test", {}).get("status") == "passed"
    report["selected_device"] = probe["cuda_smoke_test"]["device"] if cuda_ok and requested != "cpu" else "cpu"
    report["requested_device_satisfied"] = requested in ("auto", "cpu") or cuda_ok
    if not probe.get("numpy_import_ok") or not probe.get("numpy_smoke_passed"):
        report["warnings"].append("NumPy import/smoke check is unavailable; inspect the probe report before later stages.")
    if not probe.get("torch_import_ok"):
        report["warnings"].append("PyTorch could not be imported in the isolated probe; no package was changed.")
    if requested == "auto" and not cuda_ok:
        report["warnings"].append("CUDA was not validated; auto selected CPU for the current setup stage.")
    if probe.get("torch_or_cuda_error"):
        report["warnings"].append("A PyTorch/CUDA diagnostic failed; inspect torch_probe and stderr.")
    report["later_stage_readiness"] = {
        "numpy_imported": bool(probe.get("numpy_import_ok")),
        "numpy_smoke_passed": bool(probe.get("numpy_smoke_passed")),
        "torch_imported": bool(probe.get("torch_import_ok")),
        "torch_cpu_smoke_passed": bool(probe.get("torch_cpu_smoke_passed")),
        "cuda_smoke_passed": cuda_ok,
        "not_a_full_scientific_dependency_validation": True}
    return report
