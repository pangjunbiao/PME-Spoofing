# S8: computational cost and memory usage (final configuration)

This is a separate supplementary replay, using the accepted final protected MLP/GSD policy (B: tau=30 s, kappa=0.25, eta=0.5, persistence=2). The existing seven registered experiments and their pinned manifests are unchanged. The preceding historical three-row-persistence benchmark is not the final S8 result.

## Recorded results

The [aggregate tables and measurements](../reproduction/s8/results/) are from the completed December 22, 2026 final-B run, with seven detectors, two normal histories, three repetitions per history (42 measurements), 14 fresh workers, and zero reused measurements. All numerical regressions passed. The final proposed decision/support traces were checked against the accepted B artifacts after computation. The source and recorded run are bound in [VERIFICATION.json](../reproduction/s8/results/VERIFICATION.json). The [LaTeX section](../reproduction/s8/results/SUPPLEMENTARY_S8_FINAL_B.tex) contains the final S8 table values and their interpretation.

The proposed detector's time was 23.8382 and 11.3638 ms/GNSS epoch (median of three runs) on May 9 and May 12; the respective individual ranges were 5.4371–26.2715 and 10.8993–26.7284. These substantial variations are retained, not filtered or replaced with the faster historical measurements. They are measurements of this run, not a worst-case timing bound. The median-total repetition supplies the component breakdown. The run used Windows/Python 3.8.19, NumPy 1.24.4, PyTorch 1.13.0+cu117, ncps 1.0.1, CPU and one numerical-computation thread. Peak process memory includes full-history arrays, interpreter and framework; it is not bounded streaming-state memory. The stored proposed payload counts the selected deployed calibration including persistence=2 rather than the old calibration file. Footprint counts stored exported files, not an optimized embedded image.

## Reproduce (Windows PowerShell)

Use the existing validated environment and the two exact separately authorized input layers as specified in [DATASETS_AND_ASSETS.md](DATASETS_AND_ASSETS.md). S8 additionally needs 12 prepared baseline verification traces listed by path and SHA-256 in [s8_manifest.json](../reproduction/s8/s8_manifest.json). These are not included in the public code repository; access to the authorized prepared input trees is necessary. Raw dataset downloads alone do not satisfy the pinned manifests. The layer preparation command copies only those 12 traces from an authorized source tree with the listed relative paths.

From the repository root, set these directories to their actual locations outside Git:

```powershell
$Assets = 'C:\PMEGSD_assets'
$Verification = 'C:\PMEGSD_verification'
$Source = 'C:\PMEGSD_authorized_source_tree'
$Extra = Join-Path $env:TEMP ('PMEGSD_s8_ref_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
python reproduction/s8/prepare_reference_layer.py --source "$Source" --destination "$Extra"
```

If an authorized exact 12-file layer is already supplied, set $Extra to that directory instead. Run:

```powershell
$Run = Join-Path $env:TEMP ('PMEGSD_s8_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
python reproduction/s8/reproduce_s8.py --repo . --assets "$Assets" --verification "$Verification" --s8-verification "$Extra" --work-root "$Run" --deny-root "$Source"
```

The work root must be new, outside the input trees and repository. Allocate at least several GiB of free disk space. The runner verifies and materializes the pinned release and additional reference layer, uses fresh CPU inference from native IMU and prepared GNSS, and creates a new benchmark module only in the detached runtime. No re-training or tuning is performed. The 12 verification traces are regression targets, not timed predictor inputs.

Acceptance: S8_FINAL_B_REPLAY_PASSED, 14 fresh workers, 42 timing samples, required invariants matched, and exact final-B alarm/support regressions. Review the run's S8_PORTABLE_SUMMARY.json and the new benchmark review archive under the work root. Numerical invariants are verified; timing and memory are hardware/run-dependent and need not equal the recorded table. Run on an idle machine for more stable timing. The existing seven-suite all command does not invoke this separate S8 replay. The old main.py --computational-cost path is a historical benchmark engine and is not the final S8 command.
