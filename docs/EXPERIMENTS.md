# Experiment map and acceptance criteria

The six reported metrics are detections before 5 m, detections before 10 m,
detections within 180 s, normal alarms, false alarms/hour, and capped mean delay
in seconds. Each main role has 384 attacks. Development validation and the
inspected cross-day check retain their original roles; no cross-day retuning
is performed in the frozen comparisons.

| CLI identifier | Output | Verification scope |
|---|---|---|
| factorial | Main/readout factorization and complete supplementary neural-readout table | 48 cohort rows (16 overall rows), 30 full-stream regressions, 6,144 attack records. Recompute decision calibration and rules from frozen readouts. |
| cost-mechanism | Comparable-cost operating points, mechanism figure, updated ablation, paired raw-scale statistics and paired component intervals | Recompute selected cost grid, 2,310 history regressions; the original floor-only refit and mechanism statistics, 768 paired attacks; 28 paired contrasts and 10,000 bootstrap draws. Some component estimates use indexed accepted decisions. |
| published | TEX-CUP adapted MM-VIDC and PADS-O main and supplementary configurations | 12 rows across two days, 4,608 cases. Replay adapted implementations, not original author code. |
| sensitivity-pme | Sensitivity figure and supplementary fixed-design mechanism/causality checks | Recompute 17 selected settings across two roles (34 exact decision-history comparisons), 504 fixed-design interventions and causal-prefix checks. No exhaustive grid refit. |
| baselines | Standard standalone detectors plus matched-label MLP and CfC | Fresh physical features and inference with frozen fitted quantities; 16/16 metrics and exact decision/support traces, 6,144 attack records. |
| urbannav | External transfer comparison (nine main rows plus two broader controls) | Fresh locked inference from exact prepared packages, 4,224 case recounts; verify complete traces. |
| stereo | IMU and stereo/VO comparison | Fresh inference from frozen image-derived factors and fitted quantities; 1,536 case recounts, four full traces, original algorithm checks. No raw image reprocessing. |

## Expected UrbanNav correction

The observed Proposed method is 253 before 5 m, 326 before 10 m, 384
within 180 s, 9 normal alarms, 21.07 FA/h and 28.58 s capped delay.

## Output navigation

The new work root has `w/` (materialized runtime) and `r/` (experiment outputs).
The seven suite directories under `r/` are `c,d,e,f,g,u,v`, in the same order as
the table. 


## Supplementary S8 CPU cost

The separate [final-B S8 benchmark](S8_COMPUTATIONAL_COST.md) runs seven detectors on two normal histories with three fresh repetitions each (42 measurements), checks numerical regressions, and reports amortized CPU cost and stored footprint.
