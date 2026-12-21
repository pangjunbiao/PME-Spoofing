# Detached reproduction verification

The Phase 6 report records a successful run on 21 December 2026 in a new
materialized runtime on Windows using the existing Python 3.8.19 environment.

| Suite | Verified result |
|---|---|
| factorial | 48 cohort rows; 30 full-history regressions; 6,144 attack records |
| cost-mechanism | 2,310 histories; 32 selected rows; 768 paired attacks; 28 contrasts |
| published | 12 rows; 4,608 attack records |
| sensitivity-pme | 34 history regressions; 504 fixed-design interventions; 308 causal field comparisons |
| baselines | 16 rows and 16 full traces; 6,144 case records |
| urbannav | 11 full traces; 4,224 case recounts |
| stereo | 4 full traces; 1,536 case recounts; 7 unit checks |

All seven suites passed; 2,127 runtime files retained their verified identities.
The observed UrbanNav Proposed metrics are 253, 326, 384, 17, 39.79 and 28.58
in the documented metric order. These are measured values, not overrides.

Scope: this is prepared/frozen replay and the registered floor-only refit,
not full raw-data reconstruction or training. Historical files are required
for the registered checks. The Python historical-read guard was diagnostic,
not a filesystem sandbox. Independent clean dependency installation and
cross-platform equivalence were not tested.
