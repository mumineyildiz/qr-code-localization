# Proposed evaluation protocol

No results are supplied by this update.

1. Inspect every selected sequence, mark camera/screen/external-view type, assign independent trial groups and exclude duplicate/overlapping observations from independent counts.
2. Annotate each marker's exact expected payload independently, visible entry/exit frames and any invalid intervals. Do not use the evaluated decoder as ground truth.
3. Compare raw Pyzbar, raw OpenCV QR, fixed preprocessing and the future adaptive pipeline on identical frames, resolution and hardware. Record library versions and CPU model.
4. Keep development and held-out test sequences separate by trial group. Never randomly split adjacent frames as independent examples.
5. Report correct fresh decoding per eligible marker-frame pair, correct reading at least once per passage, time from first visible frame to first correct decode, and failed passages. For multiple codes, use marker-specific denominators.
6. Report false decoded payloads and wrong/stale tracked identities separately. Track-only predictions are not fresh decodes. Report undecoded passages when computing latency to avoid success-only bias.
7. Measure processing with a monotonic high-resolution clock; report median/p95 latency and throughput separately from source-video time. Desktop timing does not establish Raspberry Pi performance.
8. Ablate tracking, rectification and adaptive preprocessing. Report uncertainty across independent trials. Synthetic perturbations are separate robustness tests and do not create new real trials.

Use `passages_template.csv` for annotation and `decode_events_template.csv` for future logs. Preserve the existing `results_template.csv` as a legacy template; do not invent measurements.
