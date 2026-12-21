# Raspberry Pi 5 results

Results of the embedded experiments in the manuscript (Raspberry Pi 5, 8 GB, Ubuntu 26.04 64-bit, Linux 7.0.0-1024-raspi,
one pinned core, one repetition). Produced with `pi/run_pi.sh` (see `pi/KONTROL_LISTESI.md`).

| File | Content | Manuscript |
|---|---|---|
| `pi_roi_1_tekrar.xlsx` | Region-level experiment, 13 configurations (report of `report_qr_matched_runs.py`) | Table 3 |
| `machine_comparison.csv` | Pi vs. laptop: pass/ROI counts and total CPU ratio per configuration (`compare_frame_records.py`) | Table 3, Sect. 4.2 |
| `frame_mismatches.csv` | Every ROI outcome on the Pi seen in none of the five laptop repetitions | Sect. 4.2 |
| `pi_e2e_detect_summary.csv` | End to end: OpenCV localization + 13 region pipelines (`benchmark_qr_end_to_end.py --localizer detect`) | Table 4 |
| `pi_e2e_full_summary.csv` | End to end: full-frame decoding, 4 plain decoders (`--localizer full`) | Table 4 |
| `thermal_*.csv` | Temperature, ARM clock and throttling flags every 30 s | Sect. 4.2 |

Per-frame and per-ROI raw records (`runs/pi_roi`, `runs/pi_e2e_detect`, `runs/pi_e2e_full`) are not included here.
