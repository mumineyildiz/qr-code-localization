# QR Code Reading under Print Degradation and Variable Illumination

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25103979.svg)](https://doi.org/10.5281/zenodo.25103979)

Data, code and raw results for the article

> M. Yıldız and A. Coşgun Şamakon, “Real-time QR code reading under print degradation and variable illumination: decoders, conditional enhancement and embedded evaluation on a Raspberry Pi 5”, manuscript in preparation, 2026.

The study compares four open-source QR decoders (a Pyzbar-based reader, OpenCV `QRCodeDetector`, WeChatQRCode and ZXing-C++), alone and combined with CLAHE, a Retinex-based enhancer and LIME, on 72 smartphone videos of floor-mounted QR prints. It also analyzes AdaptLIME-QR, a cascade that applies LIME after failed reads only when both the scene and the region of interest (ROI) are dim. All configurations were timed per region on a laptop and on a Raspberry Pi 5, and end to end on the Raspberry Pi 5, for a two-stage pipeline with OpenCV QR localization and for full-frame decoding.

Department of Mechatronics Engineering, Necmettin Erbakan University, Konya, Türkiye. Funded in part by TÜBİTAK 2209-A (grant 1919B012306993).

## Dataset

`data/videos/` holds the 72 MP4 recordings: 8 QR identities × 3 illumination conditions × 3 in-plane camera orientations. Each video shows five prints of the same QR code in the order clean, pronounced stain, surface mark/crease, local damage and central occlusion, i.e. 360 print passes and 22,801 fully visible print–frame pairs in total.

- **Recording:** Samsung Galaxy S22, handheld horizontally about 30 cm above the prints, 1× zoom, nominal 30 frames/s, 1080 × 1920 or 1920 × 1080 pixels, automatic camera filters disabled. The videos are real recordings; the prefix `synthetic_qr_` in the file names refers only to the digitally generated QR codes that were printed.
- **File names:** `synthetic_qr_<ID>_<illumination>_<orientation>.mp4`, where the illumination labels are Turkish: `Aydınlık` = daylight (ceiling lamps on), `Loş` = dim (lamps off), `Parlak_Işık` = flash. Three file names contain a space before the orientation (for example `synthetic_qr_03_Loş_ 90.mp4`); they are kept unchanged because the result files refer to them.
- **Expected payloads:** `data/manifests/qr72_payloads.json` (hex bytes per QR identity).
- **Reference annotations:** `data/annotations/qr72_reference_annotations.zip` contains `files.json` (the videos in the index order used by the scripts), `identified/NN.json` (the reference corner quadrilateral of each of the five prints; its `quality` field records whether a quadrilateral is a reference, manually marked, or estimated) and `prepared/NN.npz` (one 3 × 3 frame-to-reference transform per video frame, array `t`).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Decoder pipelines and enhancement steps used by the experiments (`qr_zxing_clahe_lime_hizli.py` is AdaptLIME-QR; `qr_video_isik_tahmini_hizli.py` the histogram-based dimness decision; `qr_zxing_low_light_retries.py` LIME; `qr_retinex_unet.py` the Retinex-based enhancer) |
| `src/models/qr_retinex_unet_lolv1.pt` | Weights of the Retinex-based enhancer (trained on LOL-v1, 1,000 steps) |
| `experiments/` | Benchmark, report and analysis scripts (see below); the `compare_*` and `revision_*` modules provide shared helpers imported by the benchmarks |
| `experiments/results/` | Raw results and frame-level records behind the reported numbers |

## Results and their sources

| File in `experiments/results/` | Used for |
|---|---|
| `72_video_13_yontem_5_tekrar_ortak_kosu.xlsx` | Table 1, Figure 2(d), the print-condition table and the times to first correct read (common experiment: 13 configurations, five repetitions, one pinned CPU core) |
| `72_video_13_yontem_5_tekrar_kare_kayitlari.zip` | Per-ROI records of all five repetitions of the common experiment, with `environment.json` (software versions, CPU, command line, SHA-256 of the inputs) |
| `pairwise_tests_adaptlime_vs_12.csv` | McNemar and sign-flip tests with Holm adjustment (Section 4), produced by `stats_pairwise_tests.py` |
| `72_video_zxing_ablasyon_capa_5_tekrar.xlsx`, `…_kare_kayitlari.zip` | Ablation table: ZXing-C++, + CLAHE, + LIME in dim, AdaptLIME-QR (separate five-repetition experiment) |
| `72_video_zxing_clahe_lime_hizli_dogrudan_test.xlsx` | Paired comparison of the earlier and final implementations of the cascade (87.65 s versus 73.25 s) |
| `lime_threshold_sensitivity.csv` | Threshold sensitivity of the dimness decision (Section 3.3.1), produced by `lime_threshold_sensitivity.py` from `major_revision_72_videos/video_records/` (scene and ROI brightness of every ROI), `major_revision_72_videos/lime_threshold_uncached_roi_brightness.csv` (six ROI values recomputed from the videos) and the decoding outcomes in `72_video_zxing_clahe_lime_karsilastirmasi.xlsx`; no CPU time is measured |
| `72_video_cekim_hizi.xlsx` | Video durations used for the camera-speed estimate |
| `72_video_qr_okuma_sonuclari.xlsx` | Reference input: the 360 print passes and their fully visible frames |
| `72_video_tablo_i_tek_cekirdek_dogrudan.xlsx`, `72_video_zxing_clahe_lime_karsilastirmasi.xlsx` | Reference inputs against which the benchmarks verify their decoded outputs |

Sheet and column names in the workbooks are in Turkish.

## Reproducing the results

```bash
python3.11 -m venv .venv && source .venv/bin/activate
sudo apt-get install libzbar0
pip install -r requirements.txt
```

The WeChatQRCode models (`detect_2026april.onnx`, `sr_2026april.onnx`) are available from <https://huggingface.co/opencv/opencv_contribution/tree/main/wechat_qr>; their SHA-256 hashes are recorded in `environment.json`.

The benchmarks read a dataset folder with the layout `files.json`, `videos/NN.mp4`, `identified/NN.json`, `prepared/NN.npz`. It can be assembled from this repository:

```bash
mkdir -p DATASET/videos
unzip data/annotations/qr72_reference_annotations.zip -d DATASET
python - <<'PY'
import json, os
names = json.load(open("DATASET/files.json", encoding="utf-8"))
for i, name in enumerate(names):
    os.symlink(os.path.abspath(f"data/videos/{name}"), f"DATASET/videos/{i:02d}.mp4")
PY
```

Common experiment (Table 1) and ablation:

```bash
python experiments/benchmark_qr_matched_runs.py --dataset DATASET \
  --reference experiments/results/72_video_qr_okuma_sonuclari.xlsx \
  --payloads data/manifests/qr72_payloads.json \
  --table-reference experiments/results/72_video_tablo_i_tek_cekirdek_dogrudan.xlsx \
  --wechat-models WECHAT_MODELS --checkpoints RUN_DIR --cpu 2 --repetitions 5
python experiments/report_qr_matched_runs.py --checkpoints RUN_DIR --output OUT.xlsx \
  --payloads data/manifests/qr72_payloads.json

python experiments/benchmark_zxing_ablation_anchors.py --dataset DATASET \
  --reference experiments/results/72_video_qr_okuma_sonuclari.xlsx \
  --payloads data/manifests/qr72_payloads.json \
  --decode-reference experiments/results/72_video_zxing_clahe_lime_karsilastirmasi.xlsx \
  --main-manifest RUN_DIR/environment.json \
  --main-report experiments/results/72_video_13_yontem_5_tekrar_ortak_kosu.xlsx \
  --checkpoints ABLATION_DIR --cpu 2 --repetitions 5
python experiments/report_qr_matched_runs.py --anchored-ablation --checkpoints ABLATION_DIR --output OUT.xlsx
```

Statistics, threshold sensitivity and camera speed, directly from the files in this repository:

```bash
python experiments/stats_pairwise_tests.py
python experiments/lime_threshold_sensitivity.py
python experiments/camera_speed_estimate.py --path-cm 90 100
```

Retinex-based enhancer weights (LOL-v1 `our485`/`eval15` folders required):

```bash
python experiments/train_qr_retinex_unet.py --dataset LOL_DIR --output src/models/qr_retinex_unet_lolv1.pt --steps 1000
```

End-to-end (full-frame) timing and Raspberry Pi 5 replication:

```bash
# QR localization (OpenCV QRCodeDetector) + the 13 ROI pipelines, on every frame
taskset -c 2 python experiments/benchmark_qr_end_to_end.py --dataset DATASET \
  --reference experiments/results/72_video_qr_okuma_sonuclari.xlsx \
  --payloads data/manifests/qr72_payloads.json --wechat-models WECHAT_MODELS \
  --output RUN_DIR --localizer detect --cpu 2          # or --localizer full --methods 0,3,6,9
# Frame-by-frame agreement of another machine's ROI-level run with the published records
python experiments/compare_frame_records.py --new PI_RUN_DIR \
  --reference experiments/results/72_video_13_yontem_5_tekrar_kare_kayitlari.zip --output OUT_DIR
```

`pi/setup_pi.sh` and `pi/run_pi.sh` install and run all of this on a Raspberry Pi 5; `pi/KONTROL_LISTESI.md` is the step-by-step checklist (in Turkish). The Raspberry Pi 5 results reported in the manuscript are in `experiments/results/raspberry_pi5/`.

Print-degradation breakdown (Fig. 4), read continuity (Table 5) and the paired video-blocked bootstrap of the continuity gains, all from the stored frame records:

```bash
python experiments/analysis_degradation_continuity.py \
  --main experiments/results/72_video_13_yontem_5_tekrar_kare_kayitlari.zip \
  --ablation experiments/results/72_video_zxing_ablasyon_capa_5_tekrar_kare_kayitlari.zip \
  --output experiments/results/degradation_continuity
```

## Citation

If you use the videos, annotations or code, please cite the article and the archived dataset:

> A. Coşgun Şamakon and M. Yıldız, *QR code reading under print degradation and variable illumination: videos, annotations, code and results* (v1.0), Zenodo, 2026. https://doi.org/10.5281/zenodo.25103979

## License

Code: MIT License (`LICENSE`). Videos, annotations and result files: Creative Commons Attribution 4.0 International (`LICENSE-DATA.md`).

## Scope of the timing results

All times are thread processor times (`thread_time_ns()`) of one process pinned to one core; wall-clock times were recorded as well.

- **Region level (laptop, five repetitions; Raspberry Pi 5, one repetition):** preprocessing and decoding of ROIs extracted in advance from the reference annotations. Video reading and ROI extraction are not timed.
- **End to end, two-stage (Raspberry Pi 5, Ubuntu 24.04 LTS):** OpenCV QR localization on each frame plus the region pipelines of every ROI in that frame. ROI cropping, inter-frame track assignment and bookkeeping are not timed. Reads are assigned to the fully visible reference print that contains the centre of the tracked ROI.
- **End to end, full frame (Raspberry Pi 5):** each decoder searches the whole frame. Reads are assigned to the reference print that contains the centre of the decoded quadrilateral, or to the only fully visible print when no position is returned.
- Video decoding is timed separately and is not part of the frame times. Camera acquisition and power were not measured.
