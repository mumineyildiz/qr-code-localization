# QR Code Reading Reliability for Indoor Assistive Navigation

**Research focus:** reliable QR payload decoding from moving-camera sequences. Hospital wayfinding is the intended application context, not a clinically validated navigation result.

**Project:** QR Code Localization — QR Kod ile Konum Belirleme  
**Student researcher:** Arzu Coşgun  
**Advisor:** Arş. Gör. Dr. Mümine Yıldız  
**Institution:** Necmettin Erbakan University

## Research question
Can a confidence-controlled combination of QR-region tracking, perspective rectification and adaptive preprocessing improve correct payload decoding during a marker passage, at an acceptable computational cost?

This is a research hypothesis. Comparative improvement has **not yet been demonstrated**. The original scripts are archived unchanged; the proposed pipeline is not implemented by this update.

## Repository contents
| Location | Contents |
|---|---|
| `src/legacy/` | Original uploaded Python files, including the third-party AiPhile helper |
| `src/qr_reader_demo.py` | Previously added independent demo; not the original algorithm |
| `reports/2242/` | Selected original QR-HYS reports and working notes |
| `reports/2209/` | Original TÜBİTAK 2209-A proposal PDF |
| `figures/2242/` | Historical project figures, including a QR marker and prototype app screenshot |
| `data/raw/2242/` | Seven historical videos: floor-camera, QR-reader screen recordings and external robot demonstrations |
| `data/manifests/2242_assets.json` | Original archive paths, sizes and SHA-256 checksums |
| `docs/research_scope.md` | Scope, hypothesis and permissible claims |
| `docs/code_review.md` | Known issues in the historical code |
| `experiments/` | Proposed evaluation protocol and empty annotation templates |

## Historical context
The TÜBİTAK 2242 QR-HYS work describes hospital assistance using floor QR markers, a mobile application and a proposed wheelchair architecture. The related 2209-A project investigates QR-based indoor localization. Historical records include a small robot prototype and QR reading demonstrations. These do not establish full-size autonomous wheelchair performance or accessibility outcomes with users.

## Code and environment
Historical code only:

```bash
python3 -m venv .venv
source .venv/bin/activate
sudo apt-get install libzbar0
python -m pip install -r requirements-legacy.txt
python src/legacy/qr_kod_asil_okuma.py
```

The script opens camera 0 and GUI windows. Known runtime and tracking defects are documented in `docs/code_review.md`; this is an archival invocation, not a validated benchmark. Press `q` to quit. Original scripts require a desktop/camera; do not use them to control a wheelchair.

The separate demo uses `requirements-demo.txt`. No tested historical dependency lockfile was supplied.

## Evaluation status
No benchmark results are claimed. Track predictions and cached identities must never be counted as fresh decoded payloads. Use independently labelled marker passages and compare identical frames across methods. See `experiments/README.md`.

## Source provenance and rights
Source files are preserved with checksums. Unrelated projects, team contact sheets, incomplete downloads, third-party reference PDFs and obvious duplicate video containers were excluded. Historical reports may contain third-party figures and draft claims. Their inclusion in this private research repository does not grant redistribution rights. See `LICENSE-NOTE.md` and `docs/source_manifest.md`.
