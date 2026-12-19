#!/usr/bin/env bash
# Raspberry Pi 5 (8 GB; 64-bit Raspberry Pi OS veya Ubuntu 24.04) kurulumu:
# depo + Python 3.11 ortamı + kütüphaneler + WeChat modelleri + DATASET klasörü + kısa deneme.
# Kullanım:  bash setup_pi.sh            (varsayılan klasör: ~/qr-pi)
# Ayarlar (isteğe bağlı ortam değişkenleri):
#   WORK=~/qr-pi  REPO_URL=...  BRANCH=main  OPENCV_SPEC=opencv-contrib-python==5.1.0.95
set -euo pipefail

WORK="${WORK:-$HOME/qr-pi}"
REPO_URL="${REPO_URL:-https://github.com/mumineyildiz/qr-code-localization.git}"
BRANCH="${BRANCH:-main}"
OPENCV_SPEC="${OPENCV_SPEC:-opencv-contrib-python==5.1.0.95}"
HF="https://huggingface.co/opencv/opencv_contribution/resolve/main/wechat_qr"

say() { printf '\n=== %s\n' "$*"; }

say "1/8 Donanım ve işletim sistemi"
[ "$(uname -m)" = "aarch64" ] || { echo "HATA: 64-bit işletim sistemi (aarch64) gerekli."; exit 1; }
tr -d '\0' < /proc/device-tree/model; echo
grep -q "Raspberry Pi 5" /proc/device-tree/model || echo "UYARI: Bu bir Raspberry Pi 5 değil."
free -h | head -2

say "2/8 Sistem paketleri (zbar, git, tmux)"
sudo apt-get update
sudo apt-get install -y git curl unzip tmux
sudo apt-get install -y libzbar0 || sudo apt-get install -y libzbar0t64

say "3/8 uv ve Python 3.11 (işletim sisteminin Python sürümünden bağımsız)"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

say "4/8 Depo"
mkdir -p "$WORK"
cd "$WORK"
if [ ! -d repo ]; then
  git clone --branch "$BRANCH" "$REPO_URL" repo
fi
cd repo
git log --oneline -1

say "5/8 Python ortamı ve kütüphaneler (yalnız hazır paketler; derleme yok)"
uv venv --python 3.11 .venv
# shellcheck disable=SC1091
source .venv/bin/activate
grep -v '^opencv-contrib-python' requirements.txt > "$WORK/requirements_pi.txt"
uv pip install --only-binary :all: -r "$WORK/requirements_pi.txt"
if ! uv pip install --only-binary :all: "$OPENCV_SPEC"; then
  echo
  echo "HATA: $OPENCV_SPEC için ARM (aarch64) hazır paketi bulunamadı."
  echo "Dizüstünde kullanılan sürüm 5.1.0. Farklı bir sürüm makalede belirtilmesi gereken bir değişikliktir."
  echo "Mevcut sürümleri görmek için:  uv pip install 'opencv-contrib-python==9999' 2>&1 | tail -3"
  echo "Karar verdikten sonra örneğin:  OPENCV_SPEC=opencv-contrib-python==5.0.0.93 bash setup_pi.sh"
  exit 1
fi

say "6/8 WeChatQRCode modelleri ve SHA-256 kontrolü"
mkdir -p models/wechat
for f in detect_2026april.onnx sr_2026april.onnx; do
  [ -s "models/wechat/$f" ] || curl -L --fail -o "models/wechat/$f" "$HF/$f"
done
python - <<'PY'
import hashlib, json, pathlib, zipfile
env = json.loads(zipfile.ZipFile("experiments/results/72_video_13_yontem_5_tekrar_kare_kayitlari.zip").read("environment.json"))
want = {pathlib.PurePosixPath(k).name: v for k, v in env["sha256"].items()}
ok = True
for name in ("detect_2026april.onnx", "sr_2026april.onnx", "qr_retinex_unet_lolv1.pt"):
    path = pathlib.Path("models/wechat" if name.endswith(".onnx") else "src/models") / name
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    same = got == want[name]
    ok &= same
    print(f"{name}: {'AYNI' if same else 'FARKLI'} ({got[:12]} / dizüstü {want[name][:12]})")
if not ok:
    raise SystemExit("HATA: Model dosyaları dizüstündekilerle aynı değil; ölçüme başlamayın.")
PY

say "7/8 DATASET klasörü (README'deki düzen)"
if [ ! -d "$WORK/DATASET/videos" ]; then
  mkdir -p "$WORK/DATASET/videos"
  python -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
    data/annotations/qr72_reference_annotations.zip "$WORK/DATASET"
  python - "$WORK/DATASET" "$PWD/data/videos" <<'PY'
import json, os, sys
dataset, videos = sys.argv[1:]
names = json.load(open(os.path.join(dataset, "files.json"), encoding="utf-8"))
for i, name in enumerate(names):
    os.symlink(os.path.join(videos, name), os.path.join(dataset, "videos", f"{i:02d}.mp4"))
print(len(names), "video bağlandı")
PY
fi

say "8/8 Sürümler ve kısa deneme (1 video, ZXing-C++ ve AdaptLIME-QR, tam kare)"
python - <<'PY'
import platform, cv2, numpy, torch, zxingcpp
from importlib.metadata import version
from pyzbar import pyzbar
print("Python", platform.python_version(), "| OpenCV", cv2.__version__, "| wechat:", hasattr(cv2, "wechat_qrcode"),
      "| numpy", numpy.__version__, "| torch", torch.__version__, "| zxing-cpp", version("zxing-cpp"),
      "| pyzbar", version("pyzbar"))
assert hasattr(cv2, "wechat_qrcode"), "OpenCV contrib (wechat_qrcode) yok"
PY
rm -rf "$WORK/runs/smoke"
taskset -c 2 python experiments/benchmark_qr_end_to_end.py --dataset "$WORK/DATASET" \
  --reference experiments/results/72_video_qr_okuma_sonuclari.xlsx \
  --payloads data/manifests/qr72_payloads.json --wechat-models models/wechat \
  --output "$WORK/runs/smoke" --methods 6,12 --cpu 2 --limit 1
vcgencmd measure_temp || true

say "Kurulum tamam. Sonraki adım:  bash pi/run_pi.sh all   (tmux içinde)"
