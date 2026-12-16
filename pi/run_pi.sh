#!/usr/bin/env bash
# Raspberry Pi 5 ölçümleri. tmux içinde çalıştırın (SSH koparsa ölçüm durmasın):
#   tmux new -s qr      ->  bash pi/run_pi.sh all      ->  Ctrl-b d (ayrıl),  tmux attach -t qr (geri dön)
# Aşamalar:
#   roi    Tablo 1'in ROI düzeyindeki deneyi, 13 yapılandırma, 1 tekrar (+ rapor + dizüstüyle kare kare karşılaştırma)
#   e2e    Uçtan uca: OpenCV lokalizasyonu + 13 yapılandırma, tam video
#   full   Uçtan uca, lokalizasyonsuz: 4 kod çözücü tüm kareyi kendisi tarar
#   all    roi, e2e, full sırayla
# Yarıda kalırsa aynı komutu yeniden verin: biten videolar atlanır.
set -euo pipefail

STAGE="${1:-all}"
WORK="${WORK:-$HOME/qr-pi}"
CPU="${CPU:-2}"
cd "$WORK/repo"
# shellcheck disable=SC1091
source .venv/bin/activate
RUNS="$WORK/runs"
OUT="$WORK/results_pi"
mkdir -p "$RUNS" "$OUT"
COMMON=(--dataset "$WORK/DATASET" --payloads data/manifests/qr72_payloads.json)

echo "CPU frekans yöneticisi: performance"
echo performance | sudo tee /sys/devices/system/cpu/cpufreq/policy*/scaling_governor >/dev/null
cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor

# Sıcaklık, saat hızı ve kısma (throttling) kaydı: 30 s'de bir
THERMAL="$RUNS/thermal_$(date +%Y%m%d_%H%M%S).csv"
echo "zaman,sicaklik_C,arm_hz,throttled" > "$THERMAL"
(
  while true; do
    t=$(vcgencmd measure_temp | grep -o '[0-9.]*')
    f=$(vcgencmd measure_clock arm | cut -d= -f2)
    s=$(vcgencmd get_throttled | cut -d= -f2)
    echo "$(date +%F_%T),$t,$f,$s" >> "$THERMAL"
    sleep 30
  done
) &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null || true' EXIT

run_roi() {
  echo "=== ROI düzeyi, 13 yapılandırma, 1 tekrar ($(date))"
  taskset -c "$CPU" python experiments/benchmark_qr_matched_runs.py "${COMMON[@]}" \
    --reference experiments/results/72_video_qr_okuma_sonuclari.xlsx \
    --table-reference experiments/results/72_video_tablo_i_tek_cekirdek_dogrudan.xlsx \
    --wechat-models models/wechat --checkpoints "$RUNS/pi_roi" --cpu "$CPU" --repetitions 1 \
    2>&1 | tee -a "$RUNS/pi_roi.log"
  python experiments/report_qr_matched_runs.py --checkpoints "$RUNS/pi_roi" \
    --output "$OUT/pi_roi_1_tekrar.xlsx" --payloads data/manifests/qr72_payloads.json
  python experiments/compare_frame_records.py --new "$RUNS/pi_roi" \
    --reference experiments/results/72_video_13_yontem_5_tekrar_kare_kayitlari.zip \
    --output "$OUT/pi_vs_dizustu" 2>&1 | tee "$OUT/pi_vs_dizustu.txt"
}

run_e2e() {
  echo "=== Uçtan uca, OpenCV lokalizasyonu, 13 yapılandırma ($(date))"
  taskset -c "$CPU" python experiments/benchmark_qr_end_to_end.py "${COMMON[@]}" \
    --reference experiments/results/72_video_qr_okuma_sonuclari.xlsx \
    --wechat-models models/wechat --output "$RUNS/pi_e2e_detect" --localizer detect --cpu "$CPU" \
    2>&1 | tee -a "$RUNS/pi_e2e_detect.log"
  cp "$RUNS/pi_e2e_detect/summary.csv" "$OUT/pi_e2e_detect_summary.csv"
}

run_full() {
  echo "=== Uçtan uca, tam kare, 4 kod çözücü ($(date))"
  taskset -c "$CPU" python experiments/benchmark_qr_end_to_end.py "${COMMON[@]}" \
    --reference experiments/results/72_video_qr_okuma_sonuclari.xlsx \
    --wechat-models models/wechat --output "$RUNS/pi_e2e_full" --localizer full --methods 0,3,6,9 \
    --cpu "$CPU" 2>&1 | tee -a "$RUNS/pi_e2e_full.log"
  cp "$RUNS/pi_e2e_full/summary.csv" "$OUT/pi_e2e_full_summary.csv"
}

case "$STAGE" in
  roi) run_roi ;;
  e2e) run_e2e ;;
  full) run_full ;;
  all) run_roi; run_e2e; run_full ;;
  *) echo "Aşama: roi | e2e | full | all"; exit 1 ;;
esac

cp "$THERMAL" "$OUT/"
python - "$THERMAL" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
temps = [float(r["sicaklik_C"]) for r in rows if r["sicaklik_C"]]
flags = {r["throttled"] for r in rows}
print(f"Sıcaklık: en yüksek {max(temps):.1f} °C, ortalama {sum(temps)/len(temps):.1f} °C ({len(rows)} ölçüm)")
print("Kısma bayrakları:", ", ".join(sorted(flags)),
      "-> SORUN YOK" if flags <= {"0x0"} else "-> UYARI: kısma veya düşük voltaj oldu; süreler etkilenmiş olabilir")
PY
echo "Bitti ($(date)). Sonuçlar: $OUT"
