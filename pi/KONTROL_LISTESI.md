# Raspberry Pi 5 ölçümleri: kontrol listesi

Amaç: makaledeki ölçümleri Raspberry Pi 5 (8 GB) üzerinde tekrarlamak ve uçtan uca (tam kare) süreleri eklemek.
Yeni video çekilmeyecek; aynı 72 video kullanılacak.

Plan: **tek tekrar, 13 yapılandırmanın tümü.** Dizüstünde beş tekrar arasındaki CPU farkı %5 civarındaydı ve
okuma sonuçları tekrardan tekrara değişmedi. Bu yüzden Pi'de tek tekrar yeterli.

Üç ölçüm yapılacak:

| Aşama | Ne ölçülür | Makaledeki yeri |
|---|---|---|
| `roi` | Tablo 1'in aynısı: hazır ROI'ler, 13 yapılandırma | Tablo 1'e "Pi 5" sütunları |
| `e2e` | Uçtan uca: OpenCV ile QR bulma + ROI + 13 yapılandırma | Yeni tablo: kare süresi, FPS, 33,3 ms'ye uyum |
| `full` | Uçtan uca, bulma adımı yok: 4 kod çözücü tüm kareyi tarar | Aynı tabloya 4 satır |

`e2e` ve `full` isteğe bağlı olarak dizüstünde de çalıştırılabilir (bölüm F); makaledeki uçtan uca sonuçlar yalnız Pi'den gelir.

---

## A. Donanım hazırlığı

- [ ] Raspberry Pi 5, 8 GB
- [ ] **Resmî 27 W (5 V / 5 A) USB-C güç adaptörü.** Daha zayıf bir adaptör düşük voltaj uyarısı verir ve işlemciyi yavaşlatır; süreler bozulur.
- [ ] **Aktif soğutucu** (resmî Active Cooler) ya da fanlı kasa. Soğutucusuz Pi 5 uzun ölçümde ısınıp yavaşlar.
- [ ] 32 GB veya daha büyük, hızlı bir microSD kart (A2 sınıfı). Depo yaklaşık 1,3 GB.
- [ ] Ethernet kablosu ya da Wi-Fi (kurulumda internet gerekiyor, ölçüm sırasında gerekmiyor).
- [ ] Pi'yi ölçüm boyunca aynı yerde, havalanan bir yüzeyde ve sabit oda sıcaklığında tutun. Oda sıcaklığını not edin.

## B. İşletim sistemi

- [ ] Raspberry Pi Imager ile 64-bit bir işletim sistemi yazın: **Raspberry Pi OS Lite (64-bit)** ya da **Ubuntu 26.04 (64-bit)**. Makaledeki ölçümler Ubuntu 26.04 (Linux 7.0.0-1024-raspi) ile yapıldı. Masaüstü sürümleri de olur ama arka plan yükü daha fazladır.
- [ ] Ubuntu'da `vcgencmd` yoksa: `sudo apt install libraspberrypi-bin`
- [ ] Imager ayarlarında: kullanıcı adı ve parola, Wi-Fi (gerekiyorsa), **SSH açık**.
- [ ] Pi'yi açın ve dizüstünden bağlanın: `ssh kullanici@raspberrypi.local`
- [ ] Sistemi güncelleyin: `sudo apt update && sudo apt full-upgrade -y && sudo reboot`
- [ ] Düşük voltaj kontrolü: `vcgencmd get_throttled` → **`throttled=0x0`** olmalı. Değilse adaptörü değiştirin.

## C. Kurulum (bir kez, yaklaşık 20–40 dakika)

- [ ] Kurulum betiğini Pi'ye alın. Depoda `pi/setup_pi.sh` olarak duruyor; depo henüz kopyalanmadığı için tek dosyayı indirin:
      `curl -LO https://raw.githubusercontent.com/mumineyildiz/qr-code-localization/main/pi/setup_pi.sh`
- [ ] Çalıştırın: `bash setup_pi.sh`. Betik şunları yapar:
  1. 64-bit sistemi ve Pi 5'i doğrular.
  2. zbar, git ve tmux'u kurar.
  3. Python 3.11'i `uv` ile kurar. Bu, işletim sisteminin kendi Python sürümünden bağımsızdır; dizüstüyle aynı ana sürüm olur.
  4. Depoyu `~/qr-pi/repo` altına kopyalar.
  5. `requirements.txt` içindeki sürümleri kurar.
  6. WeChat modellerini indirir ve **SHA-256 değerlerini dizüstündekilerle karşılaştırır.**
  7. `~/qr-pi/DATASET` klasörünü oluşturur.
  8. Tek videoda kısa bir deneme yapar.
- [ ] Çıktıda şunları kontrol edin:
  - [ ] `detect_2026april.onnx: AYNI`, `sr_2026april.onnx: AYNI`, `qr_retinex_unet_lolv1.pt: AYNI`
  - [ ] Sürüm satırı: Python 3.11.x, OpenCV 5.1.0, `wechat: True`, numpy 1.24.4, torch 2.4.1, zxing-cpp 3.2.0.post1, pyzbar 0.1.9
  - [ ] Deneme sonunda `summary.csv` tablosunun yazdırılması
- [ ] **OpenCV hatası verirse** (`5.1.0.95 için ARM hazır paketi bulunamadı`): durun ve bana yazın. Farklı bir OpenCV sürümü makalede belirtilmesi gereken bir değişiklik; birlikte karar verelim.
- [ ] Kurulum çıktısını kaydedin: `bash setup_pi.sh 2>&1 | tee ~/qr-pi/kurulum.log`

## D. Ölçümden hemen önce

- [ ] Pi'de başka bir iş çalışmıyor: `top` ile kontrol edin; %1'in üzerinde CPU kullanan süreç olmamalı.
- [ ] Masaüstü sürümü kullanıyorsanız ekranı ve tarayıcıyı kapatın; en iyisi yalnız SSH ile bağlanmak.
- [ ] Soğutucu dönüyor; `vcgencmd measure_temp` boştayken 40–55 °C arasında.
- [ ] `vcgencmd get_throttled` → `throttled=0x0`
- [ ] Ölçüm CPU 2 numaralı çekirdeğe sabitlenir (dizüstündekiyle aynı numara). Değiştirmeyin.

## E. Ölçüm (Pi)

- [ ] tmux oturumu açın (SSH koparsa ölçüm sürer): `tmux new -s qr`
- [ ] Başlatın: `cd ~/qr-pi/repo && bash pi/run_pi.sh all`
- [ ] Oturumdan ayrılın: `Ctrl-b` sonra `d`. Geri dönmek için: `tmux attach -t qr`
- [ ] İlerlemeyi izleyin: her video bitince `01/72 | ... s | video adı` satırı yazılır.
- [ ] Süre: makaledeki ölçümde sıcaklık kaydı yaklaşık 10 saat tuttu. İlk aşamanın (`roi`) ilk birkaç videosunun süresinden toplamı kestirebilirsiniz.
- [ ] Elektrik kesilir ya da Pi yeniden başlarsa aynı komutu tekrar verin; biten videolar atlanır.
- [ ] Aşamaları ayrı ayrı da çalıştırabilirsiniz: `bash pi/run_pi.sh roi`, sonra `e2e`, sonra `full`.

## F. Ölçüm (dizüstü, yalnız uçtan uca)

Dizüstündeki mevcut ortamda, depo klasöründe (yeni betikleri almak için önce `git pull`):

- [ ] Uçtan uca, OpenCV lokalizasyonu, 13 yapılandırma:
  ```bash
  taskset -c 2 python experiments/benchmark_qr_end_to_end.py --dataset DATASET \
    --reference experiments/results/72_video_qr_okuma_sonuclari.xlsx \
    --payloads data/manifests/qr72_payloads.json --wechat-models WECHAT_MODELS \
    --output runs/laptop_e2e_detect --localizer detect --cpu 2
  ```
- [ ] Uçtan uca, tam kare, 4 kod çözücü: aynı komut, `--output runs/laptop_e2e_full --localizer full --methods 0,3,6,9`
- [ ] Dizüstünde de ölçüm sırasında başka program çalışmasın, adaptör takılı olsun (pilde işlemci yavaşlar).

## G. Ölçüm bitince (Pi)

Betik bitince şunları yazdırır; kontrol edin:

- [ ] `pi_vs_dizustu.txt`: `New outcomes seen in no reference repetition` sayısı **sıfır olmayabilir**. Makaledeki ölçümde 22.801 ROI'nin 1.568'inde (%6,9) en az bir yöntem farklı sonuç verdi; kazanılan ve kaybedilen okumalar dengeliydi. Olası neden, iki platformda video karelerinin çözülmesindeki küçük piksel farkları (doğrulanmadı).
  - Asıl kontrol toplamlar: doğru geçiş sayıları dizüstüyle en fazla ±2, doğru ROI sayıları en fazla %0,3 farklı olmalı (`machine_comparison.csv`).
  - Dizüstünün kendi tekrarları arasında da 1 ROI farklı (OpenCV + CLAHE + LIME, aynı doğru sonuca farklı aşamada ulaşıyor). Karşılaştırma bu yüzden beş dizüstü tekrarının tümüne karşı yapılıyor.
- [ ] `machine_comparison.csv`: her yapılandırma için Pi / dizüstü CPU oranı (makalede 1,36–3,30) ve iki makinenin doğru geçiş / doğru ROI sayıları.
- [ ] Sıcaklık özeti: `Kısma bayrakları: 0x0 -> SORUN YOK`. Uyarı varsa süreler etkilenmiş olabilir; bana yazın.

## H. Bana gönderilecekler

`~/qr-pi/results_pi` klasörünü ve `runs` altındaki üç ölçüm klasörünü sıkıştırıp gönderin:

```bash
cd ~/qr-pi && tar czf pi_sonuclari.tar.gz results_pi runs/pi_roi runs/pi_e2e_detect runs/pi_e2e_full runs/*.log kurulum.log
```

Dizüstünden: `runs/laptop_e2e_detect` ve `runs/laptop_e2e_full` klasörleri.

Dosyayı dizüstüne almak için (dizüstünde): `scp kullanici@raspberrypi.local:qr-pi/pi_sonuclari.tar.gz .`

## Uçtan uca ölçüm hakkında not (makalede yazılacak)

- **Lokalizasyon:** OpenCV `QRCodeDetector`, uzun kenarı 960 piksele küçültülmüş gri karede çalışır. Sahne loşsa ve
  hiçbir şey bulamazsa aynı arama bir kez CLAHE uygulanmış karede tekrarlanır. Bulunan her QR çevresinde, ROI deneyindekiyle
  aynı oranda (QR kenarının 1,28 katı) bir kare kesilir.
- **ROI işlem hattı** makaledeki 13 yapılandırmanın kodudur; değişmedi.
- **Referans işaretlemeler** yalnız puanlamada kullanılır: okunan QR'ın hangi baskıya ait olduğunu bulmak için. ROI'nin yerini ya da boyutunu belirlemez.
- **Kare süresi** = lokalizasyon + o karedeki ROI'lerin işlem süresi. Video çözme ayrı raporlanır, kare süresine eklenmez.
- **Sonuç tablosu** (`summary.csv`) şunları verir: doğru geçiş, doğru okunan kare, ortalama / medyan / P95 / P99 kare süresi,
  CPU'ya göre FPS (1000 / ortalama), 33,3 ms içinde kalan kare yüzdesi ve lokalizasyonun toplam süredeki payı.
