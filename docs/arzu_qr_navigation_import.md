# Arzu QR code navigation dosyaları

[Dosya envanteri](../data/manifests/arzu_qr_navigation_files.json), yüklenen ZIP'teki 232 dosyanın özgün adını, GitHub'daki yolunu, boyutunu ve SHA-256 değerini içerir.

| Klasör | İçerik |
|---|---|
| [src](../src) | Güncel QR okuma kodları, model ağırlığı ve özgün Python dosyaları |
| [experiments](../experiments) | Karşılaştırma betikleri ve deney sonuçları |
| [reports](../reports) | TÜBİTAK 2209-A ve 2242 raporları, proje taslakları ve belgeler |
| [figures/2242](../figures/2242) | 2242 rapor ve sunum görselleri |
| [data/raw/2242](../data/raw/2242) | 2242 video kayıtları |
| [manuscript](../manuscript) | Makale taslakları ve şekilleri |
| [references](../references) | Literatür dosyaları, bibliyografya ve dışa aktarılan kayıtlar |
| [archive](../archive) | 2024 klasörü, geçici dosyalar ve Python önbelleği |

## Büyük dosyaları açma

Envanterde `parts` alanı bulunan altı dosyanın özgün baytları, ilgili klasörde dosya adıyla eşleşen `.parts/` dizininde saklanır. Depoyu bilgisayarınıza klonladıktan veya GitHub ZIP'ini açtıktan sonra aşağıdaki komutu depo kökünde çalıştırın.

```bash
python3 scripts/restore_large_import_files.py
```

Betik her dosyayı envanterde belirtilen konumda oluşturur ve özgün boyut ile SHA-256 değerini doğrular. Yalnızca bir dosyayı açmak için yolunu komuta ekleyin.

```bash
python3 scripts/restore_large_import_files.py "data/raw/2242/Medya1.mp4"
```
