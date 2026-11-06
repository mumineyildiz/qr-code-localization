# Kaynak rapora dayalı yöntem özeti

1. **Kat planı:** Konumlar piksel tabanlı bir 2B matris/harita üzerinde işaretlenmiştir.
2. **QR üretimi:** Python `qrcode` ile `(x, y)` konum verileri taşıyan QR kodlar hazırlanmıştır.
3. **Görüntü toplama:** Raspberry Pi ve Pi Kamera kullanılmıştır.
4. **Ön işleme:** Gri tonlama, `medianBlur`, `GaussianBlur`, eşikleme/ikili görüntüye dönüştürme uygulanmıştır.
5. **Algılama:** `pyzbar` ile QR çözümlenmesi; raporda ayrıca `Aiphile` ve köşe tespiti yer alır.
6. **Takip:** QR işaretçinin köşeleri çevresinde ROI tanımı ve optik akış kullanımı raporlanmıştır.
7. **Yön belirleme:** QR kod merkezi ve kamera görüntü merkezi, QR eksenlerinin dönmesi, sonraki hedefe doğru ok çizimi ele alınmıştır.
8. **Navigasyon:** Konum bilgisi taşıyan QR noktalarını izleyerek hedef QR koda ulaşma ve ekranda varış bilgisini gösterme anlatılmıştır.

Bu özet, kaynakta anlatılan adımları yansıtır; algoritmanın eksiksiz kaynak kodunu veya yeniden üretilebilir gerçek deney koşullarını temsil etmez.

## Aktarım öncesi gerekli bilgiler
- QR payload formatı ve geçerli harita koordinat sistemi
- Gerçek algoritmaya ait Python modülleri ve sürümleri
- Kamera kalibrasyonu, montaj konumu ve dönüşüm bağıntıları
- Kat planı kullanım izni
- Görsellerin izinleri ve anonimleştirilmesi
- Mevcut ölçümler ile tekrar üretme yönergesi
