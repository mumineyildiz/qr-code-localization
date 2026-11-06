# QR Code Localization — QR Kod ile Konum Belirleme

**TÜBİTAK 2209-A öğrenci araştırma projesi (2023–2024)**  
**Yürütücü:** Arzu Coşgun  
**Danışman:** Arş. Gör. Dr. Mümine Yıldız  
**Kurum:** Necmettin Erbakan Üniversitesi  
**Proje dönemi:** 29.09.2023–29.12.2024

## Proje özeti
Bu çalışmada hastane, okul ve kütüphane gibi iç mekânlarda, yerleştirilmiş QR kodlardan **konum belirleme ve hedefe yönelik yönlendirme** gerçekleştirilmesi araştırılmıştır. QR kodlar, bir kat planı üzerine konumlandırılmış noktaların koordinat bilgisini taşır. Raspberry Pi kamera ile okunan QR kodlar yardımıyla kullanıcının konumunu saptama ve hedefe doğru adım adım yol gösterme amaçlanır.

**Kaynak sonuç raporunda bildirilen çalışmalar:** QR kod üretimi ve kamera ile okunması; gri tonlama, Gaussian/median bulanıklaştırma, eşikleme ve köşe tespiti; pyzbar ve Aiphile ile tespit/çözümleme; optik akış ve ROI kullanımı; QR kod merkezi ve görüntü merkezi üzerinden yön çizimi; hastane kat planına yerleştirilmiş QR noktalarıyla hedefe yönlendirme.

Bu depo, **mevcut projenin teknik dokümantasyonu için hazırlanmış bir iskelet** sunar. Kaynak rapordaki asıl Python dosyaları, fotoğraflar, kat planları ve deney ölçümleri bu pakette bulunmaz; aktarılmadan önce izinleri ve içerikleri doğrulanmalıdır. `src/` altındaki örnek kodlar özgün proje kodu değildir.

## Sistem akışı

```text
Konum bilgisi içeren QR işaretçiler + kat planı
                    ↓
       Raspberry Pi + Pi Camera
                    ↓
  Görüntü ön işleme ve QR kod tespiti
                    ↓
  QR içeriğinden (x,y) konum okuma
                    ↓
 QR merkezi / kamera merkezi ve yönelim
                    ↓
    Hedefe yönelik rota ve yön oku
```

## Kullanılan teknolojiler (sonuç raporuna göre)
Python, Raspberry Pi, Pi Kamera, OpenCV (`cv2`), `qrcode`, `numpy`, `pyzbar`, `imutils`, Aiphile; ayrıca optik akış ve ROI yaklaşımları. Raporda Raspberry Pi üzerinde Ubuntu 18.04 kurulduğu belirtilmiştir. Bu tarihsel ortam güncel kurulum önerisi değildir.

## Bulguların kapsamı
Sonuç raporu, QR işaretçilerin okunup kat planında hedefe yönlendirme için kullanıldığını bildirmektedir. Bu iskelet **nicel konum hata oranı, QR okuma yüzdesi veya rota süresi gibi doğrulanmamış başarı değerleri iddia etmez**. Ayrıntılı yöntem için `docs/methodology.md`, doğrulama ihtiyaçları için `experiments/README.md` dosyasına bakın.

## Dosyalar
- `docs/`: kaynak tabanlı proje özeti, yöntem, kaynak envanteri
- `src/`: özgün kodlar buraya aktarılacak; ayrıca **yeni, örnek** QR kod tarama betiği
- `experiments/`: test protokolü ve boş sonuç şablonu
- `data/`: yalnızca izinli anonim/temsili harita ve QR veri örnekleri
- `reports/`: özgün 2209-A belgeleri için aktarım yönergesi
- `figures/`: erişim izni verilen proje görüntüleri

## Çalıştırılabilir örnek
`src/qr_reader_demo.py` yalnızca **yeni hazırlanmış basit bir başlangıç örneğidir**; kaynak projede kullanılmış özgün algoritma değildir.

```bash
python3 -m pip install -r requirements-demo.txt
python3 src/qr_reader_demo.py --camera 0
```

Kamera erişimi ve OpenCV kurulumu sisteminize bağlıdır. Gerçek proje kodları getirildiğinde bunların bağımlılıkları ayrıca belgelenmelidir.

## Veri ve paylaşım notu
Kaynak raporda Konya Meram Devlet Hastanesi kat planının kullanıldığı belirtiliyor. Kat planının paylaşımı için izin ve güvenlik değerlendirmesi yapılmadan **özgün planı veya kurum içi konum bilgilerini kamuya açık depoya eklemeyin**.

## Kaynak belgeler
- `2209_proje.docx` — TÜBİTAK 2209-A araştırma önerisi (2023 yılı 1. dönem)
- `QR_Kod_ile_Konum_Belirleme.pdf` — araştırma önerisi PDF
- `2209_rapor (1).docx` — proje sonuç raporu

Bu belgeler başlangıç paketinin hazırlanmasında incelenmiştir; ham dosyalar otomatik olarak yayımlanmamıştır.
