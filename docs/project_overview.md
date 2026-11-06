# Proje kimliği ve amaç

**Başlık:** QR Kod ile Konum Belirleme  
**Program:** TÜBİTAK 2209-A  
**Yürütücü:** Arzu Coşgun  
**Danışman:** Arş. Gör. Dr. Mümine Yıldız  
**Tarih:** 29.09.2023–29.12.2024

## Araştırma motivasyonu
Büyük iç mekânlarda GPS sınırlıdır. Projede belirlenmiş konumlarda, özellikle zeminde yerleştirilen QR kodların ucuz ve uygulanabilir bir konum belirleme/yönlendirme altyapısı olarak kullanılmasına odaklanılmıştır.

## Hedefler (araştırma önerisinden)
1. İlgili yapının kat planını ve QR kod konumlarını belirlemek.
2. QR kodlara konum bilgisi yazmak ve Raspberry Pi kamera ile okumak.
3. Görüntü gürültüsü, bulanıklığı ve kötü okuma koşulları için görüntü iyileştirme uygulamak.
4. Mevcut konumu ve yönü kat planıyla ilişkilendirmek.
5. Hedef noktaya yönlendirme sağlamak.

## Sonuç raporunda bildirilen gerçekleşmeler
Python ile QR kod üretimi ve okuma; Pi kamera ve OpenCV tabanlı iyileştirme; QR köşelerinin saptanması, ROI ve optik akış; koordinat ve yön okları; bir hastane kat planındaki QR işaretçilerle hedef yönlendirme.

## Sınırlar
Rapor, ölçülmüş hata istatistiklerini burada kullanmak için yeterince açık ve standartlaştırılmış bir dataset sunmuyor. Bu nedenle sayısal doğruluk/başarı yüzdesi bu depoda yer almaz. Gerçek uygulama kodları ve kat planının paylaşım izni ayrıca doğrulanmalıdır.
