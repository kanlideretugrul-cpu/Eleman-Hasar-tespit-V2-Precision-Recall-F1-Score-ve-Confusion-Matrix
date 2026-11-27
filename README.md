# CE491 Damage AI V3

V2 model ve inference.py aynen korunmuştur. V3 arayüz, yeniden analiz ve toplu performans ölçümü ekler. Araştırma prototipi; bina güvenliği veya resmi hasar derecelendirmesi için kullanılamaz. CNN ön işleme eğitimle henüz doğrulanmamıştır. Model yeniden eğitilmemiştir.

## GitHub / Streamlit güncelleme

ZIP'i açın. Mevcut GitHub deposunda app.py, requirements.txt ve README.md dosyalarının üzerine yazın, evaluation.py dosyasını ekleyin. inference.py ve joblib dosyası V2 ile aynıdır, tekrar yüklemek gerekmez. Tüm dosyalar app.py ile aynı dizinde olmalı; klasör adında boşluk kullanmayın. Streamlit main file path mevcut app.py, Python 3.11. Commit sonrası gerekirse Manage app > Reboot app. openpyxl eklendiği için bağımlılıklar yeniden kurulabilir.

## Tekil analiz

Yeni fotoğraf / analizi temizle butonu dosya yükleyiciyi ve önceki sonucu sıfırlar. Dosya değiştirmek veya silmek de sonucu ve önceki çatlak/mühendis girdilerini sıfırlar. Fotoğrafı yükleyip analiz et butonuna basın. Genişlik/mühendis girdisi değişirse tekrar analiz edin. Tarayıcı yenilemesi gerekmez.

## Toplu performans testi

1. Model performans testi ekranına geçin.
2. Birden çok JPG/JPEG/PNG/WEBP veya ZIP yükleyin. Aynı adlı fotoğraflar kabul edilmez; ZIP klasör içeriği açılmadan okunur. 500 fotoğraf, 15 MB/fotoğraf, 300 MB toplam sınırı. Streamlit'in tek yükleme sınırı ayrıca geçerlidir.
3. Excel (.xlsx) veya CSV yükleyin. İlk satır başlıklardır. Şablon uygulamadan indirilebilir. Photo_ID ve Actual_Class zorunlu; Crack_Width_mm ve Structural_Crack_Confirmed opsiyonel. Örnek:

```csv
Photo_ID,Actual_Class,Crack_Width_mm,Structural_Crack_Confirmed
Foto (1764).jpg,C,6,yes
Foto (1765).jpg,D,,no
Foto (1766).jpg,A,0.3,yes
```

Gerçek sınıf O/A/B/C/D/Sıva çatlağı. Genişlik bilinmiyorsa boş. Structural_Crack_Confirmed yalnız gerçekten ölçülmüş ve mühendisçe doğrulanmış taşıyıcı beton çatlağı için yes/evet; boş veya sütun eksikse filtre kapalı. Gerçek sınıfa bakarak genişlik ya da doğrulama türetmeyin. D elle doğrulama özelliği toplu testte kullanılmaz. Eğitim/validasyon/filtre ayarlama için kullanılmamış, mümkünse farklı bina/elemanlardan test fotoğrafları seçin. Bağımsızlık kutusu kullanıcı beyanıdır.
4. Toplu testi başlat. Üç yöntem aynı özellik vektörlerinden hesaplanır. Eksik/işlenemeyen fotoğraflar hata olarak ayrı raporlanır; Accuracy ortak işlenen fotoğrafların oranıdır. V1 kararsız sonuçları yanlış sayılır; Coverage kararsız olmayan tahmin oranıdır. Macro F1 ve Balanced Accuracy gerçek örneği bulunan sınıflar üzerinden hesaplanır; tüm altı sınıfı içeren test tercih edilir.
5. Excel sonuç raporunu indir. Fotoğraf bazlı tahminler, metrikler, üç karışıklık matrisi, test notları bulunur. Büyük setlerde küçük gruplar kullanmak sunucu zaman/bellek sınırları açısından daha uygun olabilir.

## Kontrol sınırı

Python sözdizimi, etiket okuma, gerçek joblib ile yapay özellik vektörlerinden V1/V2 adayları, metrikler ve Excel çıktısı yerel olarak test edilmiştir (TensorFlow/Streamlit çalışma zamanı bu ortamda yoktur). Gerçek fotoğraf uçtan uca ve Streamlit tarayıcı testi henüz yapılmamıştır. V3 tek başına doğruluk artışı iddia etmez.
