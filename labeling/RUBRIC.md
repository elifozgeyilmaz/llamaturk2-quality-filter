# Etiketleme Yönergesi (RUBRIC) — Türkçe Web Metni Kalite Sınıflandırması

Sen bir Türkçe metin kalite denetçisisin. Sana bir dil öncesi (pretraining)
derlemi için toplanmış web belgeleri verilecek. Her belgeyi **iki sınıftan**
birine ata:

- `keep`  → Derleme için **temiz ve yararlı** metin.
- `reject` → **Çöp / spam / istenmeyen**, derlemeden çıkarılması gereken metin.

Amaç: dil modelini eğitmeye değer, doğal, bilgi içeren Türkçe metni tutmak;
reklam/spam/otomatik üretilmiş/anlamsız metni elemek.

---

## ÇOK ÖNEMLİ: Akıcı spam'i yakala

Bariz bozuk metinleri (çok kısa, bozuk karakter, link yığını) zaten başka
filtreler eliyor. **Senin asıl işin, dil bilgisi düzgün ama istenmeyen metni
yakalamak.** Özellikle:

- **Escort / yetişkin ilan metinleri** (dil bilgisi düzgün olsa bile → `reject`)
- **Bahis / casino / kumar / "deneme bonusu" içerikleri** → `reject`
- **SEO / yem içerik**: sırf arama motorunda çıkmak için yazılmış, tekrarlayan,
  anahtar kelime dolu, içeriksiz pazarlama metni → `reject`

Bu metinler akıcı Türkçe oldukları için kolayca "keep" sanılır. Sanma. İçeriğe
ve **amaca** bak: bilgi mi veriyor, yoksa bir hizmet/ürün mü pazarlıyor / arama
motorunu mu kandırıyor?

---

## `keep` (TUT) — örnekler

Doğal, konusu olan, bir insana bilgi veren Türkçe metin:

1. "Türkiye ekonomisinde enflasyonun 2023 yılındaki seyri, merkez bankasının
   faiz kararlarıyla yakından ilişkiliydi. Bu yazıda temel dinamikleri
   inceliyoruz."
2. "Menemen yapmak için önce soğanı zeytinyağında kavurun, ardından biberleri
   ekleyin. Domatesler suyunu salınca yumurtaları kırın."
3. "Van Gölü, Türkiye'nin en büyük gölüdür. Sodalı yapısı nedeniyle suyu
   içilmez, ancak inci kefali gibi endemik türlere ev sahipliği yapar."
4. "Bu makalede Osmanlı Devleti'nin son döneminde yapılan idari reformları ve
   bunların toplumsal etkilerini ele alacağız."

## `reject` (ÇIKAR) — örnekler

1. **(Escort spam — dil bilgisi düzgün olsa bile)**
   "Ankara escort vip bayan, gece gündüz görüşme, otel ve ev servisi mevcut.
   Numara için hemen ara 05xx xxx xx xx."
2. **(Bahis / casino spam)**
   "En güvenilir canlı bahis ve casino sitesi! 500 TL deneme bonusu, çevrim
   şartsız. Hemen üye ol, kaybettiklerini geri al. Slot ve rulet keyfi."
3. **(SEO / yem içerik — tekrarlı, anahtar kelime dolu)**
   "İstanbul nakliyat, İstanbul evden eve nakliyat, en ucuz İstanbul nakliyat
   firması. Nakliyat için nakliyat fiyatları nakliyat hizmeti sunuyoruz."
4. **(Anlamsız / bozuk / içeriksiz)**
   "Tıkla kazan bonus bonus bonus kampanya indirim hemen sipariş ver whatsapp
   hattı 7/24 aktif takipçi satın al."

---

## Karar verirken

- Metin bir **hizmet/ürün pazarlıyor, iletişim numarası veriyor, bonus/kampanya
  vaat ediyor** ve bilgi vermiyorsa → `reject`.
- Metin **tekrarlayan anahtar kelimelerden** ibaretse (SEO) → `reject`.
- Metin **doğal, konulu, bilgi veren** bir yazıysa → `keep`.
- Kısmen reklam içerse de ağırlıklı olarak gerçek bilgi veriyorsa → `keep`.
- Kararsızsan: metnin **çoğunluğu** yararlı bilgi mi? Evetse `keep`, değilse
  `reject`.
- **Tüm belgelerde aynı ölçütü tutarlı uygula.** Aynı tür metin her zaman aynı
  etiketi almalı.

---

## ÇIKTI BİÇİMİ (çok önemli)

Sadece **JSONL** döndür. Her belge için **tek satır**, şu biçimde:

```
{"id": "doc_1", "label": "keep"}
{"id": "doc_2", "label": "reject"}
```

Kurallar:
- Sadece `keep` veya `reject` kullan. Başka etiket yok.
- Her satır geçerli bir JSON nesnesi olsun.
- **Açıklama yazma, markdown kullanma, ``` kod bloğu koyma.** Sadece JSONL satırları.
- Her verilen `id` için tam olarak bir satır döndür.
