# 📖 Proje Rehberi — Sıfırdan, En Baştan Anlat

Bu belge, `turkish_quality_filter` projesini **hiç sınıflandırıcı eğitmemiş
birine** anlatmak için yazıldı. Amaç: kodu açıp okuduğunda "burada ne oluyor?"
diye takılmaman. Her kavramı en basit haliyle, gerektiğinde günlük hayattan
örnekle anlatacağım. Acele etme, sırayla oku.

> Okuma sırası önerisi: önce **Bölüm 1–3**'ü oku (büyük resim). Sonra kodu açıp
> her dosyayı okurken **Bölüm 5**'teki ilgili başlığa bak. En sonda **Bölüm 6**
> ile baştan sona nasıl çalıştırıldığını gör.

---

## Bölüm 1 — Bu proje tek cümlede ne yapıyor?

**Bir metnin "korpusa girmeye değer temiz Türkçe" mi yoksa "çöp/spam" mı
olduğuna karar veren küçük bir bekçi.**

Analoji: Bir gece kulübünün kapısındaki güvenlik görevlisini düşün. Herkese tek
tek bakar ve "içeri gir" (keep) ya da "sen giremezsin" (reject) der. Bizim
bekçimiz de her belgeye bakıp `keep` veya `reject` etiketi yapıştırır.

- `keep`  = temiz, işe yarar metin → korpusta kalsın.
- `reject` = çöp / spam / istenmeyen → korpustan atılsın.

### Neden buna ihtiyaç var?

Sen büyük bir Türkçe metin yığını (korpus) topluyorsun ki bir dil modeli
eğitesin. Ama bu yığının içinde bir sürü çöp var. Çöpün **bariz** olanını
(bozuk karakterler, boş sayfalar, link yığınları) zaten **başka basit kurallar**
temizliyor.

Bizim bekçinin asıl görevi daha zor olanı yakalamak: **dil bilgisi düzgün ama
istenmeyen metin.** Örnekler:
- Escort ilanları (cümleleri düzgün ama korpusta istemiyoruz)
- Bahis / casino / "deneme bonusu" reklamları
- SEO çöpü (sırf Google'da çıkmak için yazılmış, anlamsız tekrar dolu metin)

Bunlar akıcı Türkçe oldukları için basit kurallar yakalayamaz. İşte bu yüzden bir
**sınıflandırıcıya** (classifier) ihtiyacımız var.

---

## Bölüm 2 — Temel kavramlar sözlüğü (salağa anlatır gibi)

Kodu okumadan önce şu kelimeleri oturtalım. Takıldıkça buraya dön.

**Sınıflandırıcı (classifier).** Kendisine örnekler gösterilerek "bunu şu
kutuya, bunu bu kutuya koy" diye eğitilen bir program. Biz ona binlerce örnek
gösteriyoruz ("bu keep, bu reject, bu keep..."), o da bir örüntü öğreniyor.
Sonra hiç görmediği yeni bir metni verdiğinde kendi başına "keep/reject" diyor.
Çocuğa bir sürü kedi ve köpek fotoğrafı gösterip sonra yeni bir fotoğrafta
"kedi mi köpek mi?" diye sormak gibi.

**Etiket (label).** Bir belgenin hangi kutuya ait olduğu: `keep` ya da `reject`.
Sınıflandırıcıyı eğitmek için elimizde **etiketli** örnekler olmalı (yani
cevabını bildiğimiz örnekler).

**Eğitim (training).** Sınıflandırıcıya etiketli örnekleri gösterip örüntüyü
öğrenmesini sağlama işi. Sonunda ortaya bir **model** çıkar (öğrenmiş beyin).

**Model.** Eğitim sonucu oluşan dosya (`quality_ft.bin`). İçinde öğrenilmiş her
şey var. Bir kez eğitirsin, sonra milyonlarca belgeyi onunla puanlarsın.

**JSONL.** "JSON Lines" demek. Bir metin dosyası, **her satırı bir JSON
nesnesi** (yani bir sözlük). Örnek bir satır:
```json
{"id": "doc_1", "text": "Türkiye ekonomisi...", "label": "keep"}
```
Neden satır satır? Çünkü milyarlarca belgeyi tek tek, hafızayı doldurmadan
okuyabilirsin — bir satır oku, işle, bırak, sonraki satıra geç.

**Corpus (korpus/derlem).** Elindeki tüm metin yığını. Bizde iki kaynaktan
geliyor: **HPLT** ve **FineWeb** (ikisi de internetten toplanmış Türkçe metin
setleri).

**Shard (parça).** Korpus çok büyük (belki yüzlerce GB). Tek dev dosya işlemek
zor, o yüzden parçalara bölünür: `fineweb_00.parquet`, `fineweb_01.parquet`...
Her parçaya "shard" denir. Bir çuval pirinci küçük torbalara bölmek gibi — her
torbayı ayrı ayrı, hatta aynı anda işleyebilirsin.

**Dosya formatları.** Aynı bilgi farklı ambalajlarda gelebilir:
- `.jsonl` → düz metin, satır satır (kolay).
- `.jsonl.zst` → sıkıştırılmış JSONL (HPLT böyle gelir; açman gerekir).
- `.parquet` → tablo formatı, sıkıştırılmış (FineWeb böyle gelir; özel kütüphane
  ile okunur).
  Kodumuz üçünü de otomatik tanıyıp okuyor, sen düşünmüyorsun.

**fastText.** Facebook'un yaptığı, **hafif ve hızlı** bir metin sınıflandırma
aracı. Neden bunu seçtik? Çünkü:
- Sadece **CPU** ile çalışır (pahalı GPU gerekmez),
- Dakikalar içinde eğitilir,
- İlk deneme için mükemmel.
  (Alternatifi "transformer" olurdu ama o GPU ister, yavaş ve şu an gereksiz.)

**Karakter n-gram.** Türkçe için EN önemli ayar. Türkçe **sondan eklemeli**:
ev, ev**de**, ev**ler**, ev**lerimizden**... Bunlar aslında aynı kökten. Eğer
model sadece TAM kelimelere bakarsa, bu dördünü **alakasız** dört kelime sanır.
Karakter n-gram'ı açınca model kelimeyi küçük parçalara böler (ev, evd, vde...)
ve ortak parçaları görüp "bunlar akraba" diye anlar. Böylece Türkçenin ek
yapısını kavrar. Ayarı `configs/train.yaml` içinde: `minn: 3, maxn: 6`.

**Train / Valid (eğitim / doğrulama) ayrımı.** Elindeki etiketli veriyi ikiye
bölersin:
- **Train (%90):** modeli bununla eğitirsin.
- **Valid (%10):** modele **göstermediğin** kısım. Sonra modeli bununla sınarsın.
  Neden? Çünkü modelin ezberlediği örneklerde başarılı olması hüner değil.
  Marifet, **hiç görmediği** metinlerde başarılı olması. Sınavdan önce soruları
  görmeyen öğrenci gibi — gerçek başarı orada ölçülür.

**Precision ve Recall (kesinlik ve duyarlılık).** İki farklı "ne kadar iyi?"
ölçüsü. Şöyle düşün, model "keep" dediğinde ve "reject" dediğinde iki tür hata
yapabilir:
- **keep-precision** = "keep dediklerimin ne kadarı GERÇEKTEN temizdi?" →
  Korpusun **temizliği**. Düşükse, çöp korpusa sızıyor demektir. Yüksek olsun
  isteriz.
- **reject-recall** = "gerçekten çöp olanların ne kadarını YAKALADIM?" → Ne kadar
  spam durdurduğun. Özellikle *spam alt kümesinde* bu sayı, akıcı spam'i ne kadar
  yakaladığını gösterir. Projenin bütün amacı bu.

  Denge var: çok sıkı davranırsan daha çok spam yakalarsın (recall ↑) ama iyi
  metinleri de atmaya başlarsın (precision ↓). Bu dengeyi **eşik** ile ayarlarsın.

**Eşik (threshold).** Model her belgeye "keep olma olasılığı" (`p_keep`, 0 ile 1
arası) verir. Biz de deriz ki: "p_keep 0.5'ten büyükse keep." İşte bu 0.5 eşik.
Yükseltirsen (0.8) daha seçici olur (az ama temiz tutar). Düşürürsen daha
hoşgörülü olur. Bunu değiştirmek için **modeli yeniden eğitmene gerek yok.**

**SLURM.** TRUBA gibi kümelerde işleri sıraya koyan sistem. "Şu işi şu kadar
CPU, şu kadar bellek, şu kadar süreyle çalıştır" dersin, o da uygun bir bilgisayar
bulup çalıştırır. **Array job** = aynı işi bir sürü parça üzerinde aynı anda
çalıştırma (her shard'a bir görev).

**LLM etiketleme (Gemini).** Elimizde etiketli veri **yok**. Binlerce belgeyi
elle etiketlemek yerine, güçlü bir yapay zekâya (Gemini) "sen etiketle" diyoruz.
Ona net bir yönerge (RUBRIC) veriyoruz, o da her belgeye keep/reject diyor. Sonra
bu etiketlerle kendi küçük hızlı modelimizi (fastText) eğitiyoruz. Yani: **büyük
akıllı model öğretmen, bizim fastText öğrenci.**

---

## Bölüm 3 — Büyük resim: baştan sona akış

Projenin tamamı şu 6 adımdan ibaret. Her kutunun yanında o işi yapan dosya var.

```
   HAM KORPUS (HPLT + FineWeb, milyonlarca belge, etiketsiz)
          │
          │  1) Rastgele ama akıllı bir örnek seç (spam'i bilerek çok al)
          ▼
   ~1500 belgelik örnek  ............... labeling/sample_for_labeling.py
          │
          │  2) Gemini'ye gönder, o etiketlesin
          ▼
   {"id","label"} etiketleri  .......... labeling/label_with_gemini.py
          │
          │  3) Etiketleri metinlerle birleştir
          ▼
   data/labeled.jsonl  ................. labeling/merge_labels.py
   {"id","text","label"}
          │
          │  4) fastText'in anladığı formata çevir + train/valid böl
          ▼
   train.txt / valid.txt  ............. src/prepare_fasttext.py
          │
          │  5) Eğit, sonra sına
          ▼
   model + metrikler  ................. src/train.py, src/evaluate.py
          │
          │  6) Tüm korpusu bu modelle puanla (paralel, SLURM)
          ▼
   her belgeye p_keep + karar  ........ src/predict_shard.py
          │
          ▼
   TEMİZ belgeleri al → dil modeli eğitimine hazır korpus
```

Bir daha, tek nefeste: **Örnekle → Gemini etiketlesin → birleştir → formatla →
eğit → değerlendir → tüm korpusu puanla → temizleri tut.**

---

## Bölüm 4 — Klasör haritası (neye baksam ne bulurum?)

```
turkish_quality_filter/
│
├── README.md              ← kısa kullanım kılavuzu (komutlar)
├── PROJE_REHBERI.md       ← BU belge (kavramlar + derinlemesine anlatım)
├── requirements.txt       ← gereken Python kütüphaneleri
│
├── configs/               ← AYARLAR (kodu değil, burayı değiştirirsin)
│   ├── train.yaml         ← eğitim ayarları (öğrenme hızı, n-gram, yollar...)
│   └── sources.yaml       ← her korpusun alan isimleri (text/id/url)
│
├── labeling/              ← ETİKETLEME İŞ AKIŞI (Gemini ile)
│   ├── RUBRIC.md          ← Gemini'ye verilen yönerge (keep/reject tanımı+örnek)
│   ├── sample_for_labeling.py  ← korpustan örnek seç
│   ├── label_with_gemini.py    ← Gemini'ye etiketlet
│   └── merge_labels.py         ← etiketleri metinlerle birleştir
│
├── data/                  ← VERİ dosyaları
│   ├── sample_train.jsonl ← ufak DEMO etiketli veri (hemen denemek için)
│   └── sample_valid.jsonl
│
├── src/                   ← ASIL KOD (pipeline'ın beyni)
│   ├── labels.py          ← sınıf listesi (keep/reject) TEK yerde
│   ├── data_utils.py      ← dosya okuma/yazma + normalize etme
│   ├── cheap_filters.py   ← hafif ön-filtre + spam sezme (örnekleme için)
│   ├── prepare_fasttext.py← etiketli JSONL → fastText formatı
│   ├── train.py           ← modeli eğit
│   ├── evaluate.py        ← modeli sına, metrikleri bas
│   └── predict_shard.py   ← bir shard'ı puanla
│
└── scripts/               ← TRUBA / SLURM betikleri
    ├── setup_env.sh       ← venv kur (login node'da, bir kez)
    ├── slurm_train.sh     ← eğitim işi (hazırla+eğit+değerlendir)
    └── slurm_predict_array.sh ← çok shard'ı paralel puanla
```

**Altın kural:** Davranışı değiştirmek istediğinde önce `configs/` içine bak.
Kodu (`src/`) çoğu zaman ellemene gerek yok.

---

## Bölüm 5 — Dosya dosya: her kod parçası ne yapıyor?

Şimdi kodu açıp okurken bu bölüme bak. Her dosya için: **ne işe yarar, ne alır,
ne verir, dikkat edilecek nokta.**

### 🧩 `src/labels.py` — sınıfların tek doğruluk kaynağı

- **Ne yapar:** Projedeki tek sınıf listesini tutar: `LABELS = ["keep", "reject"]`.
  Bir de fastText'in istediği `__label__keep` gibi ön ekleri ekleyip çıkaran
  minik yardımcılar.
- **Neden ayrı dosya:** İleride 3. sınıf `maybe` eklemek istersen, SADECE buradaki
  listeye `"maybe"` eklersin. Diğer bütün kod bu listeden okuduğu için otomatik
  uyum sağlar. Tek yeri değiştirip her yeri güncellemek — akıllı tasarım.
- **Dikkat:** `__label__` ön ekini fastText zorunlu kılıyor; onu burası yönetir,
  başka yerde uğraşmazsın.

### 🧩 `src/data_utils.py` — okuyucu/yazıcı ve "normalize edici"

- **Ne yapar:** İki büyük iş.
  1. **Okuma:** `.jsonl`, `.jsonl.zst`, `.parquet` — hangisi olursa olsun okur.
     Uzantıya bakıp doğru yöntemi kendi seçer.
  2. **Normalize:** HPLT ve FineWeb'in alan isimleri/formatları farklı. Bu dosya
     hepsini TEK ortak şekle çevirir:
     `{"id","text","url","source"}`. Bundan sonra hiçbir kod "bu HPLT mi FineWeb
     mi?" diye düşünmez.
- **Neden önemli:** İki ayrı pipeline yazmaktan bu kurtarıyor. Analoji: farklı
  ülkelerden gelen prizleri tek adaptöre takmak — arkadaki cihaz artık ülkeyi
  umursamıyor.
- **Önemli fonksiyon:** `read_docs(path, source)` → sana tek tek normalize
  edilmiş belgeler verir. `clean_text_for_fasttext(text)` → metindeki satır
  sonlarını temizler (çünkü fastText **her belgeyi tek satır** ister).
- **Dikkat:** Bozuk JSON satırlarını çökmeden atlar, uyarı basar (gerçek web
  verisinde hep birkaç bozuk satır olur).

### 🧩 `src/cheap_filters.py` — hafif ön-filtre + spam sezgisi

İki ayrı işi var, karıştırma:

1. **`cheap_filter(text)` — hafif ön-filtre.** Bariz bozuk belgeleri eler: çok
   kısa, çok fazla URL, bozuk karakter (mojibake: `Ã§`, `ÄŸ` gibi), aşırı tekrar.
   **Agresif DEĞİL** — asıl kararı model versin diye sadece çöpü ayıklar.
   Sonuç: `{"passes": True/False, "reason": "..."}`.
   > Mojibake ne? Yanlış karakter setiyle çözülen metin. "şğç" gibi Türkçe
   > harfler `Å`, `ÄŸ`, `Ã§` gibi garip dizilere dönüşür → belge bozuk demektir.

2. **`spam_signal_score(text)` — spam sezgisi (0.0–1.0).** Bir metnin ne kadar
   "spam gibi göründüğünü" tahmin eder: escort/bahis/SEO anahtar kelimeleri,
   telefon numarası, aşırı rakam yoğunluğu. **Bu bir KARAR DEĞİL** — sadece
   örnekleme için "şunu etiketleyiciye göster" sinyali. Gerçek kararı yine Gemini
   verir.
   > Neden gerekli: Temiz bir korpustan rastgele örnek alırsan içinde neredeyse
   > hiç spam olmaz, model de spam'i öğrenemez. Bu skor sayesinde örneğe bilerek
   > spam katıyoruz. Anahtar kelime listesini (`_SPAM_KEYWORDS`) yeni spam
   > türleri gördükçe genişletebilirsin.

### 🧩 `src/prepare_fasttext.py` — etiketli JSONL → fastText formatı

- **Ne alır:** `data/labeled.jsonl` (`{"id","text","label"}`).
- **Ne verir:** iki dosya — `train.txt` ve `valid.txt`.
- **Ne yapar:**
  1. Her belgeyi doğrular (geçersiz etiket / boş metin → atar).
  2. Sınıf dengesini basar ("keep: 800, reject: 700" gibi) ve bir sınıf çok azsa
     uyarır.
  3. Veriyi karıştırıp **%90 train / %10 valid** olarak böler.
  4. fastText'in istediği tek-satır formatında yazar:
     `__label__keep temizlenmiş metin...`
- **Dikkat:** Bölme **sabit tohumla** (seed=42) yapılır → her çalıştırmada aynı
  bölme çıkar (tekrarlanabilirlik). Bilim için önemli.

### 🧩 `src/train.py` — modeli eğit

- **Ne alır:** `data/ft/train.txt` + `configs/train.yaml` ayarları.
- **Ne verir:** eğitilmiş model dosyası `models/quality_ft.bin`.
- **Ne yapar:** fastText'i çağırıp eğitir. Tüm ayarlar (öğrenme hızı `lr`, tur
  sayısı `epoch`, karakter n-gram `minn/maxn`, boyut `dim`...) YAML'dan gelir,
  koda dokunmazsın.
- **Kilit nokta:** `minn=3, maxn=6` yani karakter n-gram'ları AÇIK. Türkçe
  morfolojisi için en önemli ayar bu (Bölüm 2'deki ev/evde/evlerimizden örneği).
- **Dikkat:** Sadece CPU, GPU yok. Küçük veride saniyeler-dakikalar sürer.

### 🧩 `src/evaluate.py` — modeli sına ve metrikleri bas

- **Ne alır:** eğitilmiş model + `valid.txt` (modelin GÖRMEDİĞİ belgeler).
- **Ne verir:** ekrana rapor.
- **Ne basar:**
  - Doğruluk (accuracy), makro F1
  - Her sınıf için precision/recall/F1
  - Karışıklık matrisi (confusion matrix): "gerçekte keep olanların kaçına keep
    dedim, kaçına reject dedim" tablosu.
  - **İki başrol sayı** (Bölüm 2'de anlattım):
    - **keep-precision** → korpusun temizliği
    - **reject-recall (spam alt kümesi)** → yakalanan akıcı spam oranı
- **Neden sklearn yok:** Metrikleri elle hesaplıyoruz — hem küme offline
  kurulumu kolaylaşsın, hem sen her sayının nasıl çıktığını kodda görebilesin.
- **Dikkat:** Bu dosyayı okumak, precision/recall'ı gerçekten anlamanın en iyi
  yolu — hesap adım adım orada.

### 🧩 `src/predict_shard.py` — bir shard'ı puanla

- **Ne alır:** bir ham shard dosyası (jsonl/zst/parquet) + eğitilmiş model.
- **Ne verir:** her belge için bir JSONL satırı:
  ```json
  {"id":"...","p_keep":0.98,"p_reject":0.02,"decision":"keep","reason":"","source":"fineweb","url":"..."}
  ```
- **Karar kuralı:** `p_keep > eşik` ise `keep`, değilse `reject`. Eşik varsayılan
  0.5, ama `--keep-threshold 0.75` ile değiştirebilirsin (yeniden eğitmeden).
- **Önce ön-filtre:** İstersen (varsayılan açık) `cheap_filter` çalışır; belge
  bariz bozuksa modele hiç sormadan reject eder, sebebini yazar.
- **Dikkat:** "shard" tek dosya demek. Bu betik **tek shard** işler. Çok shard'ı
  aynı anda işlemek SLURM array job'un görevi (aşağıda).

### ⚙️ `configs/train.yaml` — tüm eğitim ayarları

- Yollar (`labeled`, `model`...), bölme oranı, ve fastText hiper-parametreleri.
- **Deney yapmak = burayı değiştirmek.** Öğrenme hızını, tur sayısını, n-gram'ı
  buradan oynarsın. Kodu açman gerekmez.

### ⚙️ `configs/sources.yaml` — korpus alan isimleri

- Her kaynağın (hplt, fineweb) metin/id/url alanının adı. İkisi de `text`/`id`/
  `url` kullandığı için zaten hazır. Yeni bir korpus gelirse buraya bir blok
  eklersin — kod yazmazsın.

### 🏷️ `labeling/RUBRIC.md` — Gemini'ye verilen talimat

- **En kritik metin dosyası.** Gemini'ye "keep nedir, reject nedir" diye net
  anlatır; her sınıftan 3-4 Türkçe örnek verir; "SADECE `{"id","label"}` JSONL
  döndür, başka bir şey yazma" der.
- Neden bu kadar özenli: LLM'in verdiği etiketlerin kalitesi = modelinin kalitesi.
  Yönerge ne kadar net olursa etiketler o kadar tutarlı olur.

### 🏷️ `labeling/sample_for_labeling.py` — örnek seç

- **Ne yapar:** Korpustan ~1500 belgelik akıllı bir örnek çeker.
  - İki kaynaktan **dengeli** (~50/50).
  - **Spam'i bilerek çok alır** (varsayılan %40) — `spam_signal_score` sayesinde.
- **Nasıl:** "Reservoir sampling" denen bir teknikle. Dev dosyaları hafızaya
  sığdırmadan, adil rastgele örnek almanı sağlar. (Bir kovaya sürekli su
  dökerken, kovadaki suyun her zaman havuzu adil temsil etmesi gibi.)
- **Çıktı:** `data/sample.jsonl` (`{"id","text","source","spam_signal"}`).

### 🏷️ `labeling/label_with_gemini.py` — Gemini'ye etiketlet

- **Ne yapar:** `sample.jsonl`'i küçük gruplar halinde (varsayılan 20'şer) RUBRIC
  ile birlikte Gemini'ye gönderir, dönen `{"id","label"}` satırlarını
  `data/labels.jsonl`'e yazar.
- **Kaldığı yerden devam:** Yarıda kesilirse, zaten etiketlenmiş id'leri atlayıp
  devam eder. Güvenle durdurup başlatabilirsin.
- **DİKKAT — nerede çalıştırılır:** İnternet ister (Gemini API'ye bağlanır).
  **TRUBA compute node'larında internet YOK.** Bu yüzden bunu **login node'da
  veya kendi bilgisayarında** çalıştır, SLURM işi olarak DEĞİL. `GEMINI_API_KEY`
  ortam değişkenini ayarlaman gerekir.
- **Alternatif:** İstersen API kullanmadan RUBRIC + belgeleri Gemini web sitesine
  elle yapıştırıp cevabı `labels.jsonl` olarak kaydedebilirsin. Bu script sadece
  o işi otomatikleştiriyor.

### 🏷️ `labeling/merge_labels.py` — etiketleri metinle birleştir

- **Ne yapar:** `sample.jsonl` (metinler) + `labels.jsonl` (etiketler) → id
  üzerinden birleştirir → `data/labeled.jsonl` (`{"id","text","label","source"}`).
- **Doğrulama:** Bozuk satırları atar, sample'da olmayan id'ler için uyarır,
  etiketsiz kalan belgeleri bildirir, sınıf dengesini (genel + kaynak bazında)
  basar.
- **Çıktı = eğitimin girdisi.** Buradan sonra `prepare_fasttext` devreye girer.

### 🖥️ `scripts/setup_env.sh` — ortamı kur (bir kez)

- **Ne yapar:** Python venv oluşturur, `requirements.txt`'i kurar.
- **Nerede:** TRUBA **login node**'da (internet orada var). Compute node'lar bu
  venv'i tekrar kullanır, kendileri kurulum yapamaz.
- **Doldur:** `VENV_PATH` ve `module load python/...` satırını gerçek değerlerle.

### 🖥️ `scripts/slurm_train.sh` — eğitim işi

- **Ne yapar:** Tek bir CPU işinde üç adımı sırayla yapar:
  hazırla (`prepare_fasttext`) → eğit (`train`) → değerlendir (`evaluate`).
- **Doldur:** Başındaki `CHANGE_ME_*` yerlerini (hesap, partition, süre, bellek,
  CPU) ve `PROJECT_DIR`/`VENV_PATH`. Bu değerleri şu komutlarla bulursun:
  ```
  sacctmgr show assoc user=$USER format=account,partition,qos
  sinfo -s
  module avail python
  echo $SCRATCH
  ```
- **Çalıştır:** `sbatch scripts/slurm_train.sh`

### 🖥️ `scripts/slurm_predict_array.sh` — çok shard'ı paralel puanla

- **Ne yapar:** Bir **array job**. `shards.txt` dosyasındaki her satırı (her
  shard'ı) ayrı bir göreve verir, hepsi aynı anda puanlanır.
- **Nasıl:** Her görev, `shards.txt`'in `$SLURM_ARRAY_TASK_ID`. satırındaki
  shard'ı okur, `predict_shard.py` ile puanlar, `preds/<isim>.pred.jsonl` yazar.
- **Çalıştır:**
  ```
  ls /korpus/*.parquet > shards.txt
  sbatch --array=1-$(wc -l < shards.txt)%10 scripts/slurm_predict_array.sh shards.txt fineweb
  ```
  `%10` = aynı anda en fazla 10 görev (yüzlerce shard varsa kuyruğu boğmamak
  için).

### 📦 `data/sample_train.jsonl` ve `sample_valid.jsonl` — demo veri

- Gerçek veri olmadan pipeline'ı denemen için hazır, ufak etiketli örnekler.
  İçinde temiz Türkçe makaleler (keep) ve escort/bahis/SEO spam (reject) var.

---

## Bölüm 6 — Sıfırdan nasıl çalıştırılır? (adım adım, hangi makinede)

### A) Önce hemen denemek istersen (gerçek veri olmadan, DEMO ile)

Kendi bilgisayarında ya da login node'da:
```bash
cd turkish_quality_filter
pip install fasttext-wheel pyyaml        # yerelde denemek için minimum

# 1) demo etiketli veriyi fastText formatına çevir
python -m src.prepare_fasttext --input data/sample_train.jsonl --outdir data/ft

# 2) eğit
python -m src.train --config configs/train.yaml

# 3) sına (metrikleri gör)
python -m src.evaluate --config configs/train.yaml
```
> Bu demo sadece "her şey çalışıyor mu?" testi. Veri minik olduğu için model
> zayıf olacak — normal.

### B) Gerçek iş (baştan sona)

**Makine 1 — LOGIN NODE (internet var):**
```bash
# 0) ortamı bir kez kur
bash scripts/setup_env.sh
source $HOME/venvs/llamaturk2-qc/bin/activate

# 1) korpustan örnek seç (spam'i çok alarak)
python -m labeling.sample_for_labeling \
    --source hplt    /gercek/yol/hplt/     \
    --source fineweb /gercek/yol/fineweb/  \
    --n 1500 --spam-ratio 0.4 --out data/sample.jsonl

# 2) Gemini ile etiketle (internet gerekli → burada, compute node'da DEĞİL)
export GEMINI_API_KEY="anahtarin"
python -m labeling.label_with_gemini \
    --sample data/sample.jsonl --rubric labeling/RUBRIC.md \
    --out data/labels.jsonl --model gemini-2.5-flash

# 3) etiketleri metinlerle birleştir
python -m labeling.merge_labels \
    --sample data/sample.jsonl --labels data/labels.jsonl \
    --out data/labeled.jsonl
```

**Makine 2 — COMPUTE NODE (SLURM işi olarak):**
```bash
# 4-5) hazırla + eğit + değerlendir (hepsi tek işte)
sbatch scripts/slurm_train.sh

# 6) tüm korpusu paralel puanla
ls /gercek/yol/fineweb/*.parquet > shards.txt
sbatch --array=1-$(wc -l < shards.txt)%10 scripts/slurm_predict_array.sh shards.txt fineweb
```

Sonra `preds/` klasöründeki dosyalardan `decision == "keep"` olanları alıp temiz
korpusunu oluşturursun.

---

## Bölüm 7 — Çıktıları nasıl okurum? (metrikler)

`evaluate.py` şöyle bir şey basar (örnek):
```
Accuracy : 0.94
Macro F1 : 0.93

class      precision   recall    f1
keep           0.95     0.96    0.95
reject         0.92     0.90    0.91

Confusion matrix (rows = TRUE, cols = PREDICTED):
                  keep    reject
        keep       48         2      ← gerçekte keep olan 50'nin 48'ine keep dedim
      reject        3        27      ← gerçekte reject olan 30'un 27'sine reject dedim

keep-precision            : 0.95   (korpus temizliği — yüksek = az çöp)
reject-recall (overall)   : 0.90   (tüm çöpün yakalanan oranı)
reject-recall (SPAM only) : 0.88   (akıcı spam'in yakalanan oranı)
```

Nasıl okunur:
- **keep-precision 0.95** → tuttuğum belgelerin %95'i gerçekten temizmiş. İyi.
- **reject-recall (SPAM) 0.88** → akıcı spam'in %88'ini yakalamışım. Fena değil;
  daha yükseğini istersen eşiği artır ya da daha çok spam etiketle.
- **Confusion matrix** → köşegen (48, 27) doğru tahminler; köşegen dışı (2, 3)
  hatalar. Köşegen ne kadar dolu, o kadar iyi.

---

## Bölüm 8 — Kafa karıştıran noktalar (sık takılınanlar)

**"Neden Gemini varken ayrıca fastText eğitiyoruz?"**
Gemini güçlü ama yavaş ve pahalı — milyarlarca belgeyi ona tek tek soramazsın.
Onu sadece ~1500 belgeyi etiketlemek için kullanıyoruz. O etiketlerle eğittiğimiz
fastText ise saniyede binlerce belgeyi bedavaya puanlar. Öğretmen bir kere ders
anlatır, öğrenci sonra tek başına sınav çözer.

**"train.txt / valid.txt nereden geldi, ben mi yazdım?"**
Hayır, `prepare_fasttext.py` onları `labeled.jsonl`'den otomatik üretir ve
%90/%10 böler. Sen sadece `labeled.jsonl`'i sağlarsın.

**"p_keep + p_reject neden 1 ediyor?"**
İki sınıf var; model olasılıkları paylaştırır. keep %98 ise reject %2. (3. sınıf
eklersen üçe bölünür.)

**"Eşiği değiştirince modeli yeniden eğitmem gerekir mi?"**
Hayır. Model her belgeye p_keep verir; eşik sadece "kaçtan büyükse keep" kararı.
`--keep-threshold` ile anında değiştirirsin.

**"HPLT ve FineWeb için ayrı kod yok mu gerçekten?"**
Yok. `data_utils.py` ikisini de okuyup tek şekle çeviriyor. Fark sadece o
okuyucuda; gerisi ortak.

**"cheap_filter belgeyi reject ederse model hiç görmez mi?"**
Evet, bariz bozuksa modele sormadan reject eder (hız için). Ama ön-filtre bilerek
gevşek — sadece gerçek çöpü eler, gri bölgeyi modele bırakır.

---

## Bölüm 9 — Sonra ne olacak? (henüz yapmadık)

İlk model çalışınca onu ucuza geliştirmenin yolu **aktif öğrenme**:
1. Etiketsiz belgeleri modelle puanla.
2. Modelin **en kararsız** olduğu belgeleri seç (p_keep 0.5 civarı, örn.
   0.4–0.6). Bunlar modelin en çok zorlandığı örnekler.
3. Sadece o kararsız belgeleri Gemini'ye tekrar etiketlet.
4. Yeni etiketleri `labeled.jsonl`'e ekle ve **yeniden eğit.**

"Kafa karıştıranları etiketle, tekrar eğit" döngüsü, rastgele etiketlemekten çok
daha hızlı iyileştirir. Bunu **şimdilik yapmadık** — önce iskeletin baştan sona
çalışması önemli.

---

### Son söz

Bu belgeyi bir kez okuduktan sonra kodu aç, her dosyanın başındaki uzun yorum
bloklarını oku (hepsi bilerek detaylı yazıldı), sonra Bölüm 6'daki DEMO'yu
çalıştır. O üçünü yapınca projeyi tam oturtmuş olursun. Takıldığın yeri sor,
üstünden geçelim. Kolay gelsin! 🚀
