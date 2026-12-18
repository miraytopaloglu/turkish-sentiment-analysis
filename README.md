# Türkçe 3 Sınıflı Duygu Analizi (`-1`, `0`, `1`) — Yüksek Lisans Tez Çalışması (`v2`)

Türkçe Twitter verileri üzerinde **3 sınıflı duygu analizi** (`-1`: Negatif, `0`: Nötr, `1`: Pozitif) görevinde klasik makine öğrenmesi, öznitelik mühendisliği, sızıntısız topluluk öğrenmesi (*Voting* / *Stacking*) ve ön eğitimli dönüştürücü dil modeli (*BERTurk*) yaklaşımlarının **tek bir dondurulmuş, sızıntısız veri kümesi** üzerinde sistematik karşılaştırmasını içerir.

## 1. Veri Kümesi ve Sızıntısız Deney Tasarımı

Üç açık Türkçe Twitter kaynağı (`tweets_labeled.csv`, `tweetset.csv`, `TurkishTweets.csv`) birleştirilmiş; boş metinler (`3`), aynı metne farklı etiket verilmiş çelişkili kayıtlar (`40` tekil metin / `103` satır) ve tekrarlar (`333` satır) temizlenerek **`26.830` tekil tweet** dondurulmuştur.

| Kaynak | Negatif (`-1`) | Nötr (`0`) | Pozitif (`1`) | Toplam |
| :--- | :---: | :---: | :---: | :---: |
| `tweets_labeled` | 2.798 | 8.336 | 1.563 | 12.697 |
| `tweetset` | 4.936 | 0 | 6.062 | 10.998 |
| `TurkishTweets` | 2.341 | 0 | 794 | 3.135 |
| **Toplam** | **10.075 (%37,6)** | **8.336 (%31,1)** | **8.419 (%31,4)** | **26.830** |

- **Veri ayrımı:** `kaynak × sınıf` tabakalı **%70 Eğitim (`18.781`) / %15 Doğrulama (`4.024`) / %15 Test (`4.025`)**, sabit `seed=42`.
- **Sıfır veri sızıntısı:** Kümeler arasında `0` ortak metin bulunur; tüm vektörleştirme ve öznitelik seçimi adımları `Pipeline` içindedir; hiperparametre, temsil ve erken durdurma (*early stopping*) kararları yalnızca doğrulama kümesinde verilmiştir.

---

## 2. Temel Deney Sonuçları (`Test N = 4.025`)

![Model Performans Karşılaştırması](figures/fig1_model_karsilastirma_300dpi.png)

| Kategori | Model | Val Macro F1 | Test Acc | Test Macro F1 | F1 (`-1`) | F1 (`0`) | F1 (`1`) | Eğitim (sn) | Çıkarım (ms/1k) | Boyut (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dönüştürücü | **BERTurk (`raw_text`)** | 0.8213 | **0.8087** | **0.8066** | 0.8360 | 0.7772 | 0.8066 | 481.37 | 1069.21 | 421.98 |
| Dönüştürücü | **BERTurk (`light_clean`)** | 0.8175 | **0.8082** | **0.8065** | 0.8353 | **0.7879** | 0.7964 | 481.61 | 1062.96 | 421.98 |
| Dönüştürücü | BERTurk (`refined_clean`) | 0.8094 | 0.7965 | 0.7942 | 0.8304 | 0.7578 | 0.7944 | 480.37 | 780.37 | 421.98 |
| Topluluk | **Stacking (`Tam 60k, Sızıntısız`)** | 0.7779 | **0.7898** | **0.7894** | 0.7988 | 0.7836 | 0.7858 | 266.12 | 449.40 | 120.10 |
| Topluluk | Voting (`Soft Eşit, 4 Model`) | 0.7738 | 0.7819 | 0.7812 | 0.7929 | 0.7788 | 0.7720 | 82.43 | 276.65 | 120.10 |
| Klasik ML | Logistic Regression | 0.7593 | 0.7657 | 0.7651 | 0.7821 | 0.7549 | 0.7583 | 13.69 | 172.45 | 3.50 |
| Klasik ML | LinearSVC | 0.7635 | 0.7652 | 0.7643 | 0.7841 | 0.7503 | 0.7586 | 5.19 | 232.65 | 3.50 |
| Klasik ML | Random Forest | 0.7470 | 0.7461 | 0.7447 | 0.7395 | 0.7709 | 0.7238 | 74.10 | 280.52 | 111.40 |
| Klasik ML | ComplementNB | 0.7354 | 0.7401 | 0.7366 | 0.7750 | 0.7365 | 0.6984 | 4.58 | 174.28 | 5.33 |
| Klasik ML | MultinomialNB | 0.7319 | 0.7361 | 0.7336 | 0.7694 | 0.7272 | 0.7041 | 4.43 | 163.20 | 4.88 |
| Klasik ML | K-NN (`Cosine, k=21, distance`) | 0.6935 | 0.6882 | 0.6797 | 0.7495 | 0.6341 | 0.6554 | 5.00 | 1187.56 | 42.38 |

> **Öznitelik Temsili & Ön İşleme Bulguları:** Klasik modellerde `light_clean` (yalnızca URL ve `@kullanici` temizliği) ve `TF-IDF Word(1-2) + Char(3-5)` birleşimi tüm algoritmalarda birinci olmuştur. K-NN modelinde Öklid uzaklığı yerine kosinüs uzaklığı (`metric="cosine"`) kullanımı başarımı belirgin biçimde artırmıştır.

![Hata Matrisleri](figures/fig2_hata_matrisleri_3lu_300dpi.png)

![Maliyet ve Başarım Ödünleşimi](figures/fig3_maliyet_basarim_300dpi.png)

---

## 3. İstatistiksel Doğrulama (McNemar) ve XAI ile Yanlılık Giderme

### İkili McNemar Testi (Exact Binomial, α = 0.05)
- `BERTurk (raw)` vs. `BERTurk (light_clean)`: **`p = 0.9494`** (istatistiksel olarak eşdeğer).
- `BERTurk (light_clean)` vs. `BERTurk (refined_clean)`: **`p = 0.0313`** (`*`, agresif temizlik anlamlı kayıp yaratır).
- `BERTurk (light_clean)` vs. `Stacking`: **`p = 0.0054`** (`**`).
- `BERTurk (refined_clean)` vs. `Stacking`: **`p = 0.3268`** (CPU Stacking ile temizlenmiş BERTurk istatistiksel olarak farksız).
- `Stacking` vs. `Voting`: **`p = 0.0416`** (`*`); `Stacking` vs. `Logistic Regression`: **`p = 6.68 × 10⁻⁷`** (`***`).
- `Logistic Regression` vs. `LinearSVC`: **`p = 0.9341`** (istatistiksel olarak eşdeğer).

### XAI ile Kaynak Kısayolu (*Shortcut Learning*) Tespiti ve Giderilmesi
Açıklanabilirlik (XAI) analizi, Nötr (`0`) sınıfının tamamının `tweets_labeled` kaynağından gelmesi ve bu kaynaktaki tweetlerin **%53,19'unun** saat/`00` kalıbı içermesi (diğer kaynaklarda %0,04–%0,26) nedeniyle modellerin saat/sayı ifadelerini kısayol olarak kullandığını ortaya çıkarmıştır. Saat ve rakamların temizlendiği **`debiased_light`** ablasyonu sonrasında:

| Model | Önce Macro F1 (`light_clean`) | Sonra Macro F1 (`debiased_light`) | Genel Fark | `tweets_labeled` 3-Sınıf M-F1 (Önce → Sonra) | McNemar `p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.7651 | 0.7609 | -0.0041 | 0.5645 → **0.5799 (+0.0154)** | 0.3097 |
| Stacking (`Tam 60k`) | 0.7894 | 0.7774 | -0.0120 | 0.6006 → 0.5875 | 0.0036 |
| BERTurk (`light_clean`) | 0.8065 | 0.7925 | -0.0140 | 0.6483 → 0.6410 | 0.0023 |

![XAI Kelime Ağırlıkları](figures/fig4_xai_kelime_agirliklari_debiased_300dpi.png)

---

## 4. Depo Yapısı
- `notebooks/turkish_sentiment_thesis_v2.ipynb`: Faz 1–5 tüm deney adımlarını uçtan uca içeren temiz, başlıklandırılmış Colab defteri
- `results/`: Ön işleme ablasyonu, 9×7 temsil matrisi, hiperparametre araması, 5-katlı CV, birleşik ana tablo, McNemar, kaynak kırılımı, hata analizi örnekleri, XAI ve yanlılık giderme `.csv`/`.json` çıktıları
- `figures/`: 300 DPI tez baskı kalitesinde karşılaştırma, hata matrisi, maliyet–başarım ve XAI grafikleri
- *(Ham `.csv` veri kümeleri ve eğitilmiş model ağırlıkları boyut/lisans gerekçeleriyle `.gitignore` ile hariç tutulmuştur.)*
