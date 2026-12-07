# Türkçe Duygu Analizi (3 Sınıflı: -1, 0, 1) — Yüksek Lisans Tez Çalışması

Türkçe sosyal medya (`tweet`) verileri üzerinde **3 sınıflı duygu analizi** (`-1`: Negatif, `0`: Nötr, `1`: Pozitif) için veri hazırlama, klasik makine öğrenmesi, öznitelik seçimi, topluluk (*ensemble* / *stacking*) ve ön eğitimli dil modeli (*BERTurk*) deneylerinin kapsamlı çalışma reposudur.

## Veri Kümesi Gelişimi ve Ön İşleme
* **Birleşik kaynaklar:** `tweets_labeled.csv`, `tweetset.csv` ve `TurkishTweets.csv`.
* **Temel temiz ve birleşik küme:** `27.162` satır (`-1`: 10.227, `0`: 8.448, `1`: 8.487) ve farklı kırılımlarda yürütülen veri hazırlama adımları (`23.773` → `26.909` satır).
* **`surpriz` manuel etiketleme katkısı:** `+769` tekil satır eklenerek veri kümesinin `27.678` satıra (`-1`: 10.126, `0`: 9.099, `1`: 8.453) çıkarılması.
* **Metin ön işleme (`full_clean`):** Türkçe karakter normalizasyonu (`İ` → `i`, `I` → `ı`), URL/mention/hashtag ve noktalama temizliği, sayıları kaldırma ve Türkçe *stop-word* filtreleme; ayrıca `BERTurk` için ham `tweet` metni ile `clean_text` girdisinin karşılaştırılması.

## Deney Sonuçları Özeti

### 1. Temel Klasik Modeller (`27.162` Satır, `TF-IDF 1-2 gram`, `%80 Train / %20 Test`, `5-Fold CV`)

| Model | CV Acc | CV Macro F1 | Test Acc | Test Macro F1 | Süre (sn) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Voting (Hard: SVM+LR+RF) | 0.7080 | 0.7053 | 0.7068 | 0.7043 | 481.67 |
| Logistic Regression | 0.7028 | 0.6996 | 0.7011 | 0.6983 | 15.09 |
| SVM (Linear) | 0.6986 | 0.6960 | 0.7007 | 0.6983 | 250.29 |
| Random Forest | 0.6965 | 0.6953 | 0.6980 | 0.6965 | 236.14 |
| Naive Bayes (`MultinomialNB`) | 0.6852 | 0.6785 | 0.6891 | 0.6835 | 12.07 |
| K-NN (`k=5`) | 0.4270 | 0.4026 | 0.4307 | 0.4003 | 23.10 |

### 2. Topluluk Öğrenmesi ve BERTurk (`27.678` Satır, `%80 Train / %20 Test`)

| Yaklaşım / Model | Girdi / Özellik Kurgusu | Test Accuracy | Macro F1 | Notlar |
| :--- | :--- | :---: | :---: | :--- |
| StackingClassifier (LR, SVC, NB, RF) | Kelime + Karakter N-gram + `Chi2` (`clean_text`) | 0.7794 | 0.7795 | Klasik temsillerde anlamlı artış (283.76 sn) |
| BERTurk (`dbmdz/bert-base-turkish-cased`) | `clean_text` (2 epoch, Tesla T4) | 0.8071 | 0.8060 | Kayıt: `berturk_sentiment_27678_acc08071` |
| **BERTurk (`dbmdz/bert-base-turkish-cased`)** | **Ham `tweet` metni (2 epoch, Tesla T4)** | **0.8167** | **0.8163** | **En yüksek skor; sınıf F1: `-1` (0.8316), `0` (0.7928), `1` (0.8246)** |

> **Öne Çıkan Bulgu:** Aşırı temizleme (`full_clean`) klasik modellerde gürültüyü azaltırken, bağlamı ve noktalama/söz dizimi ipuçlarını koruyan `BERTurk` modelinde **ham `tweet` metni (`0.8167` Accuracy / `0.8163` Macro F1)**, temizlenmiş metne (`0.8071` Accuracy / `0.8060` Macro F1) kıyasla daha yüksek başarı sağlamıştır.

## Klasör Yapısı
* `notebooks/`: Deney adımlarının yer aldığı Jupyter/Colab defterleri
* `src/01_data_preparation.py`: Veri okuma, etiket eşleme, `full_clean` temizliği ve veri birleştirme
* `src/02_baseline_models.py`: `TF-IDF` hattı ile temel modeller ve `VotingClassifier`
* `src/03_feature_selection.py`: `Chi2` ve `Mutual Info` (`k=2000, 5000, 10000`) öznitelik seçimi deneyleri
