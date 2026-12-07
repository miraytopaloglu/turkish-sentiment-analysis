# Türkçe Duygu Analizi (3 Sınıflı: -1, 0, 1) — Yüksek Lisans Tez Çalışması

Türkçe sosyal medya (`tweet`) verileri üzerinde **3 sınıflı duygu analizi** (`-1`: Negatif, `0`: Nötr, `1`: Pozitif) için veri hazırlama, klasik makine öğrenmesi, öznitelik seçimi, topluluk (*ensemble* / *stacking*) ve ön eğitimli dil modeli (*BERTurk*) deneylerinin yer aldığı çalışma reposudur.

## Veri Kümesi Gelişimi ve Ön İşleme
* **Birleştirilen kaynaklar:** `tweets_labeled.csv`, `tweetset.csv` ve `TurkishTweets.csv`.
* **Temel temiz küme:** `27.162` satır (`-1`: 10.227, `0`: 8.448, `1`: 8.487).
* **`surpriz` manuel etiketleme entegrasyonu:** `+769` tekil satır eklenerek veri kümesi `27.678` satıra (`-1`: 10.126, `0`: 9.099, `1`: 8.453) çıkarılmıştır.
* **Veri ve model dosyaları:** Büyük boyutlu `.csv` veri kümeleri ve eğitilmiş model ağırlıkları GitHub boyut limitleri nedeniyle `.gitignore` ile hariç tutulmuş, Google Drive üzerinde yedeklenmiştir.

![Sınıf Dağılımı](figures/class_distribution.png)

## Deney Sonuçları Özeti

![Model Performans Karşılaştırması](figures/model_comparison.png)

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

| Yaklaşım / Model | Girdi / Özellik Kurgusu | Test Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: |
| StackingClassifier (LR, SVC, NB, RF) | Kelime + Karakter N-gram + `Chi2` (`clean_text`) | 0.7794 | 0.7795 |
| BERTurk (`dbmdz/bert-base-turkish-cased`) | `clean_text` (2 epoch, Tesla T4) | 0.8071 | 0.8060 |
| **BERTurk (`dbmdz/bert-base-turkish-cased`)** | **Ham `tweet` metni (2 epoch, Tesla T4)** | **0.8167** | **0.8163** |

> **Öne Çıkan Bulgu:** Aşırı metin temizliği (`full_clean`) klasik modellerde gürültüyü azaltırken, bağlam ve noktalama ipuçlarından yararlanan `BERTurk` modelinde **ham `tweet` metni (`0.8167` Accuracy / `0.8163` Macro F1)** temizlenmiş metne (`0.8071` Accuracy / `0.8060` Macro F1) göre daha yüksek başarı sağlamıştır.

## Klasör Yapısı
* `notebooks/01_turkish_sentiment_experiments.ipynb`: Tüm deney adımlarının ve çıktılarının yer aldığı Colab defteri
* `src/01_data_preparation.py`: Veri okuma, etiket eşleme, `full_clean` temizliği ve birleştirme
* `src/02_baseline_models.py`: `TF-IDF` hattı ile temel sınıflandırıcılar ve `VotingClassifier`
* `src/03_feature_selection.py`: `Chi2` ve `Mutual Info` (`k=2000, 5000, 10000`) öznitelik seçimi deneyleri
* `src/04_ensemble_stacking.py`: Kelime + karakter n-gram, `Chi2` ve `StackingClassifier`
* `src/05_train_berturk.py`: `BERTurk` (`clean_text` ve ham `tweet`) ince ayar betiği
* `results/`: Karşılaştırma tablolarının `.csv` çıktıları
* `figures/`: Sınıf dağılımı ve model performans grafikleri
