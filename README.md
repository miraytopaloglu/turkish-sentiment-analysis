# Türkçe Duygu Analizi (3 Sınıflı: -1, 0, 1)

Türkçe tweet verileri üzerinde **3 sınıflı duygu analizi** (`-1`: Negatif, `0`: Nötr, `1`: Pozitif) için veri hazırlama, temel modeller (`TF-IDF` + 5-katlı çapraz doğrulama) ve öznitelik seçimi (`Chi2`, `Mutual Info`) deneylerini içeren çalışma.

## Veri Kümesi Özeti (`clean_tweets_merged.csv`)
* **Birleşik satır sayısı:** `27.269` (`tweets_labeled.csv`, `tweetset.csv`, `TurkishTweets.csv` — `surpriz` hariç)
* **Tekrarlı tweet temizliği sonrası:** `27.165`
* **Boş `clean_text` temizliği sonrası:** `27.162` (`-1`: 10.227, `0`: 8.448, `1`: 8.487)

## Temel Model Sonuçları (`27.162` Satır, `TF-IDF 1-2 gram`, `%80 Train / %20 Test`)

| Model | CV Acc | CV Macro F1 | Test Acc | Test Macro F1 | Süre (sn) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Voting (Hard: SVM+LR+RF) | 0.7080 | 0.7053 | 0.7068 | 0.7043 | 481.67 |
| SVM (Linear) | 0.6986 | 0.6960 | 0.7007 | 0.6983 | 250.29 |
| Logistic Regression | 0.7028 | 0.6996 | 0.7011 | 0.6983 | 15.09 |
| Random Forest | 0.6965 | 0.6953 | 0.6980 | 0.6965 | 236.14 |
| Naive Bayes (`MultinomialNB`) | 0.6852 | 0.6785 | 0.6891 | 0.6835 | 12.07 |
| K-NN (`k=5`) | 0.4270 | 0.4026 | 0.4307 | 0.4003 | 23.10 |
