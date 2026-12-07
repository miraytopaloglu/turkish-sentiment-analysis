import time
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score


def run_feature_selection(csv_path="/content/clean_tweets_merged.csv"):
  df_clean = (
      pd.read_csv(csv_path).dropna(subset=["clean_text", "label"]).copy()
  )
  df_clean["clean_text"] = df_clean["clean_text"].astype(str)
  df_clean["label"] = df_clean["label"].astype(int)

  X_train, X_test, y_train, y_test = train_test_split(
      df_clean["clean_text"],
      df_clean["label"],
      test_size=0.20,
      random_state=42,
      stratify=df_clean["label"],
  )

  k_values = [2000, 5000, 10000]
  selectors = {"Chi2": chi2, "Mutual Info": mutual_info_classif}
  classifiers = {
      "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
      "LinearSVC": LinearSVC(random_state=42),
  }

  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  exp_rows = []

  for sel_name, score_func in selectors.items():
    for k in k_values:
      for clf_name, base_clf in classifiers.items():
        t0 = time.time()
        pipe = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(max_features=20000, ngram_range=(1, 2)),
            ),
            ("select", SelectKBest(score_func=score_func, k=k)),
            ("clf", base_clf),
        ])
        cv_f1 = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=2
        ).mean()
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        elapsed = time.time() - t0

        exp_rows.append({
            "Öznitelik Seçici": sel_name,
            "k": k,
            "Model": clf_name,
            "CV Macro F1": round(cv_f1, 4),
            "Test Acc": round(accuracy_score(y_test, preds), 4),
            "Test Macro F1": round(f1_score(y_test, preds, average="macro"), 4),
            "Süre (sn)": round(elapsed, 2),
        })

  return (
      pd.DataFrame(exp_rows)
      .sort_values(by="Test Macro F1", ascending=False)
      .reset_index(drop=True)
  )


if __name__ == "__main__":
  print(run_feature_selection().to_string(index=False))
