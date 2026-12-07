import time
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score


def run_baselines(csv_path="/content/clean_tweets_merged.csv"):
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

  models = {
      "Naive Bayes": MultinomialNB(),
      "SVM (Linear)": SVC(kernel="linear", random_state=42),
      "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
      "Random Forest": RandomForestClassifier(
          n_estimators=100, n_jobs=-1, random_state=42
      ),
      "K-NN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
      "Voting (Hard: SVM+LR+RF)": VotingClassifier(
          estimators=[
              ("svm", SVC(kernel="linear", random_state=42)),
              ("lr", LogisticRegression(max_iter=1000, random_state=42)),
              (
                  "rf",
                  RandomForestClassifier(
                      n_estimators=100, n_jobs=-1, random_state=42
                  ),
              ),
          ],
          voting="hard",
      ),
  }

  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  rows = []
  trained_pipes = {}

  for name, clf in models.items():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
        ("clf", clf),
    ])
    t0 = time.time()
    cv_res = cross_validate(
        pipe,
        X_train,
        y_train,
        cv=cv,
        scoring={"acc": "accuracy", "f1_macro": "f1_macro"},
        n_jobs=2,
    )
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    elapsed = time.time() - t0
    trained_pipes[name] = pipe

    rows.append({
        "Model": name,
        "CV Acc": round(cv_res["test_acc"].mean(), 4),
        "CV Macro F1": round(cv_res["test_f1_macro"].mean(), 4),
        "Test Acc": round(accuracy_score(y_test, preds), 4),
        "Test Macro F1": round(f1_score(y_test, preds, average="macro"), 4),
        "Süre (sn)": round(elapsed, 2),
    })

  df_baseline = (
      pd.DataFrame(rows)
      .sort_values(by="Test Macro F1", ascending=False)
      .reset_index(drop=True)
  )
  return df_baseline, trained_pipes, X_test, y_test


if __name__ == "__main__":
  df_res, pipes, X_te, y_te = run_baselines()
  print(df_res.to_string(index=False))
  best_name = df_res.loc[0, "Model"]
  print(f"\nEn iyi model ({best_name}) raporu:")
  print(classification_report(y_te, pipes[best_name].predict(X_te), digits=4))
