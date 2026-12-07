import time
import pandas as pd
from scipy.sparse import hstack
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report


def run_stacking(csv_path="/content/clean_tweets_with_surpriz.csv", text_col="clean_text"):
    df = pd.read_csv(csv_path).dropna(subset=[text_col, "label"]).copy()
    df[text_col] = df[text_col].astype(str)
    df["label"] = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        df[text_col], df["label"], test_size=0.20, random_state=42, stratify=df["label"]
    )

    vec_word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)

    Xw_tr = vec_word.fit_transform(X_train)
    Xw_te = vec_word.transform(X_test)
    Xc_tr = vec_char.fit_transform(X_train)
    Xc_te = vec_char.transform(X_test)

    sel_w = SelectKBest(chi2, k=min(20000, Xw_tr.shape[1]))
    sel_c = SelectKBest(chi2, k=min(30000, Xc_tr.shape[1]))

    X_tr = hstack([sel_w.fit_transform(Xw_tr, y_train), sel_c.fit_transform(Xc_tr, y_train)])
    X_te = hstack([sel_w.transform(Xw_te), sel_c.transform(Xc_te)])

    stack = StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=1000, C=2.0)),
            ("svc", LinearSVC(C=1.0)),
            ("nb", ComplementNB(alpha=0.5)),
            ("rf", RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=42)),
        ],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=3,
        n_jobs=-1,
    )

    t0 = time.time()
    stack.fit(X_tr, y_train)
    preds = stack.predict(X_te)
    elapsed = round(time.time() - t0, 2)

    print(f"Stacking Test Acc: {accuracy_score(y_test, preds):.4f}")
    print(f"Stacking Macro F1: {f1_score(y_test, preds, average='macro'):.4f} ({elapsed} sn)")
    print(classification_report(y_test, preds, digits=4))
    return stack


if __name__ == "__main__":
    run_stacking()
