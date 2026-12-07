import re
import string
import nltk
import pandas as pd
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("turkish"))
stop_words.update({"bir", "mi", "mı", "mu", "mü", "tweet", "twitter"})


def full_clean(text):
  if not isinstance(text, str):
    return ""
  text = text.replace("İ", "i").replace("I", "ı").lower()
  text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
  text = re.sub(r"@\w+|#\w+", "", text)
  text = text.translate(str.maketrans("", "", string.punctuation))
  text = re.sub(r"\d+", "", text)
  words = [w for w in text.split() if w not in stop_words]
  return " ".join(words).strip()


def prepare_dataset(
    main_path="/content/tweets_labeled.csv",
    tweetset_path="/content/tweetset.csv",
    turkish_path="/content/TurkishTweets.csv",
    out_path="/content/clean_tweets_merged.csv",
):
  df_main = pd.read_csv(main_path)
  df_turkish = pd.read_csv(turkish_path)

  df_tweetset = None
  for enc in ["utf-8", "utf-16", "cp1254", "latin1"]:
    try:
      df_tweetset = pd.read_csv(tweetset_path, encoding=enc)
      break
    except Exception:
      continue

  d1 = df_main[["tweet", "label"]].copy()
  d1["source"] = "tweets_labeled"

  d2 = (
      df_tweetset[["Paylaşım", "Tip"]]
      .rename(columns={"Paylaşım": "tweet", "Tip": "label"})
      .copy()
  )
  d2["label"] = (
      d2["label"]
      .astype(str)
      .str.strip()
      .str.lower()
      .map({"negatif": -1, "nötr": 0, "pozitif": 1})
  )
  d2 = d2.dropna(subset=["label"])
  d2["source"] = "tweetset"

  d3 = (
      df_turkish[["Tweet", "Etiket"]]
      .rename(columns={"Tweet": "tweet", "Etiket": "label"})
      .copy()
  )
  d3["label"] = (
      d3["label"]
      .astype(str)
      .str.strip()
      .str.lower()
      .map({"kızgın": -1, "korku": -1, "üzgün": -1, "mutlu": 1})
  )
  d3 = d3.dropna(subset=["label"])
  d3["source"] = "TurkishTweets"

  df_clean = pd.concat([d1, d2, d3], ignore_index=True)
  df_clean = df_clean.dropna(subset=["tweet", "label"]).copy()
  df_clean["tweet"] = df_clean["tweet"].astype(str)
  df_clean["label"] = df_clean["label"].astype(int)

  df_clean = df_clean.drop_duplicates(subset=["tweet"]).reset_index(drop=True)
  df_clean["clean_text"] = df_clean["tweet"].apply(full_clean)
  df_clean = df_clean[df_clean["clean_text"].str.len() > 0].reset_index(
      drop=True
  )

  df_clean.to_csv(out_path, index=False)
  return df_clean


if __name__ == "__main__":
  df_out = prepare_dataset()
  print("Son satır sayısı:", len(df_out))
  print(df_out["label"].value_counts().sort_index())
