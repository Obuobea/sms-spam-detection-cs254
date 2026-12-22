"""O1 - Download, clean and split the UCI SMS Spam Collection (80/20, stratified).

Run:  python 01_data_prep.py
If the download is blocked, manually download the zip from
https://archive.ics.uci.edu/dataset/228/sms+spam+collection
and put the file 'SMSSpamCollection' inside the data/ folder.
"""
import io
import os
import urllib.request
import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = "data"
RAW_PATH = os.path.join(DATA_DIR, "SMSSpamCollection")
URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SEED = 42


def download_if_needed():
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(RAW_PATH):
        return
    print("Downloading UCI SMS Spam Collection ...")
    with urllib.request.urlopen(URL) as resp:
        z = zipfile.ZipFile(io.BytesIO(resp.read()))
    z.extract("SMSSpamCollection", DATA_DIR)


def main():
    download_if_needed()
    df = pd.read_csv(RAW_PATH, sep="\t", header=None, names=["label", "text"],
                     encoding="utf-8")
    print(f"Raw messages: {len(df)}")
    print(df["label"].value_counts().to_string())

    # Clean: strip whitespace, drop empty rows and exact duplicates
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    before = len(df)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicates -> {len(df)} messages left")

    df["y"] = (df["label"] == "spam").astype(int)  # spam = 1

    train, test = train_test_split(
        df, test_size=0.20, stratify=df["y"], random_state=SEED
    )
    train.to_csv(os.path.join(DATA_DIR, "uci_train.csv"), index=False)
    test.to_csv(os.path.join(DATA_DIR, "uci_test.csv"), index=False)

    print(f"\nTrain: {len(train)} (spam {train['y'].mean():.1%})")
    print(f"Test : {len(test)} (spam {test['y'].mean():.1%})")
    print("Saved data/uci_train.csv and data/uci_test.csv")


if __name__ == "__main__":
    main()
