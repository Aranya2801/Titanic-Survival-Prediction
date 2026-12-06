"""Loading the passenger list.

I use titanic3 (Harrell / Vanderbilt), which has all 1,309 passengers with a
known outcome. The Kaggle competition is a subset of the same list: its 891
"train" rows plus 418 "test" rows whose labels Kaggle keeps hidden. Because
titanic3 has those labels, I can rebuild the exact Kaggle split and score
models on the 418 hidden rows directly (see experiments/03_kaggle_split.py).
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# `boat` and `body` were recorded after the sinking. A passenger with a lifeboat
# number survived and one with a body number did not, so either column gives
# the answer away. They are dropped before any modelling (experiment 02 shows
# what happens if you forget).
LEAKY_COLUMNS = ["boat", "body"]


def load_titanic3(path=None, keep_leaky=False):
    path = Path(path) if path else DATA_DIR / "titanic3.csv"
    df = pd.read_csv(path)
    df = df.dropna(how="all").reset_index(drop=True)
    df["survived"] = df["survived"].astype(int)
    df["pclass"] = df["pclass"].astype(int)

    # ticket group size comes from the passenger manifest, not from outcomes,
    # so computing it over all 1,309 rows does not leak labels
    df["ticket_size"] = df.groupby("ticket")["ticket"].transform("size")
    df["surname"] = df["name"].str.split(",").str[0].str.strip()

    if not keep_leaky:
        df = df.drop(columns=LEAKY_COLUMNS + ["home.dest"])
    return df


def kaggle_split(df, kaggle_train_csv=None):
    """Return a boolean mask that marks the 891 Kaggle training passengers.

    Matching is done on (name, ticket). If the Kaggle train.csv is not around,
    a list of names shipped in data/ is used instead.
    """
    if kaggle_train_csv is None:
        kaggle_train_csv = DATA_DIR / "kaggle_train_keys.csv"
    keys = pd.read_csv(kaggle_train_csv)
    keys = keys.rename(columns={"Name": "name", "Ticket": "ticket"})
    keyset = set(zip(keys["name"], keys["ticket"].astype(str)))
    mask = np.array([(n, str(t)) in keyset for n, t in zip(df["name"], df["ticket"])])
    return mask


def xy(df):
    return df.drop(columns=["survived"]), df["survived"].to_numpy()
