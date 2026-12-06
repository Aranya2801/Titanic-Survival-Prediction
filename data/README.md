# Data

**titanic3.csv** is the passenger list compiled by Thomas Cason from the
Encyclopedia Titanica and distributed by Frank Harrell (Vanderbilt University,
Department of Biostatistics). 1,309 passengers, all with a known outcome.
The crew is not included. The original file used old Mac line endings; this
copy was converted to plain CSV, nothing else changed.

| column | meaning |
|---|---|
| pclass | ticket class (1, 2, 3) |
| survived | 1 = survived |
| name, sex, age | age in years, fractional for infants, missing for 263 people |
| sibsp, parch | siblings/spouses and parents/children aboard |
| ticket, fare, cabin, embarked | fare is per ticket, not per person |
| boat, body | lifeboat number / body recovery number. **Recorded after the sinking. Not used as features.** |
| home.dest | home or destination |

**kaggle_train_keys.csv** holds the name and ticket of the 891 passengers in
the Kaggle competition's `train.csv`. It is only used to rebuild the Kaggle
train/test split in experiment 3.
