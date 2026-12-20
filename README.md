# 87.5% on adult income: trees still beat a neural net on tabular data

Day 25 of my daily AI project challenge.

UCI Adult predicts whether a person earns more than $50K from 14 census columns. 32,561 rows
in the official training file, 16,281 in the official test file, 24.1% positive in train and
23.6% in test.

I held out 10% of the training file (3,256 rows) as a validation split, chose every
hyperparameter there, locked the configurations, and then scored the official test file once.

Gradient boosting reaches **87.49%** on test. A PyTorch MLP with learned embeddings for the
categorical columns reaches **85.55%**, 1.9 points behind, and only 0.2 points ahead of plain
logistic regression.

## Results

| Model | Validation | Test accuracy | Test ROC-AUC |
|---|---|---|---|
| majority class | - | 76.38% | - |
| logistic regression (one-hot) | 84.83% | 85.33% | 0.9059 |
| MLP with categorical embeddings | 85.32% | 85.55% | 0.9085 |
| random forest (300 trees) | 85.57% | 86.47% | 0.9159 |
| **histogram gradient boosting** | **86.18%** | **87.49%** | **0.9273** |

## Protocol, stated plainly

- The train/validation split is a fixed 90/10 draw of the official training file at seed 0;
  `val_rows` in `results.json` records its size (3,256).
- Every hyperparameter was chosen on that validation split: logistic regression C in {0.1, 1},
  gradient boosting learning rate 0.1 with 31 or 63 leaves, random forest with 300 trees,
  MLP hidden size in {64, 128}. The chosen values are in `results.json` under each model's
  `config`.
- The official test file was scored once per locked configuration. Nothing was re-tuned after
  seeing test accuracy.

## Setup, exactly as run

- Features: 6 numeric columns (standardised, missing values filled with the training median)
  and 8 categorical columns. Trees and the MLP use ordinal codes plus standardised numerics;
  logistic regression uses one-hot columns built from vocabularies fitted on train only.
- Gradient boosting: `HistGradientBoostingClassifier`, learning rate 0.1, 31 leaves, 200
  iterations.
- Random forest: 300 trees, `min_samples_leaf=3`.
- MLP: embedding of size 8 per categorical column, concatenated with the 6 numerics, then
  64 hidden units, ReLU, dropout 0.1, one logit. AdamW lr 1e-3, weight decay 1e-4, batch 256,
  30 epochs, BCE loss. 9,649 parameters.
- One CPU core, seed 0, scikit-learn 1.7.2, torch 2.14.1.

## What the experiment says

- **Trees still win on this table.** Gradient boosting is 1.9 points ahead of the neural net
  and 1.0 point ahead of a random forest, on identical features.
- **The neural net landed where the literature says it often does: between logistic
  regression and a random forest.** 85.55% against 85.33% for logistic regression is 0.2
  points, which is inside the noise of a single seed.
- **The whole model-choice range is small.** From logistic regression to gradient boosting is
  2.2 points. On this dataset the features and the encoding matter more than which model you
  pick.
- **The baseline is strong.** Always predicting "under 50K" is 76.38% accurate, so accuracy
  alone flatters every model here; ROC-AUC separates them more clearly (0.9059 to 0.9273).
- **Caveats.** One dataset, one seed, one validation split. The MLP got 30 epochs and two
  hidden sizes of tuning while the trees got a two-point grid, so the comparison is fair on
  effort but not exhaustive. Read this as "trees are the better default on this kind of table",
  not as "neural nets cannot do tabular data".

## Reproduce

```bash
pip install -r requirements.txt
python tabular.py sklearn   # validation grid + locked test scores for logreg, RF, GBM
python tabular.py mlp       # embedding MLP: validation grid, then the locked test score
python make_demo.py
```

Data comes from UCI (`adult.data` and `adult.test` in `data/`).

One small AI project every day. Tomorrow: another one.

`#AI #MachineLearning #Python #100DaysOfCode #DataScience #TabularData`
