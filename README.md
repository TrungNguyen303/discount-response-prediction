# 🛍️ Predicting Which Customers Respond to Discounts

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)

**Research question:** *Which customer profiles are most likely to be influenced by discounts?*

Data Mining course project comparing **logistic regression** and a **decision tree** on the
Kaggle *Customer Shopping Trends* dataset. Both models predict whether a purchase used a discount
from customer demographics and shopping behavior.

**Team:** Trung Nguyen Van · Tran Thi Nhung · Trang Thi Van Le

📓 [Decision tree notebook](decision_tree.ipynb) · 📑 [Presentation slides (PDF)](slides.pdf)

## Results at a glance

| Model | Test accuracy | AUC | Precision / recall: "No" | Precision / recall: "Yes" |
|---|:---:|:---:|:---:|:---:|
| Logistic regression | 74% | 0.74 | 1.00 / 0.53 | 0.64 / 1.00 |
| Decision tree (depth 3) | **74.4%** | | 1.00 / 0.53 | 0.64 / 1.00 |

Decision tree training accuracy is 75.2%, so it barely overfits. The logistic regression figures
come from the slides; its notebook isn't in this repo.

## Data

*Customer Shopping Trends Dataset* by Bhadra Mohit on Kaggle: **3,900 purchases**, 19 variables.

| Role | Variables |
|---|---|
| **Target** | `Discount Applied` (Yes / No) |
| Demographics | `Age`, `Gender` |
| Purchase | `Category`, `Purchase Amount (USD)`, `Review Rating` |
| Behavior | `Previous Purchases`, `Frequency of Purchases` |

Categorical variables are one-hot encoded, and the data is split 70 / 30 into train and test
sets (`random_state=42`, giving 1,170 test rows). The CSV isn't included: download it from Kaggle
and save it as `data/shopping_trends.csv`.

## Decision tree

<p align="center">
  <img src="images/decision_tree.png" alt="Depth-3 decision tree: the root splits on Gender_Male; all 912 female customers fall in a pure 'No' leaf and every male branch predicts 'Yes'" width="900">
</p>

<p align="center">
  <img src="images/confusion_matrix.png" alt="Confusion matrix: 336 true No, 299 No predicted as Yes, 0 Yes predicted as No, 535 true Yes" width="42%">
  <img src="images/feature_importance.png" alt="Feature importance bar chart dominated by Gender_Male at about 0.98" width="56%">
</p>

## Key finding: it all comes down to gender

The tree's first split explains nearly everything:

- **All 912 female customers** in the training data have **no discount** (a pure leaf).
- **Every branch for male customers predicts "Yes"**, so the deeper splits on
  `Previous Purchases` and `Purchase Amount` never change the prediction.

The model therefore boils down to one rule, **"male → discount"**. That explains the numbers:

| What you see | Why |
|---|---|
| `Gender_Male` importance about 0.98 | It's the only split that changes predictions |
| Precision 1.00 for "No" | Only women are predicted "No", and none of them used a discount |
| Recall 1.00 for "Yes" | Every discount user is male, so all of them are caught |
| Precision 0.64 for "Yes" | Only about 63% of male purchases used a discount |
| The 299 errors | Male purchases without a discount |

Logistic regression finds the same thing: `Gender_Male` has by far the largest coefficient, and
purchase frequency has only a modest effect.

**What this means:** in this dataset, discounts appear only on purchases by men. That is most
likely how the (synthetic) Kaggle data was generated, not a real behavioral effect. Age,
spending and review ratings add almost nothing. Applied to real data, the conclusion "target
discounts at men" should be checked for **sampling bias** before anyone acts on it.

## Model comparison

| | Logistic regression | Decision tree |
|---|---|---|
| Relationships | Linear in the log-odds | Non-linear, captures interactions |
| Preprocessing | Encoding and feature scaling | Encoding only (no scaling needed) |
| Interpretability | Coefficients | Explicit if-then rules |
| Here | Same accuracy (74%) | Same accuracy (74.4%), clearer about *why* |

## Run it

```bash
pip install pandas scikit-learn matplotlib jupyter
# download shopping_trends.csv from Kaggle into data/
jupyter notebook decision_tree.ipynb
```

## Next steps

- Test whether the gender pattern holds in real retail data.
- Drop `Gender` and see which behavioral signals remain.
- Try random forests or gradient boosting to capture weaker interactions.
