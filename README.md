# Sleep Disorder Prediction

Predicting whether a person has a sleep disorder (sleep apnea or insomnia)
from lifestyle and health measures, comparing six machine learning models in
R with tidymodels. Originally my final project for PSTAT 231 (graduate
Statistical Machine Learning) at UCSB, Spring 2024; revisited and corrected
in 2026.

**Read the report:** download and open `final_project.html` in a browser.

## The question

Can everyday measures such as sleep duration, stress, physical activity, BMI
category and blood pressure predict whether someone has a sleep disorder?

## Data

[Sleep Health and Lifestyle Dataset](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset)
from Kaggle (`data/sleep_health.csv`, 374 rows, 13 columns). The dataset's
creator describes it as **synthetic, made for illustrative purposes**, so the
results are a demonstration of a modeling workflow, not medical findings.

## What I did

1. Cleaned the data: standardized BMI labels, split blood pressure into
   systolic and diastolic, and grouped it into clinical categories.
2. **Removed 242 duplicate rows (65% of the data)**, leaving 132 unique people.
3. Split 75% train / 25% test, stratified by outcome, with 10-fold
   cross-validation on the training set.
4. Tuned and compared logistic regression, LDA, lasso, a decision tree, a
   random forest and k-nearest neighbors by cross-validated ROC AUC.
5. Evaluated the best model on the held-out test set, then repeated the split
   20 times to see how stable the result is.

## Results

| | ROC AUC | Accuracy |
|---|---|---|
| Random forest, cross-validation (best model) | 0.87 | — |
| Random forest, average over 20 train/test splits | 0.81 | 79.7% |
| Always guessing "no disorder" | — | about 56% |

Random forest and k-nearest neighbors were essentially tied in
cross-validation (0.87 vs. 0.86), within one standard error.

### Can it do better?

17 people in the data have identical measurements but different diagnoses,
so **no model can exceed 87.1% accuracy** on this data. A comparison with
10-fold cross-validation repeated 5 times shows:

| Version | ROC AUC | Accuracy |
|---|---|---|
| Random forest, blood pressure as categories | 0.79 | 84% |
| Random forest, blood pressure as numbers | 0.83 | 84% |
| Logistic regression, only 5 predictors | 0.84 | 82% |
| Best possible (data limit) | — | 87.1% |

Accuracy is already near the limit. The useful improvement was keeping blood
pressure numeric, and a simple 5-predictor logistic regression matches the
random forest while being much easier to explain.

## One analytical choice

Removing duplicates before splitting. With duplicates kept, most test rows
were copies of training rows, so the model was graded on people it had
already seen. That inflated the original results to 0.95 ROC AUC and 91.5%
accuracy.

## One limitation

The data is small and synthetic. With only 34 people in a test set, a single
test score can swing widely (from 0.69 to 0.94 ROC AUC across 20 splits), so
results are reported as an average over many splits.

## Run it

Requires R (4.1 or later).

```r
install.packages(c("tidyverse", "tidymodels", "janitor", "discrim", "glmnet",
                   "ranger", "kknn", "rpart.plot", "corrplot", "rmarkdown"))
rmarkdown::render("final_project.Rmd")
```

Rendering trains all six models and takes under a minute.

## 2026 updates

The first commit in this repository is the original 2024 submission. Changes
since then:

- Removed duplicate rows before splitting (the original's test set was
  mostly copies of training rows).
- Compared models with cross-validation instead of training-set scores.
- Gave the random forest 500 trees (the original tuned it with only 2 to 10)
  and made the "lasso" a true lasso.
- Evaluated with `last_fit()` on the test set and added a 20-split stability
  check and a confusion matrix.
- Added a "Can We Do Better?" section: the accuracy ceiling set by
  conflicting labels, numeric blood pressure, and a simpler model.
- Replaced example predictions from the training data with people from the
  test set.
- Noted that the data is synthetic, fixed file paths so the report runs
  anywhere, and removed unused packages and the saved model files.
