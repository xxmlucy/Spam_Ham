<div align="center">

# Spam/Ham Email Classifier

Feature engineering and logistic regression to tell spam from ham (non-spam) email

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Course](https://img.shields.io/badge/UC%20Berkeley-Data%20100-003262)

<img src="docs/images/word_proportions_spam_vs_ham.png" alt="Proportion of spam vs ham emails containing selected words" width="520">

</div>

## Overview

A binary email classifier built as Project 2 for UC Berkeley's Data 100 (Principles and Techniques of Data Science), Spring 2022. **Part A** builds a bag-of-words feature function, fits a baseline logistic regression, and evaluates it with accuracy, precision, recall, and false-alarm rate. **Part B** is open-ended: I engineered my own features from email bodies and subjects. The final model reached **91.5% validation accuracy**, up from 75.8% training accuracy for the 5-word baseline. The data is 8,348 labeled emails from the SpamAssassin public corpus.

## Highlights

- `words_in_texts`: a vectorized function that turns emails into binary word-presence features
- Compared classifier metrics to a "zero predictor" baseline to show why accuracy alone can mislead
- Added custom count features with regex: `!`, `?`, `$`, capital letters in the subject, and `Re:` / `Fw:` in the subject
- Chose features with a correlation heatmap and validation accuracy, and dropped features that hurt it (digit counts, `#`, and words like `company` and `business`)
- Plotted an ROC curve to show the trade-off between false positives and false negatives

## Results

| Model | Features | Train accuracy | Validation accuracy |
| --- | --- | --- | --- |
| Zero predictor (always "ham") | — | 74.5% | — |
| Baseline logistic regression | 5 words (`drug`, `bank`, `prescription`, `memo`, `private`) | 75.8% | — |
| **My model** | 19 words/phrases + 5 regex count features | **90.4%** | **91.5%** |

All numbers come from the notebook outputs. The baseline barely beats predicting "ham" every time; per my Part A answer, it produced 122 false positives and 1,699 false negatives on the training set. The final model's test-set predictions were submitted to the course autograder, and that score is not recorded in the notebook.

| Feature correlation heatmap | ROC curve (final model, training set) |
| --- | --- |
| ![Heatmap](docs/images/feature_correlation_heatmap.png) | ![ROC curve](docs/images/roc_curve.png) |

The words that helped validation accuracy most were `gift`, `http`, `html`, `pay`, and `click`. Among the count features, the number of `?` characters and `Re:` / `Fw:` in the subject helped most.

## Approach

1. **Cleaning:** lowercase the email text and fill missing subjects. The labeled data is split 90/10 into train and validation sets.
2. **Features:** binary word indicators plus regex counts in the body or subject, assembled by `construct_X_df`.
3. **Model:** scikit-learn `LogisticRegression` (lbfgs).
4. **Evaluation:** training and validation accuracy, a confusion-matrix analysis, and an ROC curve built by sweeping 100 classification thresholds.

## Project Structure

```
.
├── notebooks/
│   ├── proj2a_feature_engineering_logistic_regression.ipynb   # Part A: features, baseline, metrics
│   └── proj2b_custom_spam_classifier.ipynb                    # Part B: custom features, ROC
├── docs/images/      # plots extracted from the notebooks
├── archive/          # stray macOS .DS_Store from the original upload
└── README.md
```

## Getting Started

The notebooks read the course-provided `spam_ham_data.zip` (containing `train.csv` and `test.csv`), which is **not included** here. Part A also displays a course image from `images/training_conditional_proportions.png`. Place these in `notebooks/` next to the notebooks. The saved outputs let you read the analysis without them.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook notebooks/
```

Part A's first cell installs the optional `iwut` extension. The autograder cells (`otter`, `grader.check(...)`) need the course's test files and can be skipped.

## Tech Stack

Python, Jupyter, pandas, NumPy, scikit-learn, Matplotlib, seaborn

## Acknowledgments

Built for **UC Berkeley Data 100: Principles and Techniques of Data Science** (Spring 2022). The project skeleton, questions, dataset (from the SpamAssassin public corpus), and autograder tests were provided by the course staff. I wrote the solution code, the custom feature set, and the written answers. The classmates I discussed the project with are credited at the top of each notebook.
