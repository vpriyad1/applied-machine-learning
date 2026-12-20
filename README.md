# Applied Machine Learning

Fourteen assignments in supervised learning, ensembles, unsupervised methods, reinforcement learning and neural networks — written to find out where the standard recipe breaks, not to reproduce it.

Five of the fourteen ended with the headline metric being thrown out. That is the thread running through this repository: a number that looks good is a hypothesis, not a result.

| | Work | What the measurement showed |
|:--|:--|:--|
| 1 | [When the metric is measuring the wrong thing](#1--when-the-metric-is-measuring-the-wrong-thing) | 0.9999 accuracy at **0.0000 recall**; 44% of a classifier's signal in one leaked token |
| 2 | [Reaching a theoretical ceiling](#2--reaching-a-theoretical-ceiling) | Q-learning at **94.2%** against a provable **94.0%** maximum — and 0.8% without masking |
| 3 | [Where the textbook answer was wrong](#3--where-the-textbook-answer-was-wrong) | Soft voting **0.357 below chance**; bagging cannot fix bias; dropout *raised* CV variance |
| 4 | [Implementing the method, not calling it](#4--implementing-the-method-not-calling-it) | Backprop extended to a second hidden layer by hand: 94.20% → **97.08%** on MNIST |
| 5 | [Encoding decides what a model can represent](#5--encoding-decides-what-a-model-can-represent) | One-hot **cannot accept** an unseen category; numeric can, and extrapolates |
| 6 | [External validation](#6--external-validation) | Kaggle leaderboard **0.78229** against local CV 0.8294 |

scikit-learn, PyTorch, pandas, mlxtend. Datasets are not committed — each notebook names its source.

---

## 1 · When the metric is measuring the wrong thing

Five separate assignments produced a strong number that turned out to be an artifact.

**Network intrusion detection** (CIC-IDS2017, 2.8M flows). The Infiltration class reached **0.9999 accuracy and 0.0000 recall** — 36 positives in 2.8 million rows, so a model that predicts "benign" for every flow scores 99.99% and detects nothing. In an intrusion-detection system that is the only outcome that matters.

The same dataset produced a second artifact: `dport_http` carried 0.9554 feature importance, which is a single split on destination port 80. The model had learned the port number, not the attack.

**Fake news classification.** One token held 44% of total feature importance — a wire-service name appearing in the real-news source and almost never in the fake-news source. The classifier was identifying the publisher.

**Credit card fraud.** 99.83% of transactions are legitimate, so the majority-class baseline is 99.83%. Any accuracy figure below that is worse than predicting nothing at all.

**Suicide-rate classification.** The target was derived from a feature still present in the input — label leakage, which inflates every metric and cannot be detected from the score alone.


The pattern: accuracy is the wrong metric under class imbalance, feature importance exposes leakage that cross-validation does not, and a baseline has to be computed before any score can be interpreted.

Notebooks: `leakage-and-metrics/`, `imbalanced-data/`

## 2 · Reaching a theoretical ceiling

Q-learning agent for Nim, with a solved-game benchmark — optimal play is known from the binary XOR of the pile sizes, so the maximum achievable win rate can be computed rather than guessed. For the starting configuration used, a perfect player wins **94.0%** of games against a random opponent.

Final agent: **94.2%**.

The ablation is the more informative result:

| Configuration | Win rate |
|:--|--:|
| Q-learning alone | 60.6% |
| + negamax opponent during training | **0.8%** |
| + invalid-action masking | 84.2% |
| + reward shaping | **94.2%** |
| *Theoretical maximum* | *94.0%* |

Training against a perfect opponent **collapsed** performance to 0.8% — the agent loses every game, receives no positive reward, and learns nothing. The standard advice to train against a strong opponent fails when the opponent is strong enough to eliminate the reward signal entirely.

Action masking recovered it. Without masking, the agent spends most of its episodes proposing moves that do not exist.

Notebook: `reinforcement-learning/`

## 3 · Where the textbook answer was wrong

**Bagging cannot fix bias.** Bagging 100 copies of a depth-1 decision stump on a nonlinear problem improved accuracy by under a point. Averaging reduces variance; a stump's error is bias, and no number of stumps addresses it. The same experiment with depth-10 trees — high variance, low bias — behaved as the textbook describes.

**Soft voting can score below chance.** At a subsample ratio of 0.005 (about four rows per member), an SVC ensemble scored **0.357 below random guessing**. Each member is fit on a handful of rows, becomes confidently wrong, and soft voting weights confidence. A hundred confidently wrong members average to a worse answer than one, which is the failure mode majority voting would have survived.

**Dropout raised cross-validation variance.** Predicted: dropout regularizes, so fold-to-fold variance should fall. Measured: σ = 0.0686 with dropout against 0.0402 without — a 71% *increase*. Dropout adds stochasticity to training, and on a small dataset that noise exceeds the regularization benefit. The prediction is recorded in the notebook before the result, and it was wrong.

Notebooks: `ensembles/`, `computer-vision/`

## 4 · Implementing the method, not calling it

**Pearson's r without numpy.** `mean()`, `std()` and `corr()` written with explicit loops, then used to build an 8×8 correlation matrix. Largest disagreement with `DataFrame.corr()` across all 64 entries: **2.55 × 10⁻¹⁵**.

The matrix found the result that mattered — every predictor correlates with every other (GRE–TOEFL 0.827, GRE–CGPA 0.826, TOEFL–CGPA 0.811). Seven predictors, but not seven independent pieces of evidence. `Research` is the exception at 0.408–0.563, making it the most *independently* useful feature despite the weakest correlation with the target.

**Bagging by hand.** `ensemble_fit()` trains 100 classifiers on independent row subsamples; `ensemble_predict()` combines them by summing `predict_proba` and taking `argmax`. Two guards were required to reach a 0.005 subsample ratio: a floor on sample size, and redrawing until both classes appear, since `fit()` rejects a single-class subsample and at four rows that happens constantly.

**Backpropagation extended to a second hidden layer.** A supplied single-hidden-layer MLP was extended by hand. The work is in the backward pass — the error term is carried back through the extra layer by applying the same equation recursively, each layer's delta being the next layer's delta projected through that layer's weights and gated by the local sigmoid derivative.

On MNIST, every other setting held fixed:

| Architecture | Final cost | Train | Test |
|:--|--:|--:|--:|
| 1 hidden layer (20) | 16,894 | 95.75% | 94.20% |
| 2 hidden layers (20, 20) | 9,507 | 97.63% | 95.15% |
| 2 hidden layers (50, 25) | 2,908 | 99.58% | **97.08%** |

The middle row is the controlled comparison: same hyperparameters, same epochs, one extra layer, just under a point for it. Widening was worth considerably more than deepening at this scale. A third hidden layer would need no new mathematics — only another repetition of the same line.

Notebooks: `foundations/correlation-from-scratch.ipynb`, `ensembles/`, `neural-networks/`

## 5 · Encoding decides what a model can represent

One-hot and numeric encodings of the same three categorical variables: 14 coefficients and test R² 0.3014 against 6 coefficients and R² 0.2877 — fewer than half the parameters for 1.4 points of R².

The decisive case was a prediction request for a generation absent from the training data. **The one-hot model cannot accept that input at all** — there is no column for it and no way to create one. The numeric model treats birth year as a number, so an unseen year is just another value, and it extrapolates.

That is the real argument for numeric encoding, and it carries its own caution: nothing in the data supports extending a linear fit past the observed range, and the query was demographically impossible anyway. The model returns a number without complaint. Encoding determines what can be *asked*, not whether the answer means anything.

Notebook: `foundations/regression-encoding-comparison.ipynb`

## 6 · External validation

The Titanic assignment ended in a Kaggle submission — the only result here scored by someone other than me. Five-fold cross-validation on the training data: 0.8294. Public leaderboard: **0.78229**.

The five-point drop is the point. Cross-validation on 891 rows is optimistic, and the gap between a local score and one measured elsewhere is exactly the quantity every other number in this repository is silently exposed to.

The submitted model was a depth-limited random forest, chosen because the *unlimited*-depth forest scored worst of four candidates (0.8103 against 0.8294) — the expected overfitting result at this sample size. Age was imputed by extracted title rather than globally: median age for "Master" is 3.5 years against 30 for "Mr", and a single global median would have assigned adult ages to every child with a missing value.

Notebook: `foundations/titanic-kaggle.ipynb`

---

## Also here

**Association rules on text** — Apriori and FP-Growth over *Alice's Adventures in Wonderland*, 1,653 sentences as transactions across a 2,656-word vocabulary. Ranked by lift rather than support, the top rules recover actual phrases from the text (`kid → gloves, white`, lift 330.6). Support alone ranks `{Alice, said}` first, which is true and uninformative. — `neural-networks/`

**Unsupervised anomaly detection** — k-means and DBSCAN, with `eps` chosen from the elbow of a sorted k-distance plot rather than by search. A depth-2 decision tree then separated the clusters at 100% accuracy, confirming the structure was real and not an artifact of the distance metric. — `unsupervised/`

**Image classification** — dense network 58.87%, CNN 82.63% on the same six-class scene dataset. The 24-point gap is convolution exploiting spatial locality that a flattened dense layer discards. — `computer-vision/`

---

Vedangi Priyadarshini · M.S. Bioinformatics, Johns Hopkins University
