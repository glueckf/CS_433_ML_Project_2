# Policy-learning methods

This note summarizes the four ways we learn to choose an action for a
context. A context is one forecasting question answered by one base model;
the available actions are direct execution and the two routed budgets.

Let $i$ denote a context, $a$ an action, $b_{i,a}$ its observed Brier
score, and $c_{i,a}$ its observed agent cost as recorded in the dataset. For a
cost penalty $\lambda$, define the training loss

$$
L_{i,a}(\lambda) = b_{i,a} + \lambda c_{i,a}.
$$

The penalty is measured in Brier points per USD, since `agent_cost` is in USD.
Context features $x_i$ and known action attributes are available when the
policy makes its choice; outcomes for the action being considered are not.

Each method has its own file in `mlproject/methods/`. Every `fit_*` function
takes the same three choices as arguments:

- `new_features`: whether $x_i$ is only the CSV columns (A) or also the
  columns we built ourselves (A\*). `build_features` in `mlproject/features.py`
  is the only place that decides this.
- `estimator`: which model type learns the target, such as `"ridge"` or
  `"random_forest"`. `mlproject/estimators.py` builds them.
- `settings`: overrides for that model's defaults, for example
  `{"max_depth": 4}`. Cross-validation uses this to try model sizes.

## 1. Outcome modeling (`outcome.py`)

Train two regressors on context-action rows: one predicts Brier score and one
predicts agent cost:

$$
\hat b_{i,a}=f_b(x_i,a),\qquad
\hat c_{i,a}=f_c(x_i,a).
$$

For a chosen $\lambda$, select the action minimizing
$\hat b_{i,a}+\lambda\hat c_{i,a}$. This method predicts the two outcomes
directly, then combines them at decision time.

With `per_option=True`, $f_b$ and $f_c$ are one model per option instead of
one shared model. For ridge this matters. A shared linear model adds the same
amount to every context's Brier per option, so at $\lambda=0$ it always picks
the same option.

## 2. Incremental modeling (`incremental.py`)

Direct execution happens before routing, so its cost $c_{i,0}$ is already
known. Train a model for direct Brier and two models for the routed changes
relative to direct:

$$
\hat b_{i,0}=f_0(x_i,0),\qquad
\widehat{\Delta b}_{i,a}=g_b(x_i,a),\qquad
\widehat{\Delta c}_{i,a}=g_c(x_i,a).
$$

For direct execution, use $(\hat b_{i,0},c_{i,0})$. For a routed action, use

$$
\left(\hat b_{i,0}+\widehat{\Delta b}_{i,a},\;
c_{i,0}+\widehat{\Delta c}_{i,a}\right).
$$

Then select the action with the lowest penalized predicted loss. Learning
changes relative to the shared direct baseline can focus the routed models on
the effect of routing.

## 3. Pairwise ranking (`pairwise.py`)

For each pair of actions $(a,b)$, create a training label indicating
whether $a$ has the lower observed penalized loss $L_{i,a}(\lambda)$. Ties
favor the cheaper action. A classifier estimates the chance that each action
wins a pair. The score for an action is one minus its average pairwise win
rate:

$$
s_{i,a}=1-\frac{1}{|A|-1}\sum_{b\ne a}
  P(a\text{ wins against }b\mid x_i,a,b).
$$

Choose the action with the lowest score. These scores are ranking surrogates,
not calibrated Brier predictions. The pair labels already use the model's
training $\lambda$, so train a separate pairwise model for each penalty and
select with $\lambda=0$ on its scores.

## 4. Cost-sensitive classification (`best_option.py`)

For each context, create one action label from the action with the lowest
observed penalized loss:

$$
a_i^*(\lambda)=\arg\min_{a\in A} L_{i,a}(\lambda).
$$

Train a context-only classifier to predict this label. At decision time,
choose the action with the highest predicted class probability. The returned
scores encode those probabilities as $1-P(a_i^*=a\mid x_i)$, with zero cost;
they are ranking surrogates, not outcome predictions. As with pairwise
ranking, each $\lambda$ needs its own trained classifier, and its scores
should be selected with $\lambda=0$.

## General note on class weighting

The classification pipelines use `class_weight="balanced"`. This gives more
weight to rare training labels and less weight to common labels, which can
help prevent the classifier from favoring only the most frequent action or
pairwise outcome. It changes the effective fitting tradeoff from treating
every training row equally to weighting classes inversely by frequency. In
particular, the resulting probabilities are ranking signals rather than
calibrated estimates of the original label frequencies; consider this when
interpreting results and explain the choice in the report.
