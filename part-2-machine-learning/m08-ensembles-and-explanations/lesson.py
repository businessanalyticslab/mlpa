# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#M08) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m08-ensembles-and-explanations/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m08-ensembles-and-explanations/lesson.py)
#
# # Are more trees worth the wait?
#
# **M08 · Forests, boosting and importance**
#
# Operations can support a complex model only if it earns its place. Compare three candidates using the same bookings, folds and error costs.
#
# **Simulated data** · One booking known at reservation time. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#bookings). The setup recreates these rows offline.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M08.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m08)

# %%
# ## Why combine several imperfect trees?
#
# A small change in the bookings used for training can change a tree’s first split. That redirects every later question. If several trees make different mistakes, their average may be more stable. If they all depend on the same leaked field or unrepresentative sample, averaging preserves that problem.
#
# ### Bagging and the random forest
#
# Take a training set of 600 rows. Draw 600 times with replacement. Some bookings appear repeatedly and others are absent. Fit one tree to this bootstrap sample. Draw a new sample and train another. A particular row has probability (599/600) raised to 600 of never being drawn, roughly 37%. Predictions from trees that did not see that row can form an out-of-bag check when the sampling assumptions are appropriate.
#
# Random forests introduce a second source of diversity. At each split, consider a random subset of predictors. If lead time dominates the hotel data, this gives deposit and length of stay a chance to reveal additional structure. The class probabilities of the fitted trees are averaged. Adding more trees can stabilise that average, with diminishing returns. Leaf size still matters.
#
# ### Boosting works in sequence
#
# Start with one prediction for everybody. In squared-error regression, if a model predicts 25 minutes for a trip that takes 32, the remaining error is +7. A new shallow tree learns a correction for similar trips. If it suggests +5 and the learning rate is 0.2, update the prediction to 26. Repeat using errors from the updated model.
#
# For cancellation classification the corrections operate on scores. With logistic loss, a useful direction for a row is outcome minus predicted probability. A guest who cancelled despite a predicted risk of 0.10 supplies a signal of +0.90. A guest who stayed with the same prediction supplies −0.10. A tree groups similar signals, then the algorithm adjusts leaf contributions to improve the loss. Small steps usually require more rounds. Too many can fit noise.
#
# ### Choose a model the hotel can support
#
# Compare on identical folds. Report cost at an agreed policy, variability and prediction time. The lab records cross-validation runtime, which includes fitting. That is different from how long the booking screen waits for a single score. Measure both before making a service promise.
#
# **Interpretation check.** If shuffling prepaid status barely changes performance, ask whether another input substitutes for it. A permutation score measures how a fitted model uses a column given the other columns. It cannot predict how guests would behave if the hotel changed its deposit policy.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(85)
lead = rng.integers(1,121,1000)
prepaid = rng.binomial(1,.46,1000)
nights = rng.integers(1,9,1000)
z = -2.4 + .029*lead - 1.2*prepaid + .7*(nights>5)
df = pd.DataFrame(dict(lead=lead,prepaid=prepaid,nights=nights,
                       cancelled=rng.binomial(1,1/(1+np.exp(-z)))))
print(df.head().to_string(index=False))

# %%
# ## 01 / Choose competitors
# A random forest trains trees on resampled observations and random subsets of features, then averages predictions. Gradient boosting builds a sequence of small trees. Each new tree follows the loss gradient to repair the ensemble’s current errors. Learning rate controls the size of each correction.

# %%
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix
from time import perf_counter
X = df[["lead","prepaid","nights"]].iloc[:800]
y = df.cancelled.iloc[:800]
models = {"Tree":DecisionTreeClassifier(max_depth=3,random_state=8),
          "Forest":RandomForestClassifier(n_estimators=80,min_samples_leaf=8,random_state=8),
          "Boost":GradientBoostingClassifier(n_estimators=60,max_depth=2,random_state=8)}
folds = list(StratifiedKFold(5,shuffle=True,random_state=8).split(X,y))
print([len(test) for train,test in folds])

# %%
# ### Compare ensemble mechanisms
#
# |Step|Forest|Boosting|
# |---|---|---|
# |First|Fit a resampled tree|Start from a constant score|
# |Next|Fit another randomised tree|Reduce the current loss|
# |Predict|Average class probabilities|Add corrections then transform|
#
# Averaging the votes 0.2, 0.7, 0.9 gives 0.6. In boosting a score of 0.2 plus a correction of 0.7 at learning rate 0.1 becomes 0.27 before the probability transformation.

# %%
# ## 02 / Compare like with like
# Every row gets one prediction from a model trained without it. A missed cancellation costs ₹120 and a false alert costs ₹40 in this illustrative comparison. All candidates use their default classification threshold. Timings depend on your machine.

# %%
rows = []
for name,model in models.items():
    start = perf_counter()
    p = cross_val_predict(model,X,y,cv=folds)
    tn,fp,fn,tp = confusion_matrix(y,p).ravel()
    rows.append([name,fp,fn,40*fp+120*fn,round(perf_counter()-start,3)])
scores = pd.DataFrame(rows,columns=["name","FP","FN","INR","seconds"])
print(scores)

# %%
# ## 03 / Challenge the winning model
# Permutation importance shuffles one feature and measures how much predictive quality falls. Here we inspect average precision on the last 200 bookings. This metric summarises ranking across thresholds. It differs from the fixed-threshold cost used to choose a candidate.

# %%
from sklearn.inspection import permutation_importance
winner = models[scores.loc[scores.INR.idxmin(),"name"]].fit(X,y)
test = df.iloc[800:]
imp = permutation_importance(winner,test[X.columns],test.cancelled,
    scoring="average_precision",n_repeats=15,random_state=8)
plt.barh(X.columns,imp.importances_mean,xerr=imp.importances_std)
plt.xlabel("Drop in average precision after shuffling")
plt.title("Which signals does the selected model rely on?")
plt.tight_layout()
plt.show()
print("Final accuracy",winner.score(test[X.columns],test.cancelled))

# %%
# Correlated inputs can replace one another, shrinking their individual importance. A large bar identifies predictive reliance. It cannot tell management what would happen if a deposit policy changed.

# %%
# ## Reading the result
# Boosting has the lowest illustrative cost, ₹20,360. Its ₹1,080 advantage over the tree depends on the error prices.

# %%
# ## In class · 15 minutes
# Repeat cross-validation on the development rows for 10, 40 and 100 trees. Compare the same folds and report the extra seconds per ₹100 of cost reduction where an improvement exists. Leave the final batch alone.
#
# **Exit question** · Why reuse fold assignments? Choose between “To hold case difficulty constant” and “To make every tree identical”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m08-ensembles-and-explanations/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
