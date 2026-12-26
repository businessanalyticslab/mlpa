# Python cell script · M09 · K-means and RFM
# https://businessanalyticslab.github.io/mlpa/guides/M09.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/M09.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m09-customer-segmentation/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m09-customer-segmentation/practice.ipynb)
#
# **Running this notebook** · In Colab, save a copy in Drive and run from the top. GitHub shows saved results. Follow the interactive lab link to experiment without Python.
# **Data** · [Download the simulated retail ledger](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/retail.csv). The setup below recreates the data offline. To load the published version instead, replace the setup for this table with the following line after importing pandas.
#
# ```python
# ledger = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/retail.csv")
# ```
# # Practice · Does a simple rule win?
#
# **25 min · Teams**. Rebuild the features and candidate models below. Your retailer can spend ₹30,000 at ₹300 per offer. Keep half of each chosen audience as a randomly selected control.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
from threadpoolctl import threadpool_limits

rng = np.random.default_rng(42)
rows = []
for customer in range(1001, 1241):
    visits = 1 + rng.poisson(rng.lognormal(1.5, .85))
    basket = rng.lognormal(6.8, .65)
    for day in rng.integers(0, 365, visits):
        amount = round(basket * rng.uniform(.5, 1.5))
        rows.append((customer, len(rows)+1, day, amount, rng.random() < .07))
ledger = pd.DataFrame(rows, columns=["id", "invoice", "day", "inr", "returned"])
print(ledger.head().to_string(index=False))
print("Invoices", len(ledger), "Refunds", ledger.returned.sum())
kept = ledger.loc[~ledger.returned].copy()
rfm = kept.groupby("id").agg(days=("day", lambda x: 365-x.max()),
                             orders=("invoice", "nunique"), spend=("inr", "sum"))
assert rfm.spend.sum() == kept.inr.sum()
print(rfm.head())
print("Eligible", len(rfm), "Excluded", 240-len(rfm))
print(rfm.quantile([0, .5, 1]))
X = StandardScaler().fit_transform(np.log1p(rfm))
def fit_groups(x, k, seed=7):
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)

models, checks = {}, []
for k in range(2, 7):
    models[k] = fit_groups(X, k)
    labels = models[k].labels_
    stability = []
    for seed in range(8):
        sample = np.random.default_rng(seed).choice(len(X), int(.8*len(X)), replace=False)
        other = fit_groups(X[sample], k, seed).predict(X)
        stability.append(adjusted_rand_score(labels, other))
    checks.append([k, silhouette_score(X, labels), np.mean(stability), np.bincount(labels).min()])
print(pd.DataFrame(checks, columns=["k","silhouette","mean_ARI","smallest"]).round(3).to_string(index=False))

# ## 1 / Test two alternatives
#
# Compare k = 2 with k = 4. Find the group with the longest median absence in each. Compare each with the rule of at least 90 days since last purchase.

# %%
rule = set(rfm.index[rfm.days >= 90])
print("Rule audience", len(rule))
for k in [2,4]:
    sample = rfm.assign(label=models[k].labels_)
    print(sample.groupby("label").days.median())
    # TODO select the group with the largest median using idxmax()
    # Measure overlap using len(a & rule) / len(a | rule) for the set a of selected IDs

# ## 2 / Allocate offers
#
# Use a fixed seed to sample half the selected audience. Check that no ID receives two offers. Show how the budget changes if each redemption costs ₹600.

# %%
# TODO report audience size, overlap, treatment size, holdout size and maximum cost
# Hint: use sample.loc[...] followed by .sample(frac=.5, random_state=13)

# **Hand in** a comparison table and a recommendation. Score out of 5 for overlap (1), budget and holdout (2), stability (1) and a measurable outcome (1). Explain why the ledger cannot identify customers persuaded by a discount.
# [Review the lesson in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m09-customer-segmentation/lesson.ipynb) · [Return to the case](https://businessanalyticslab.github.io/mlpa/#M09)
# ## Extension · Defend the elbow
# Compute inertia from one through eight centres. Make a chart of the absolute drop and a second chart of the percentage drop. Compare your choice with stability. Explain one reason to keep a less compact solution. Repeat the density experiment with two radii and count unassigned customers.

# %%
candidate_k = range(1,9)
wcss = [fit_groups(X,j).inertia_ for j in candidate_k]
# Use np.diff and label the first difference at k=2.
