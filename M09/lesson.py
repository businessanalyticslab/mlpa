# https://businessanalyticslab.github.io/mlpa/#M09/lesson
# https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/M09/lesson.ipynb
# %%
# # Who gets the offer?
# 
# **M09 · Machine learning · 90 min**  
# A retailer has ₹50,000 and room for two campaigns. Would you send a discount to someone who already buys every week? First find customers with similar behaviour. Then decide whether an offer is worth testing.
# 
# **You need** pandas grouping and a basic understanding of averages. You will turn invoices into features, check a clustering solution and propose a controlled test. The retail ledger is synthetic. We simulate shopping habits along a continuum without assigning segment labels.
# 
# ## 01 / Reconstruct the year
# 
# The shop records one row per invoice. Returns are full refunds. Day 0 is 1 January 2025. The snapshot is midnight on day 365. Never use a later transaction to define a customer today.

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

# %%
# The seed recreates this exercise. Each customer has a different typical basket and visit rate. A purchase on day 364 is one day old. A returned invoice contributes zero net spend here. Partial refunds would need line-level adjustments.
# 
# ## 02 / Turn transactions into customers
# 
# **R**ecency is days since the last retained purchase. Lower means more recent. **F**requency counts distinct retained invoices. **M**onetary value is net spend in rupees. Customers with only refunds fall outside this analysis.

# %%
kept = ledger.loc[~ledger.returned].copy()
rfm = kept.groupby("id").agg(days=("day", lambda x: 365-x.max()),
                             orders=("invoice", "nunique"), spend=("inr", "sum"))
assert rfm.spend.sum() == kept.inr.sum()
print(rfm.head())
print("Eligible", len(rfm), "Excluded", 240-len(rfm))
print(rfm.quantile([0, .5, 1]))

# %%
# **Audit** · Filter the ledger for the first eligible ID. Recalculate its three numbers by hand. One row in the next chart represents one customer, regardless of how many times they bought.
# 
# ## 03 / Become the algorithm
# 
# Imagine customers at 1, 3, 8 and 12 days with starting centres at 1 and 8. Assign each to the nearer centre. The means move to 2 and 10. Repeat until assignments stop changing. K-means does this across several dimensions, minimising the sum of squared distances to the assigned centres.

# %%
fig, axes = plt.subplots(2, 1, figsize=(9, 3), sharex=True)
for ax, centres, label in zip(axes, [[1,8],[2,10]], ["Start", "Update"]):
    ax.scatter([1,3,8,12], [0]*4, c=["#0072B2"]*2+["#D55E00"]*2, s=100)
    ax.scatter(centres, [.45]*2, marker="X", s=140, color="#171917")
    ax.set(ylim=(-.35,.85), yticks=[], ylabel=label, xticks=range(1,13))
    ax.spines[["left","top","right"]].set_visible(False)
axes[0].set_title("Crosses move to the mean of each group")
axes[1].set_xlabel("Days since purchase")
plt.tight_layout()
plt.show()

# %%
# A ₹1,000 difference would overwhelm a difference of ten orders in raw Euclidean distance. We compress long tails with log(1 + x), then subtract the column mean and divide by its standard deviation. A one-unit change now means one standard deviation in the transformed feature. Frequency and spend may still double-count similar behaviour.
# 
# ## 04 / How many segments?
# 
# Silhouette compares closeness to your own group with closeness to the nearest alternative. Near 1 suggests separation, near 0 suggests overlap. Adjusted Rand index (ARI) compares two assignments while ignoring label names. A score of 1 means identical grouping. We refit on smaller samples and compare assignments across the same customers.

# %%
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

# %%
# Two clusters lead on both average measures. Four is a stronger candidate than three on both measures in this run. Keep a simpler grouping if additional splits are unstable or call for identical actions. Eight resamples give a classroom diagnostic. They do not establish that natural customer types exist.
# 
# ## 05 / Inspect a candidate
# 
# Start with three groups to explore three possible policies, including doing nothing. Try 2 through 6 and rerun from here. Letters are arbitrary and may change meaning after a refit. Profile medians describe real business units, whereas centres live in transformed space.

# %%
k = 3
groups = rfm.copy()
groups["segment"] = [chr(65+i) for i in models[k].labels_]
profile = groups.groupby("segment").agg(n=("days","size"), days=("days","median"),
                                         orders=("orders","median"), INR=("spend","median"))
profile["share_pct"] = (100*profile.n/len(groups)).round(1)
print(profile)
raw = fit_groups(rfm, k)
print("Agreement with raw units (ARI)", round(adjusted_rand_score(raw.labels_, models[k].labels_), 2))

# %%
# In this run B has a median of 14 orders and only eight days since purchase. C has two orders and 138 days. The raw-unit fit agrees weakly with our scaled grouping (ARI 0.14). Read across one row. Which behaviour would you try to change? A high spend figure can reflect many small purchases or a few expensive ones.

# %%
palette = ["#0072B2","#D55E00","#006B62","#8055A4","#A56A00","#528AAD"]
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (a,b) in zip(axes, [("days","orders"),("orders","spend"),("days","spend")]):
    for j,(name,g) in enumerate(groups.groupby("segment")):
        ax.scatter(g[a],g[b],s=23,alpha=.75,label=name,color=palette[j],marker="os^DPX"[j])
    ax.set(xlabel=a, ylabel="spend (INR)" if b=="spend" else b)
axes[0].legend(title="Segment")
fig.suptitle("Three views of the same customers", weight="bold")
plt.tight_layout()
plt.show()

# %%
# ## 06 / Rotate the evidence
# 
# Run the next cell and set `interactive = True` to rotate and zoom in a live notebook or browser. The offline student reader also includes the live map. Click a legend entry to hide a group. Find a pair that looks close in two dimensions and check the third. The axes show raw values, so apparent gaps can differ from fitted distances.

# %%
import plotly.express as px
chart = px.scatter_3d(groups.reset_index().sort_values("segment"), x="days", y="orders", z="spend",
                      color="segment", symbol="segment", hover_name="id",
                      labels={"days":"Days since purchase","orders":"Orders","spend":"Spend (INR)"},
                      color_discrete_sequence=palette)
chart.update_traces(marker_size=4)
interactive = False
if interactive:
    chart.show()
else:
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    for j,(name,g) in enumerate(groups.groupby("segment")):
        ax.scatter(g.days,g.orders,g.spend,label=name,color=palette[j],marker="os^DPX"[j])
    ax.set(xlabel="Days",ylabel="Orders",zlabel="INR",title="Customer behaviour in three dimensions")
    ax.legend()
    plt.show()

# %%
# ## 07 / Spend the budget
# 
# **Teams of three · 20 min.** The analyst names groups from their medians. The marketer chooses up to two audiences. The finance lead challenges the cost. For a worked example, reserve ₹300 per customer in the group with the longest median absence. Randomly hold out half for comparison.

# %%
target = profile.days.idxmax()
eligible = groups.loc[groups.segment == target]
treated = eligible.sample(frac=.5, random_state=13)
print("Segment", target, "Offer", len(treated), "Holdout", len(eligible)-len(treated))
print("Maximum cost (INR)", 300*len(treated))

# %%
# A lapsed customer might return without an offer. Measure 30-day contribution after campaign costs per assigned customer, including non-buyers. Compare the offer and holdout means within each segment. This ledger cannot supply a treatment effect.
# 
# **Twist** · Your budget falls to ₹30,000. Compare your policy with targeting anyone absent for 90 days. If both fit, explain what additional evidence would justify spending more.
# 
# **Submit** a labelled map, a profile table and a 90-second pitch. Include a stability check, budget calculation, excluded audience and a measurable test. **Exit** · What evidence would make you abandon clustering altogether?

