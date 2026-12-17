# %%
# [Interactive lab](https://businessanalyticslab.github.io/mlpa/#M09/lesson) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m09-customer-segmentation/lesson.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m09-customer-segmentation/lesson.py) · [Course index](https://businessanalyticslab.github.io/mlpa/)
#
# **Running this notebook** · In Colab, save a copy in Drive and run from the top. GitHub shows saved results. Follow the interactive lab link to experiment without Python.

# %%
# **Data** · [Download the simulated retail ledger](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/retail.csv). The setup below recreates the data offline. To load the published version instead, replace the setup for this table with the following line after importing pandas.
#
# ```python
# ledger = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/retail.csv")
# ```

# %%
# # Who gets the offer?
#
# **M09 · Machine learning · 90 min**
# A retailer has ₹50,000 and room for two campaigns. Would you send a discount to someone who already buys every week? First find customers with similar behaviour. Then decide whether an offer is worth testing.
#
# **You need** pandas grouping and a basic understanding of averages. You will turn invoices into features, check a clustering solution and propose a controlled test. The retail ledger is synthetic. We simulate shopping habits along a continuum without assigning segment labels.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M09.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m09)

# %%
# ## What counts as a useful customer segment?
#
# Suppose a retailer has enough staff to run only two campaigns. One customer bought a costly appliance once. Another buys modest baskets every fortnight. Their total spending can be identical. Would you send the same reminder to both? A segment groups people in a way that supports a different action, message or service. Choosing what similarity means is the analyst’s first decision.
#
# Classification learns a mapping to a recorded label such as “cancelled”. In this case no invoice says “loyal” or “at risk”. **Clustering** proposes groups from patterns in measurements. Any word like “loyal” is our interpretation, to be tested against later behaviour. A model can produce clusters even if spending varies smoothly with no natural dividing lines.
#
# ### Decide what one point means
#
# One invoice per point would group shopping occasions. One customer per point groups histories. We combine retained purchases over a fixed window ending on the same snapshot date for everyone. Recency counts days back to the latest purchase. Frequency counts distinct purchases. Monetary value adds net rupees.
#
# Consider a shopper with retained orders on days 100, 280 and 360 for ₹400, ₹500 and ₹600. At day 365 the point is (5, 3, 1500). A refunded order on day 364 must not make that customer look more recent under this definition. A newly acquired customer has had fewer chances to build frequency. Consider comparing customers of similar tenure before treating low frequency as disengagement.
#
# ### Geometry is a business choice
#
# Two customers differ by ten days, two orders and ₹100. In raw units their squared distance is 10² + 2² + 100² = 10,104. Spend contributes 10,000 by itself. Changing the currency unit to thousands would radically change the grouping even though behaviour is unchanged. In the lab we compress long tails using log(1+x), then express each transformed feature in standard deviations. Large spending differences still matter, but doubling a basket now matters more consistently across spending levels.
#
# If frequency and spend measure much the same behaviour, using both can give that behaviour extra influence. Refit with one omitted. If memberships change, ask whether the marketing decision also changes.

# %%
# ## How K-means builds a partition
#
# Choose k, the number of centres. K-means++ spreads initial centres by favouring points far from existing centres. Each customer joins the closest centre by squared Euclidean distance. Recalculate each centre as the coordinate-wise mean of its assigned points. Repeat assignment and update until movement is small or an iteration limit is reached. A centre represents a profile and need not be an actual customer.
#
# Why a mean? For customers at positions 1 and 5, placing the centre at 1 costs 0² + 4² = 16. At 3 it costs 2² + 2² = 8. At 4 it costs 3² + 1² = 10. The mean minimises this sum. That property applies independently to every coordinate.
#
# Each step can maintain or reduce the objective. It can still settle on a locally good arrangement that another start improves upon. The lab tries ten starts per fit and retains the lowest cost. Group letters have no inherent order. A refit may rename an otherwise identical group.
#
# ### Other ways to group the same customers
#
# | Approach | How it forms a group | When to investigate it |
# |---|---|---|
# | K-means | Nearest mean, one assignment per customer | Compact groups and fast assignment of new customers |
# | K-medoids | A real member represents each group | A team needs an actual example or distances other than ordinary squared distance |
# | Agglomerative hierarchy | Start with individual points and merge similar groups | A campaign needs broad audiences with smaller subgroups |
# | DBSCAN | Connect dense neighbourhoods and leave isolated points as noise | Unusual customers should remain unassigned or groups curve around one another |
# | Gaussian mixture | Estimate overlapping distributions and membership probabilities | Borderline cases need softer treatment than a hard boundary |
#
# In a hierarchy, **linkage** determines which groups merge. Single linkage uses the nearest pair and can connect distant groups through a chain. Complete linkage uses the farthest pair and discourages long groups. Ward linkage merges the pair with the smallest increase in within-group squared error. On a dendrogram, a horizontal cut determines the surviving branches. It provides multiple possible resolutions of the same hierarchy.
#
# DBSCAN asks whether enough observations lie within radius epsilon. A core point has at least the minimum count in its neighbourhood, including itself in scikit-learn. Border points lie near core points but lack enough neighbours of their own. Remaining observations are labelled −1. Too small a radius leaves many points isolated. Too large a radius joins groups. Different local densities can make one radius inadequate.
#
# A Gaussian mixture treats each group as a distribution with a centre and spread. It alternates estimating how much each group explains a point and updating the groups using those weights. A customer with membership probabilities 0.52 and 0.48 is an ambiguous case. Neither probability estimates response to an offer.

# %%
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
# ### The elbow method on our 236 customers
#
# For each customer, measure the distance to the assigned centre, square that distance and add across customers. This total is **within-cluster sum of squares**, also called WCSS or inertia. A lower value means the points sit closer to their centres in the transformed space. If every shopper had a private centre the total would be zero. That would be useless for a marketing team.
#
# Keep the data and scaling fixed. Fit a range of k values and inspect the drop in inertia when one centre is added. If the curve goes from steep to shallow, the change of slope is the elbow. It marks diminishing returns rather than an automatic answer. For example, 500 → 280 → 210 → 195 saves 220, then 70, then 15. A retailer might investigate two and three groups. There may be several bends or none.
#
# **Predict before running.** Will the number of campaigns always equal k? A campaign might target multiple groups. Some groups should receive no offer.

# %%
ks = np.arange(1,10)
inertia = np.array([fit_groups(X,int(j)).inertia_ for j in ks])
saved = -np.diff(inertia)
print(pd.DataFrame({"groups":ks,"WCSS":inertia,
                    "drop_from_previous":np.r_[np.nan,saved]}).round(1).to_string(index=False))
fig,ax = plt.subplots(1,2,figsize=(10,3.8))
ax[0].plot(ks,inertia,"o-",color="#39499b",lw=2)
ax[0].set(xlabel="Number of groups",ylabel="Within-group sum of squares",xticks=ks,title="Fit improves as groups split")
ax[1].bar(ks[1:],saved,color="#006b62")
ax[1].set(xlabel="New total groups",ylabel="Reduction in WCSS",xticks=ks[1:],title="What does one more group buy?")
plt.tight_layout()
plt.show()

# %%
# Read the second panel at four to find the improvement over three. The first split removes much more variation than later ones. Check whether a small extra improvement pays for a new audience, message and operating process.
#
# ### How to tell whether a point belongs
#
# Let a be the average distance to the other members of a customer’s own group. Let b be the smallest average distance to members of another group. The silhouette is (b − a) divided by the larger of a and b. With a = 2 and b = 5 the result is 0.6. With a = 5 and b = 2 it is −0.6. That customer is closer on average to another group. A score near zero warns of a boundary. Never interpret 0.6 as 60% probability of membership.
#
# Inertia asks how compact the groups are. Silhouette also asks how far apart they are. Stability asks whether you get similar memberships after changing the sample. The checks above keep the feature scaling fixed, so they test refitting the groups under resampling, not the entire data-preparation pipeline.
#
# ### Compare four ways of reading the same space
#
# All algorithms below see the same three transformed RFM columns. The plots show just two. The chart for the mixture uses its most probable component. DBSCAN can return a single group or noise depending on the radius. Cluster labels and colours are local to each panel.

# %%
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
mixture = GaussianMixture(3,random_state=7,n_init=5).fit(X)
variants = {"K-means":models[3].labels_,
            "Ward hierarchy":AgglomerativeClustering(n_clusters=3).fit_predict(X),
            "Density":DBSCAN(eps=.55,min_samples=6).fit_predict(X),
            "Mixture":mixture.predict(X)}
fig, axes = plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
for ax,(name,lab) in zip(axes.flat,variants.items()):
    print(name,dict(zip(*[a.tolist() for a in np.unique(lab,return_counts=True)])))
    for j in np.unique(lab):
        mask = lab==j
        ax.scatter(X[mask,0],X[mask,1],s=18,alpha=.75,
                   marker="x" if j==-1 else "os^DP"[j%5],
                   color="grey" if j==-1 else ["#0072B2","#D55E00","#006B62","#8055A4"][j%4])
    ax.set_title(name)
fig.supxlabel("Recency after log and scaling")
fig.supylabel("Frequency after log and scaling")
plt.tight_layout()
plt.show()
membership = mixture.predict_proba(X)
uncertain = membership.max(axis=1).argmin()
print("Most ambiguous ID",rfm.index[uncertain],"membership shares",membership[uncertain].round(3))

# %%
# **Audit the result.** A grey cross marks a point the density rule left outside its clusters. It may represent an excellent customer. Change epsilon from 0.55 to 0.35 and 0.85 and recount the unassigned records. Compare the least certain mixture member with its hard K-means label. A small probability gap is a reason to test softer messaging.
#
# **Pitch challenge.** Choose the smallest grouping for which you can describe genuinely different actions. Name the group you would leave alone. Give evidence from the elbow, silhouette, resampling and original-unit medians. Explain how you would recognise incremental contribution after a campaign.
#
# [Further reading on clustering families and evaluation](https://scikit-learn.org/stable/modules/clustering.html)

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

# %%
# ## Live experiment
# Run this optional display cell after the lesson. If your viewer blocks embedded controls, use the [browser experiment](https://businessanalyticslab.github.io/mlpa/#M09/lesson).

# %%
# [Start practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m09-customer-segmentation/practice.ipynb) · [Return to the case](https://businessanalyticslab.github.io/mlpa/#M09)

# %%
# ## Take this further
# [Which returns deserve a second look?](https://businessanalyticslab.github.io/mlpa/#X02) · The retail team can inspect twelve invoices this afternoon. Use the M09 ledger to separate unusual behaviour from evidence of a mistake. Start after M09.
