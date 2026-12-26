# Python cell script · X02 · Anomaly detection
# https://businessanalyticslab.github.io/mlpa/guides/X02.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/X02.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x02-returns-anomaly-detection/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x02-returns-anomaly-detection/practice.ipynb)
# # X02 · Anomaly detection
#
# ### Which return deserves a look?
#
# Two customers returned a purchase. One has only ever bought once. The other has placed fifty orders. Should they trigger the same alert?

# %%
for orders in [1, 50]:
    print(orders, "orders", round(100 / orders, 1), "% returned")

# The rates are 100% and 2%. The first rate is based on just one event and could describe a perfectly ordinary size exchange. Keep the denominator beside the score.
#
# **Check yourself.** Can a high anomaly score establish misconduct?
#
# **Reasoning.** No. It prioritises investigation. Inspect the invoice, reason and service history before acting.
# ![How was an account selected? Score — Investigate unusual cases. Random — Check the blind spots.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/X02.png)
# ### The business decision
#
# The retail team can inspect twelve invoices this afternoon. Use the M09 ledger to separate unusual behaviour from evidence of a mistake. Start after M09.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/X02.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#x02)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Try the final task before opening the worked answers or comparing your approach with a partner.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x02-returns-anomaly-detection/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/advanced/x02-returns-anomaly-detection/lesson.py)
# ## 01 · Decide what unusual means
#
# One refund out of one purchase gives a 100% return rate. Ten out of twenty gives 50%. The first looks more extreme by percentage while the second affects more transactions. Compare rate, activity and value together. We inspect **accounts** and then one representative invoice from each. The available data are entirely simulated.
#
# A one-variable rule can use a percentile or a robust distance from the median. Median absolute deviation (MAD) is the median of absolute distances from the median. It is less sensitive to a few huge baskets than a standard deviation. It can be zero for sparse counts, which is why we use basket size here.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(42)
rows = []
for customer in range(1001, 1241):
    visits = 1 + rng.poisson(rng.lognormal(1.5, .85))
    basket = rng.lognormal(6.8, .65)
    for day in rng.integers(0, 365, visits):
        amount = round(basket * rng.uniform(.5, 1.5))
        rows.append((customer, len(rows)+1, day, amount, rng.random() < .07))
ledger = pd.DataFrame(rows, columns=["id", "invoice", "day", "inr", "returned"])

accounts = ledger.groupby("id").agg(orders=("invoice","size"),value=("inr","sum"),
                                      refunds=("returned","sum"))
print(accounts.describe().round(1))


# %%
accounts["basket"] = accounts.value/accounts.orders
accounts["rate"] = accounts.refunds/accounts.orders
median = accounts.basket.median()
mad = (accounts.basket-median).abs().median()
assert mad > 0
accounts["distance"] = (accounts.basket-median).abs()/mad
print(accounts.nlargest(4,"distance").round(2))

# ## 02 · Isolate a point
#
# Imagine cutting the chart at a random position along a randomly chosen feature. Repeat inside the region containing a particular account. An isolated point often needs fewer cuts to stand alone than one in a crowd. Isolation Forest averages this idea over many random trees. It does not need confirmed fraud labels.
#
# We compress large basket and order values. We reverse the sign of the library score so larger means more unusual. Select the top twelve explicitly because that is our capacity, irrespective of any automatic threshold.

# %%
from sklearn.ensemble import IsolationForest
features = np.c_[np.log1p(accounts.orders),np.log1p(accounts.basket),accounts.rate]
forest = IsolationForest(n_estimators=150,random_state=9).fit(features)
accounts["score"] = -forest.score_samples(features)
shortlist = accounts.nlargest(12,"score")
simple = accounts.nlargest(12,"distance")
print("Selected by both",len(shortlist.index.intersection(simple.index)))
plt.scatter(accounts.orders,accounts.basket,c=accounts.score,cmap="viridis")
plt.scatter(shortlist.orders,shortlist.basket,facecolors="none",edgecolors="#D55E00",s=110)
plt.colorbar(label="Isolation score")
plt.xlabel("Invoices")
plt.ylabel("Mean basket (INR)")
plt.title("Rings show the 12 accounts selected for review")
plt.show()

# ### Trace a cut and audit the shortlist
#
# Imagine five accounts with mean baskets of ₹100, ₹110, ₹120, ₹130 and ₹900. Any first cut between ₹130 and ₹900 immediately isolates the largest account. A cut at ₹115 separates the first two from the other three. You would need more cuts to isolate ₹120. Across many random choices the ₹900 account tends to have a shorter path. In our full model each cut can select a different feature, so a strange combination of otherwise ordinary values can also stand out.
#
# Check the same example by hand. The median is ₹120. Absolute departures are 20, 10, 0, 10 and 780. Sorting them puts 10 in the middle. Our simple distance for the largest basket is therefore 780 ÷ 10 = 78. This is a ratio to a typical departure, with no probability interpretation.
#
# **Pause and check.** Two review lists of twelve share eight accounts. What fraction of the first list is retained? Eight divided by twelve, about 67%. The union contains sixteen distinct accounts, so intersection divided by union is only 50%. State the denominator when presenting stability. Neither calculation tells us how many issues we detected. That takes a verified outcome from the reviewer.
# ## 03 · Prepare a review queue
#
# A large purchase may be a legitimate group order. For each shortlisted account take the highest-value returned invoice if available, otherwise its highest-value invoice. Include the reason for selection and ask for human verification. A review queue is not an automatic sanction.

# %%
queue = (ledger[ledger.id.isin(shortlist.index)]
         .sort_values(["returned","inr"],ascending=False).drop_duplicates("id"))
assert len(queue)==12
print(queue[["id","invoice","inr","returned"]].to_string(index=False))

# Spend a portion of the review budget on randomly selected cases. Inspecting only the most unusual customers cannot reveal how many ordinary-looking issues were missed. Record confirmed data defects separately from legitimate extremes.
# ## 04 · Compare a local exception with a global outlier
#
# A high basket might be ordinary among frequent trade buyers and extraordinary among first-time shoppers. Measure how far each account must travel to reach five other accounts in a scaled space of ordering behaviour. This is a neighbourhood diagnostic. A large distance means few comparable cases nearby. It does not imply a refund was improper.

# %%
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

scaled = StandardScaler().fit_transform(features)
distances, neighbours = (
    NearestNeighbors(n_neighbors=6).fit(scaled).kneighbors(scaled)
)
local = pd.Series(distances[:, -1], index=accounts.index)
print(local.nlargest(5))
print(
    "Shared with forest",
    len(local.nlargest(12).index.intersection(shortlist.index)),
)
plt.scatter(
    local, accounts.score, c=accounts.rate, cmap="viridis", alpha=0.8
)
plt.xlabel("Distance to fifth other account")
plt.ylabel("Isolation score")
plt.colorbar(label="Return fraction")
plt.tight_layout()
plt.show()

# We asked for six matches because the record itself is at distance zero. Look for accounts that score highly under only one rule. Inspect the underlying order count and invoice amount before writing down a reason for review.
#
# **Check yourself.** Why fit a scaler before using distance?
#
# **Reasoning.** The order count, log basket size and return rate use different scales. An arbitrary change in units should not decide who gets reviewed.
# ## 05 · Keep a window into missed cases
#
# A team that inspects only high scores cannot estimate how often the remaining population contains genuine problems. Reserve nine places for the highest scores and sample three different accounts from the rest. The next step is independent verification. Blank findings are missing information, never a clean bill of health.

# %%
priority = accounts.nlargest(9, "score")
remaining = accounts.drop(index=priority.index)
control = remaining.sample(3, random_state=26)
audit = pd.concat(
    [priority.assign(reason="Priority"), control.assign(reason="Random")]
)
assert audit.index.is_unique and len(audit) == 12
print(audit[["reason", "orders", "refunds", "score"]].round(3))

# For each account, record a verified explanation, reviewer and date. The two groups have different sampling probabilities. Report findings separately. A random sample of three is a check on blind spots and will be extremely imprecise for estimating prevalence. Plan additional weeks if an estimate is required.
#
# **Check yourself.** Can a month with more confirmed cases mean service got worse?
#
# **Reasoning.** Yes, but better targeting or more thorough checks can also explain it. Use a stable random audit alongside the targeted queue.
# ## 06 · Independent investigation
#
# Allocate nine places to unusual accounts and three to random checks. Refit with a second seed, measure top-nine overlap and show how the list changes if you exclude single-order accounts. Give a neutral reason for each review.
#
# **Hand in** a comparison table, one annotated picture, your decision and one condition that would change it. Include a small calculation a partner can reproduce by hand.
