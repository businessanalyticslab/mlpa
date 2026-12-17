# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#X02) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x02-returns-anomaly-detection/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/advanced/x02-returns-anomaly-detection/lesson.py)
#
# # Which returns deserve a second look?
#
# **X02 · Anomaly detection**
#
# The retail team can inspect twelve invoices this afternoon. Use the M09 ledger to separate unusual behaviour from evidence of a mistake. Start after M09.
#
# Run the setup below to create the self-contained simulated sample. No account or API key is needed for the data.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/X02.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#x02)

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
# ## 01 / Decide what unusual means
#
# One refund out of one purchase gives a 100% return rate. Ten out of twenty gives 50%. The first looks more extreme by percentage while the second affects more transactions. Compare rate, activity and value together. We inspect **accounts** and then one representative invoice from each. The available data are entirely simulated.
#
# A one-variable rule can use a percentile or a robust distance from the median. Median absolute deviation (MAD) is the median of absolute distances from the median. It is less sensitive to a few huge baskets than a standard deviation. It can be zero for sparse counts, which is why we use basket size here.

# %%
accounts["basket"] = accounts.value/accounts.orders
accounts["rate"] = accounts.refunds/accounts.orders
median = accounts.basket.median()
mad = (accounts.basket-median).abs().median()
assert mad > 0
accounts["distance"] = (accounts.basket-median).abs()/mad
print(accounts.nlargest(4,"distance").round(2))

# %%
# ## 02 / Isolate a point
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

# %%
# ## 03 / Prepare a review queue
#
# A large purchase may be a legitimate group order. For each shortlisted account take the highest-value returned invoice if available, otherwise its highest-value invoice. Include the reason for selection and ask for human verification. A review queue is not an automatic sanction.

# %%
queue = (ledger[ledger.id.isin(shortlist.index)]
         .sort_values(["returned","inr"],ascending=False).drop_duplicates("id"))
assert len(queue)==12
print(queue[["id","invoice","inr","returned"]].to_string(index=False))

# %%
# Spend a portion of the review budget on randomly selected cases. Inspecting only the most unusual customers cannot reveal how many ordinary-looking issues were missed. Record confirmed data defects separately from legitimate extremes.

# %%
# ### Trace a cut and audit the shortlist
#
# Imagine five accounts with mean baskets of ₹100, ₹110, ₹120, ₹130 and ₹900. Any first cut between ₹130 and ₹900 immediately isolates the largest account. A cut at ₹115 separates the first two from the other three. You would need more cuts to isolate ₹120. Across many random choices the ₹900 account tends to have a shorter path. In our full model each cut can select a different feature, so a strange combination of otherwise ordinary values can also stand out.
#
# Check the same example by hand. The median is ₹120. Absolute departures are 20, 10, 0, 10 and 780. Sorting them puts 10 in the middle. Our simple distance for the largest basket is therefore 780 ÷ 10 = 78. This is a ratio to a typical departure, with no probability interpretation.
#
# **Pause and check.** Two review lists of twelve share eight accounts. What fraction of the first list is retained? Eight divided by twelve, about 67%. The union contains sixteen distinct accounts, so intersection divided by union is only 50%. State the denominator when presenting stability. Neither calculation tells us how many issues we detected. That takes a verified outcome from the reviewer.

# %%
# ## Independent investigation
# Allocate nine places to unusual accounts and three to random checks. Refit with a second seed, measure top-nine overlap and show how the list changes if you exclude single-order accounts. Give a neutral reason for each review.

# %%
# [Open practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x02-returns-anomaly-detection/practice.ipynb) · [More workshops](https://businessanalyticslab.github.io/mlpa/#advanced)
