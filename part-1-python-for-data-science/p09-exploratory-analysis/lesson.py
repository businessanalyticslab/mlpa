# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#P09) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p09-exploratory-analysis/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p09-exploratory-analysis/lesson.py)
#
# # Should we add a second counter?
#
# **P09 · Exploratory investigation**
#
# A second worker costs ₹150 per lunch. Each recovered purchase contributes ₹45. Produce a decision brief that distinguishes a promising pattern from a reliable staffing effect.
#
# **Simulated data** · One lunch period. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/queues.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#queues). The setup recreates these rows offline.

# %%
# ## Build a decision brief from a messy question
#
# “Do we need another counter?” combines demand, service quality and money. Specify an action you could reverse, a population and a time window. Here the action is to staff one additional counter for one lunch period. The primary outcome is contribution after wages. Walkaways measure the mechanism. Waiting time and staff workload are useful safeguards.
#
# ### What evidence can the data provide?
#
# The two groups were selected by managers. If a manager expects a long queue, opening a counter is more likely. This is **selection bias**. Even a perfect record of outcomes cannot tell you what would have happened to a particular lunch if the other staffing choice had been made. That missing alternative is the counterfactual.
#
# Look for periods where both choices occur at similar levels of traffic. If every lunch with over 100 arrivals has two counters, there is no direct evidence of performance with one counter at that volume. The safer response is to acknowledge the gap and design a trial.
#
# ### A trial you could actually run
#
# Pair the same weekday in adjacent weeks. Within each pair, use a coin toss to assign the extra worker to one lunch. Record the assigned staffing even if a worker is absent. Compare within-pair differences and show variation across pairs. Record holidays, menu changes and interruptions. Decide in advance how much queue growth would trigger emergency staffing.
#
# **Check yourself.** Can you pay for the worker with three additional buyers? Three times ₹45 is ₹135. The worker costs ₹150. A recommendation should specify how often four or more recoveries seem plausible and how the trial will find out.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(9)
arrivals = rng.integers(35,111,100)
counters = np.where(arrivals+rng.normal(0,14,100)>77,2,1)
lost = np.maximum(0, np.rint(.25*(arrivals-45)-4*(counters-1)+rng.normal(0,2,100))).astype(int)
df = pd.DataFrame(dict(day=range(1,101), arrivals=arrivals, counters=counters, lost=lost))
print(df.head().to_string(index=False))

# %%
# ## 01 / Start with an audit
# One row covers one lunch period. A lost visitor left before buying. Check for duplicated days, impossible counts and incomplete fields before calculating averages.

# %%
assert df.day.is_unique and df.notna().all().all()
assert df.lost.between(0,df.arrivals).all()
print(df.groupby("counters")[["arrivals","lost"]].agg(["size","mean"]).round(1))

# %%
# High traffic makes managers open another counter. It also creates more abandonment. An overall comparison gives busy days extra influence.

# %%
# ### Value a staffing trial
#
# |Recovered buyers|Contribution (₹)|After extra wages (₹)|
# |---|---|---|
# |2|90|−60|
# |3|135|−15|
# |4|180|30|
#
# A small error around three to four recovered sales changes the staffing decision. Report a range before recommending a permanent change.

# %%
# ## 02 / Compare similar lunches
# Use overlapping demand between 65 and 85 visitors. Read sample sizes alongside means. Narrowing the range reduces some differences while sacrificing precision.

# %%
window = df[df.arrivals.between(65,85)]
print(window.groupby("counters").lost.agg(["count","mean","std"]))
for k,g in df.groupby("counters"):
    plt.scatter(g.arrivals,g.lost,label=f"{k} staffed",alpha=.65)
plt.axvspan(65,85,color="grey",alpha=.12)
plt.xlabel("Visitors at lunch")
plt.ylabel("Walkaways")
plt.legend()
plt.title("Compare staffing where demand overlaps")
plt.show()

# %%
# ## 03 / Put a price on the evidence
# Subtract mean walkaways with two counters from those with one. The comparison below is a scenario estimate. The observed difference may still include weather, menu or staff experience.

# %%
means = window.groupby("counters").lost.mean()
gap = means[1]-means[2]
print("Observed difference",round(gap,2))
print("Illustrative net INR",round(gap*45-150,2))
print("Whole sales required",int(np.ceil(150/45)))

# %%
# Four extra sales cover staffing. A permanent hire needs stronger evidence. Pair comparable weekdays and randomly assign one lunch per pair to extra staffing. Track contribution after labour and customer waits. Decide the trial length before inspecting results.

# %%
# ## Reading the result
# Nine single-counter and fourteen two-counter lunches overlap. Recovering 2.9 sales implies about ₹19 below break-even. A targeted trial is easier to defend than immediate rollout.

# %%
# ## In class · 15 minutes
# Prepare a one-page memo. Repeat the comparison in two different overlapping demand bands. Include a chart, group sizes, the break-even threshold, a randomised trial and a reason to stop early for service quality.
#
# **Exit question** · What is the main weakness of the comparison? Choose between “Staffing responds to demand” and “The units are rupees”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p09-exploratory-analysis/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
