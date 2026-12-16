# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#P08) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p08-visualisation-and-confounding/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p08-visualisation-and-confounding/lesson.py)
#
# # Which branch is really faster?
#
# **P08 · Visualisation and confounding**
#
# The area manager rewards the branch serving more orders within five minutes. A branch manager wants different awards for pickup and dine-in. Audit both claims.
#
# **Simulated data** · One branch and service channel. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/service.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#service). The setup recreates these rows offline.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.DataFrame({"branch":["East","East","West","West"],
                   "channel":["Pickup","Dine-in"]*2,
                   "total":[20,80,80,20], "fast":[19,48,72,10]})
print(df.head().to_string(index=False))

# %%
# ## 01 / Recreate the leaderboard
# A rate needs a numerator and denominator from the same population. Add counts before dividing. The simple average of percentages gives tiny channels too much influence.

# %%
totals = df.groupby("branch")[["fast","total"]].sum()
overall = totals.fast / totals.total
print(totals, overall)

# %%
# West wins 82% to 67%. Before awarding a bonus, ask what each branch actually handled.

# %%
# ### Rebuild the common mix
#
# |Branch|Pickup per 100|Dine-in per 100|Expected fast of 200|
# |---|---|---|---|
# |East|95|60|155|
# |West|90|50|140|
#
# Both branches now receive exactly 100 orders of each type. Divide the last column by 200 to obtain comparable rates.

# %%
# ## 02 / Separate the order types
# A pivot puts branches in columns so that each row compares the same service channel. Consistent axes expose the reversal.

# %%
df["rate"] = df.fast / df.total
rates = df.pivot(index="channel",columns="branch",values="rate")
print(rates)
fig, axes = plt.subplots(1,2,figsize=(9,4),sharey=True)
overall.plot.bar(ax=axes[0],color=["#0072B2","#D55E00"],rot=0)
rates.plot.bar(ax=axes[1],color=["#0072B2","#D55E00"],rot=0)
axes[0].set(ylabel="Fraction within five minutes",ylim=(0,1),title="Observed mix")
axes[1].set_title("Compare within channel")
plt.tight_layout()
plt.show()

# %%
# East wins within both channels, yet handles mostly slower dine-in orders. This is Simpson’s paradox. The aggregate and conditional comparisons answer different questions.
# ## 03 / Give both branches the same workload
# Standardise using 50% pickup and 50% dine-in. A weighted average multiplies each channel rate by its assumed share. Shares must sum to one.

# %%
pickup = .5
adjusted = pickup*rates.loc["Pickup"] + (1-pickup)*rates.loc["Dine-in"]
print((100*adjusted).round(1))

# %%
# At equal mix, East leads 77.5% to 70%. This projection assumes channel performance would hold under the new load. More pickup orders could change the queue itself.

# %%
# ## In class · 15 minutes
# Design a fair bonus policy for an airport outlet with 90% pickup orders. Contrast observed and standardised rates in a single chart. Annotate the denominator, channel mix and one limitation.
#
# **Exit question** · How can West win overall? Choose between “West gets more fast-channel orders” and “East loses every channel”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p08-visualisation-and-confounding/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
