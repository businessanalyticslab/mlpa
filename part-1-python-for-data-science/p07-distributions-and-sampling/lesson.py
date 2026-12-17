# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#P07) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p07-distributions-and-sampling/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p07-distributions-and-sampling/lesson.py)
#
# # Did delivery actually get faster?
#
# **P07 · Distributions and uncertainty**
#
# A dispatch team celebrates its new policy. A reviewer shows you an 80-minute wait. Choose a measure of typical experience and another that captures customers at risk.
#
# **Simulated data** · One delivery. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/couriers.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#couriers). The setup recreates these rows offline.

# %%
# ## What does the customer experience?
#
# Order the times from fastest to slowest. The median describes the centre by position. The arithmetic mean spreads all minutes equally across orders. A single very long wait changes the mean even if most customers see no change. A percentile gives a boundary in the ordered observations. The 90th percentile speaks to the slow tail.
#
# The **interquartile range** is the 75th percentile minus the 25th. It measures the spread of the middle half. A conventional boxplot flags observations more than 1.5 interquartile ranges beyond either quartile. The flag starts a conversation. A storm, an incorrect timestamp and an ordinary but rare delay require different treatment.
#
# ### Why resample?
#
# Twenty deliveries give one median. Imagine repeating the day with another twenty. The result would vary. Bootstrapping approximates that variability by drawing repeatedly from the observations we have, allowing a delivery to appear more than once. Sampling all twenty without replacement would only change their order and return exactly the same median.
#
# The interval below describes variation under the resampling assumptions. It cannot repair a biased sample. If all new deliveries came from one unusually quiet afternoon, sampling that afternoon again would preserve the bias. When orders share a driver or a day, consider resampling whole drivers or days.
#
# **Check yourself.** In a service with 100 identical 20-minute deliveries except one that takes 120 minutes, that single replacement raises the mean by one minute. The median remains 20. Which measure should drive a refund policy for individual waits over 45 minutes? Count breaches directly.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.DataFrame({"period":["Old"]*20+["New"]*20,
    "minutes":[21,22,25,26,27,27,28,29,30,30,31,31,32,32,33,34,35,37,39,43,
               16,17,18,19,19,20,21,22,22,23,23,24,24,25,26,27,28,51,60,80]})
print(df.head().to_string(index=False))

# %%
# ## 01 / Separate centre from tail
# The mean divides total minutes by orders. The median splits sorted observations in half. A 90th percentile is a boundary near the slowest tenth. Pandas interpolates between adjacent values when needed.

# %%
g = df.groupby("period").minutes
print(g.agg(["size","mean","median","max"]))
print(g.quantile(.90))

# %%
# The new median falls to 23 minutes while the new 90th percentile rises above 50. A promise to deliver within 45 minutes needs a direct breach count.

# %%
# ### Locate the quantile
#
# |Percentile|Position in 20 sorted rows|New minutes|
# |---|---|---|
# |50th|Between 10 and 11|23|
# |90th|10% from row 18 to 19|51.9|
# |100th|Row 20|80|
#
# For linear interpolation the one-based position is 1 + (n − 1)p. At p = 0.9 this gives 18.1. Move one tenth of the way from 51 to 60.

# %%
# ## 02 / Show the individuals
# A box spans the middle half. Its inner line is the median. Points beyond the whiskers deserve investigation. Do not erase a genuine failure because it looks unusual.

# %%
fig, ax = plt.subplots(figsize=(8,3))
for i,period in enumerate(["Old","New"]):
    a = g.get_group(period).to_numpy()
    ax.scatter(a,i+np.linspace(-.13,.13,len(a)),s=36)
ax.axvline(45,ls="--",color="#D55E00",label="Promise")
ax.set(yticks=[0,1],yticklabels=["Old","New"],xlabel="Delivery minutes")
ax.legend()
plt.show()
print(df.assign(late=df.minutes>45).groupby("period").late.mean())

# %%
# ## 03 / How repeatable is the difference?
# Resample 20 deliveries with replacement from each group. Compute the new median minus the old median 2,000 times. The middle 95% of these simulated gaps describes sampling variation under an independent, representative sample assumption.

# %%
rng = np.random.default_rng(7)
def medians(period):
    draws = rng.choice(g.get_group(period).to_numpy(),size=(2000,20))
    return np.median(draws,axis=1)
print("Bootstrap gap in minutes",np.quantile(medians("New")-medians("Old"),[.025,.975]))

# %%
# Negative gaps favour the new policy for a typical order. The sample cannot tell us if traffic, zone mix or staffing changed. With only twenty cases per period, a tail estimate is particularly fragile.

# %%
# ## In class · 15 minutes
# Compare late-order rates at 30, 40 and 55 minutes. Test how the result changes when the 80-minute record is flagged as a possible recording error. Keep both versions and state your preferred policy.
#
# **Exit question** · Which summary directly tests a 45-minute promise? Choose between “Share above 45 minutes” and “Mean time”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p07-distributions-and-sampling/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
