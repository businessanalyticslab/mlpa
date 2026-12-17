# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#M11) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m11-forecasting-and-inventory/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m11-forecasting-and-inventory/lesson.py)
#
# # How many lunches should we prepare?
#
# **M11 · Time series and inventory**
#
# Too many portions cost ₹25 each in waste. Too few cost ₹60 each in lost contribution. Build a forecast that respects the calendar and convert it into a production decision.
#
# **Simulated data** · One trading day. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/demand.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#demand). The setup recreates these rows offline.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M11.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m11)

# %%
# ## Why a forecast requires a clock
#
# Write the question as if you are placing an order. At closing time on Sunday, how many lunches will we need on Monday? The **forecast origin** is Sunday evening. The **horizon** is one trading day. The **frequency** is daily. The choice fixes what is knowable. On Thursday evening a forecast for the entire next week cannot use observed sales from next Monday.
#
# ### Separate the patterns
#
# A level is the typical demand around which orders move. A trend is a persistent change, perhaps growth after a new hostel opens. Seasonality is a recurring pattern at a known interval. A campus café may have a seven-day cycle. Residual variation includes unexpected events and measurement error. Long-term business cycles have less regular timing than weekday effects.
#
# A lag of one simply retrieves yesterday’s value. A lag of seven retrieves the same weekday a week ago, provided the table contains one row per calendar day in order. A missing date breaks that equivalence. Distinguish zero sales on a closed day from an absent observation. Build a complete calendar before creating lags.
#
# ### Compare plausible forecasting rules
#
# Suppose the last four Mondays sold 70, 85, 75 and 90 portions. A seasonal naïve forecast gives 90. A four-Monday mean gives 80. The mean dampens one unusual week but reacts slowly to growth. Simple exponential smoothing updates a level by moving part of the way towards the newest observation. A previous level of 80, observation of 90 and weight 0.3 produce 83. Explicit seasonal smoothing can maintain a separate adjustment for each weekday.
#
# An autoregression learns weights on past values instead of fixing them. Differencing subtracts a preceding value to model changes when the level drifts. An ARIMA model combines autoregressive terms, differencing and past forecast errors. Here short history and strong weekdays make a simple seasonal benchmark essential before considering that complexity.
#
# ### Why ordering differs from forecasting
#
# An extra portion loses ₹25 when wasted but avoids ₹60 of lost contribution when needed. If demand exceeds the current stock with probability 0.4, the expected gain from the next portion is 0.4 × 60 − 0.6 × 25 = ₹9. Keep adding while that gain is positive. At the balance point the probability of sufficient stock is roughly 60/85. This is the target quantile used below. Real batch sizes and capacity may restrict the final decision.
#
# **Check yourself.** A store always sells exactly the 80 meals it prepares. Can you conclude expected demand is 80? No. Sales have been capped. Record unfilled orders and stockout time before training on sales as demand.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(41)
dates = pd.date_range("2026-01-05",periods=140)
meals = np.array([74,80,84,82,95,48,38])[dates.day_of_week] + rng.normal(0,7,140)
df = pd.DataFrame(dict(date=dates, meals=meals.round().astype(int)))
print(df.head().to_string(index=False))

# %%
# ## 01 / Simulate the information boundary
# A lag looks backwards. For a one-day-ahead forecast, yesterday is known. Last week’s same weekday may be more useful. A random split can put future demand in training.

# %%
df["yesterday"] = df.meals.shift(1)
df["last_week"] = df.meals.shift(7)
df["four_weeks"] = pd.concat([df.meals.shift(j) for j in [7,14,21,28]],axis=1).mean(axis=1)
print(df.iloc[28:32])

# %%
# ### Compare two stocking mistakes
#
# |Demand|Prepared|Waste (₹)|Lost sales cost (₹)|
# |---|---|---|---|
# |80|76|0|240|
# |80|84|100|0|
# |80|80|0|0|
#
# Both misses have magnitude four. The shortage costs ₹140 more. An error metric that weights both equally misses that commercial difference.

# %%
# ## 02 / Walk forward one day at a time
# Use days 29–112 to compare rules. Each forecast uses only values preceding its date. Tomorrow’s forecast can use today’s realised demand. This evaluation would be inappropriate for an entire month ordered in advance.

# %%
dev = df.iloc[28:112]
test = df.iloc[112:]
rules = ["yesterday","last_week","four_weeks"]
mae = dev[rules].sub(dev.meals,axis=0).abs().mean()
print(mae)
rule = mae.idxmin()
errors = dev.meals-dev[rule]
lo,hi = errors.quantile([.1,.9])
plt.figure(figsize=(10,3))
plt.plot(test.index,test.meals,label="Actual")
plt.plot(test.index,test[rule],label="Forecast",color="#D55E00")
plt.fill_between(test.index,test[rule]+lo,test[rule]+hi,alpha=.15)
plt.ylabel("Meals")
plt.xlabel("Day index")
plt.legend()
plt.show()

# %%
# The shaded range adds the historical 10th and 90th percentile errors to each forecast. Its intended coverage is about 80% when errors remain similar. Check coverage instead of promising it.
# ## 03 / Convert errors into stock
# One extra meal saves ₹60 when short and costs ₹25 when left over. Balance these by targeting the 60/(60+25) quantile of demand. Estimate its adjustment from past forecast errors.

# %%
buffer = errors.quantile(60/85)
def cost(q,observed):
    return 25*np.maximum(q-observed,0)+60*np.maximum(observed-q,0)
for extra in [0,buffer]:
    q = (test[rule]+extra).round()
    print("Buffer",round(extra,2),"Total INR",cost(q,test.meals).sum())
print("Coverage",(test.meals-test[rule]).between(lo,hi).mean())

# %%
# The buffer can lose on a small batch. The calculation assumes recorded meals equal demand. If sales stop when stock runs out, the data conceal how much customers wanted.

# %%
# ## Reading the result
# The four-week rule averages six meals of development error. The buffer reduces final cost from ₹6,490 to ₹5,155.

# %%
# ## In class · 15 minutes
# Play four rounds of seven trading days. Freeze a rule on the development window and change waste to ₹50. Record waste, unmet demand, cost and coverage on the last 28 days. Compare with always ordering last week’s demand.
#
# **Exit question** · What would leak future demand? Choose between “A centred rolling average” and “Last Monday’s demand”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m11-forecasting-and-inventory/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
