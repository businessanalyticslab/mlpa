# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#M14) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m14-model-monitoring/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m14-model-monitoring/lesson.py)
#
# # Would you launch next month?
#
# **M14 · Monitoring and drift**
#
# The dispatch model was accurate last month. Roadworks may have changed one route. Audit by zone before deciding whether to keep the automated promise.
#
# **Simulated data** · One completed order in sequence. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/delivery.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#delivery). The setup recreates these rows offline.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M14.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m14)

# %%
# ## A model can fail without a software error
#
# Imagine dispatch reports that its prediction service ran all day with no crashes. That says requests were answered. It says nothing about whether the promised times were useful. A deployed model needs separate checks for system health, input quality, forecast quality and customer outcomes.
#
# ### Ask what moved
#
# | Change | Delivery example | Early signal |
# |---|---|---|
# | Input distribution | More long-distance orders | Compare distance histograms within zones |
# | Target distribution | More orders exceeding 40 minutes | Compare observed late-order fractions once labels arrive |
# | Conditional relationship | A bridge closes, adding time to the same route | Compare residuals for similar journeys before and after |
# | Data pipeline | Kilometres arrive as metres | Check units, valid ranges and schema before predicting |
#
# Several changes can occur together. An input shift can happen without a loss of accuracy. A traffic restriction can raise errors while the distance distribution remains stable. Monitoring only the average input misses the second problem.
#
# ### Compare like with like
#
# Keep a reference window that represents acceptable operation. Define the recent comparison window in advance. Compare the same weekday mix if demand is seasonal. For each zone report volume, signed error, absolute error and a customer-facing measure such as the fraction of underestimates over ten minutes. A near-zero signed error can conceal large misses in opposite directions.
#
# A small zone is vulnerable to noise. With ten journeys, one 50-minute mistake adds five minutes to the average absolute error. Set a minimum sample size before triggering an automatic change. That should not suppress individual serious incidents. Provide a separate escalation route.
#
# ### Design the response before the alert
#
# At prediction time log the order key, model version, timestamp and estimate. When journeys finish, join actual durations by key and check whether unusually late orders are missing from the evaluation. Removing incomplete trips too early makes the model look better. While outcomes are delayed, monitor missing fields, input ranges, service latency and use of manual overrides.
#
# A temporary fallback could show a wider delivery window in the affected zone. Assign an operations owner to investigate route changes. Run the replacement in shadow mode, meaning it issues predictions without controlling the customer display. Compare both models on the same fresh trips. Restore automation only after enough completed orders meet the agreed limits.
#
# **Check yourself.** Would you immediately retrain on a sudden thousandfold jump in distance? Verify the measurement pipeline first. Retraining on corrupted units can teach the model to depend on an error.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(27)
n = 600
km = rng.uniform(1,12,n).round(1)
rain = rng.binomial(1,.22,n)
zone = rng.choice(["Central","Outer"],n)
later = np.arange(n)>=450
minutes = np.round(9+3*km+6*rain+rng.normal(0,3,n)+later*(zone=="Outer")*11,1)
df = pd.DataFrame(dict(km=km,rain=rain,zone=zone,minutes=minutes,
                       support=(minutes>40).astype(int),batch=np.where(later,"New","Old")))
print(df.head().to_string(index=False))

# %%
# ## 01 / Freeze the old model
# Input drift means the distribution of predictors changes. Concept drift means the relationship between predictors and outcome changes. The second can occur without the first. Freeze the model before comparing periods.

# %%
from sklearn.linear_model import LinearRegression
cols = ["km","rain"]
fit = df.iloc[:300]
model = LinearRegression().fit(fit[cols],fit.minutes)
audit = df.iloc[300:].copy()
audit["residual"] = audit.minutes-model.predict(audit[cols])
audit["absolute"] = audit.residual.abs()
print(audit.groupby("batch")[["km","rain","absolute"]].mean())

# %%
# ### Decide whether to page the operator
#
# |Zone|Old MAE|New MAE|New orders|
# |---|---|---|---|
# |Central|2.44|2.37|66|
# |Outer|1.98|11.33|84|
#
# The overall new MAE is about 7.39 minutes, weighting each zone by the number of orders. The response should match the affected population.

# %%
# ## 02 / Open the aggregate
# Compare mean absolute error with mean signed residual. The first measures size and the second reveals whether promises are systematically early or late. Include counts to avoid overreacting to very small groups.

# %%
summary = audit.groupby(["zone","batch"]).agg(n=("km","size"),mae=("absolute","mean"),
                                              bias=("residual","mean"))
print(summary.round(2))
table = summary.mae.unstack()[["Old","New"]]
table.plot.bar(rot=0,color=["#0072B2","#D55E00"])
plt.axhline(6,ls="--",color="black")
plt.ylabel("MAE (minutes)")
plt.title("An alert can be specific to one zone")
plt.show()

# %%
# ## 03 / Define an operational response
# For this exercise require at least 40 completed orders and flag MAE above six minutes. The fallback is a wider manually approved range. Log model version, prediction time, zone and observed duration under an order key. Avoid retaining names or addresses in monitoring extracts.

# %%
latest = summary.xs("New",level="batch")
for zone,row in latest.iterrows():
    action = "Collect more" if row.n<40 else ("Manual range" if row.mae>6 else "Continue")
    print(zone,action)

# %%
# The Outer zone needs investigation. Check route changes and data integrity before retraining. Test any corrected model on a later period. Performance on the batch used to diagnose the issue is insufficient evidence for relaunch.

# %%
# ## Reading the result
# Outer rises from 1.98 to 11.33 minutes of MAE while Central stays near 2.4. A targeted fallback preserves the functioning part of the service.

# %%
# ## In class · 15 minutes
# Write a launch memo with separate old and new MAE, signed bias, alert volume, the responsible role and a recovery condition. Compare thresholds of four and eight minutes. Specify what happens while outcome labels are delayed.
#
# **Exit question** · Can errors rise with stable input distributions? Choose between “Yes, the relationship may change” and “No, inputs determine accuracy”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m14-model-monitoring/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
