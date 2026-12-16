# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#M04) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m04-logistic-regression/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m04-logistic-regression/lesson.py)
#
# # Which hotel bookings might cancel?
#
# **M04 · Logistic regression**
#
# The hotel wants probabilities for planning staffing. Use the first 600 bookings for fitting and the next 200 for validation. Leave the last 200 for a later audit.
#
# **Simulated data** · One booking known at reservation time. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#bookings). The setup recreates these rows offline.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(85)
lead = rng.integers(1,121,1000)
prepaid = rng.binomial(1,.46,1000)
nights = rng.integers(1,9,1000)
z = -2.4 + .029*lead - 1.2*prepaid + .7*(nights>5)
df = pd.DataFrame(dict(lead=lead,prepaid=prepaid,nights=nights,
                       cancelled=rng.binomial(1,1/(1+np.exp(-z)))))
print(df.head().to_string(index=False))

# %%
# ## 01 / Convert evidence into probability
# A linear score z can be any number. The logistic curve 1 / (1 + exp(−z)) maps it to a probability between zero and one. At z = 0 the probability is 0.5. A coefficient adds to log odds, so a one-unit change multiplies the odds by exp(coefficient), holding the other predictors fixed.

# %%
z = np.array([-3,-1,0,1,3])
print(pd.DataFrame({"score":z,"probability":1/(1+np.exp(-z))}))
print(df.iloc[:600].groupby("prepaid").cancelled.mean())

# %%
# ### Separate odds and probability
#
# |Probability|Odds for cancellation|Log odds|
# |---|---|---|
# |0.20|1 to 4|−1.386|
# |0.50|1 to 1|0|
# |0.80|4 to 1|1.386|
#
# For p = 0.20 the odds are p/(1−p) = 0.25. Doubling odds gives 0.5, which translates to probability 0.5/1.5 = 0.333. Doubling odds does not double probability.

# %%
# ## 02 / Fit on information available at booking
# The model minimises penalised log loss. Assigning extremely small probability to the observed outcome is costly. Column 1 contains the estimated probability of class 1, cancellation.

# %%
from sklearn.linear_model import LogisticRegression
features = ["lead","prepaid","nights"]
X, y = df[features], df.cancelled
model = LogisticRegression().fit(X.iloc[:600], y.iloc[:600])
risk = model.predict_proba(X.iloc[600:800])[:,1]
actual = y.iloc[600:800].to_numpy()
print(model.classes_)
print(pd.Series(model.coef_[0],index=features))
print("Odds multiplier for 10 more days",np.exp(10*model.coef_[0,0]))
print("Expected vs actual cancellations",round(risk.sum()),actual.sum())

# %%
# ## 03 / Check calibration
# If 100 bookings receive probability 0.3, approximately 30 cancellations would be consistent with good calibration. Compare predicted and observed fractions within bands and inspect their sample sizes.

# %%
bands = pd.DataFrame({"p":risk,"outcome":actual})
bands["band"] = pd.cut(risk,np.linspace(0,1,6),include_lowest=True)
report = bands.groupby("band",observed=True).agg(n=("p","size"),forecast=("p","mean"),observed=("outcome","mean"))
print(report.round(3))
plt.plot([0,1],[0,1],"--",color="grey")
plt.scatter(report.forecast,report.observed,s=report.n*3)
plt.xlabel("Mean predicted probability")
plt.ylabel("Observed cancellation rate")
plt.title("Larger circles represent more bookings")
plt.show()

# %%
# Points above the diagonal indicate underprediction in that band. A tiny band is noisy. A model can rank bookings correctly and still misstate total demand. Deposit status is associated with risk here. Estimating the effect of a new deposit rule requires a different design.

# %%
# ## In class · 15 minutes
# Compare predicted and observed cancellations for prepaid and unpaid reservations in the validation batch. Test four versus eight bands and identify one conclusion sensitive to sample size.
#
# **Exit question** · What does a calibrated 0.30 mean? Choose between “About 30 cancellations per 100 similar bookings” and “Every third guest cancels”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m04-logistic-regression/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
