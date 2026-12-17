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
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M04.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m04)

# %%
# ## From a booking to a probability
#
# A guest either cancels or stays. Until arrival, the hotel faces uncertainty. We want a number that can be added across guests to estimate expected cancellations and ranked to prioritise calls. Fitting an ordinary straight line to zeros and ones can produce values below zero or above one. Logistic regression uses a straight-line score inside a curved transformation.
#
# ### Three ways to describe one risk
#
# A cancellation probability of 0.25 means 25 cancellations per 100 comparable bookings on average. **Odds** compare the two outcomes, 25 to 75 or 1 to 3. The natural logarithm of those odds is about −1.10. Log odds can range across the real line, which makes them convenient for adding feature contributions.
#
# Take the hypothetical score z = −2 + 0.03 × days ahead − 1 × prepaid. With 80 days ahead and no deposit, z = 0.4. The sigmoid turns this into about 0.599. With a deposit the score is −0.6 and the probability is about 0.354. Both predictions concern guests with the same lead time. They describe an association, because people who choose to prepay may differ in other ways.
#
# ### Learn the weights from outcomes
#
# Suppose a guest cancels. A model assigning 0.90 cancellation probability gave that outcome strong support. One assigning 0.10 was surprised. Log loss turns surprise into a number. For a cancellation it is −log(p). For a stay it is −log(1−p). These are the same rule applied to the probability of what actually happened.
#
# | Predicted cancellation risk | Loss if cancelled | Loss if stayed |
# |---:|---:|---:|
# | 0.10 | 2.303 | 0.105 |
# | 0.50 | 0.693 | 0.693 |
# | 0.90 | 0.105 | 2.303 |
#
# Training starts with provisional weights, calculates how the loss would change if each weight moved slightly and updates them. A model that repeatedly underpredicts cancellations for long lead times has evidence to raise their score. Regularisation discourages extreme weights from a few unusual bookings.
#
# ### Probability, ranking and action
#
# A model can put guests in the right order while doubling almost every risk estimate. The call list might remain useful but the hotel could overbook. Test calibration by comparing mean risk and observed fraction in similar bands. A band with only two bookings is weak evidence even when both cancel.
#
# **Check yourself.** Adding a constant to every score keeps the order unchanged. Would the number exceeding 0.5 remain unchanged? It can move because the sigmoid crosses 0.5 at score zero. The next lesson separates the ranking decision from the threshold decision.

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
