# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#M15) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m15-capstone-and-peer-audit/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m15-capstone-and-peer-audit/lesson.py)
#
# # Would another team make the same decision?
#
# **M15 · Capstone and peer audit**
#
# Act as the hotel’s analytics team. You have 50 possible reminders per 200 guests. Deliver a transparent recommendation that a second team can rerun. Use the worked example to learn the audit procedure, then choose a new brief.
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
# ## 01 / Agree on the decision before fitting
# The business question is whom to contact. The statistical target is cancellation. A contact costs ₹40. Suppose a timely warning could recover ₹120 per would-be cancellation. The gain depends on an assumption about intervention, which historical data alone cannot identify.

# %%
from sklearn.linear_model import LogisticRegression
features = ["lead","prepaid","nights"]
X, y = df[features], df.cancelled
model = LogisticRegression().fit(X.iloc[:600], y.iloc[:600])
risk = model.predict_proba(X.iloc[600:800])[:,1]
actual = y.iloc[600:800].to_numpy()
def policy(prob,labels,budget,value=120):
    ids = np.argsort(-prob,kind="stable")[:budget]
    hits = int(labels[ids].sum())
    return hits, value*hits-40*len(ids)
print("No calls",policy(risk,actual,0))
print("First arrivals",policy(np.ones(len(actual)),actual,50))

# %%
# ### Write the break-even condition
#
# |Calls|Cost (₹)|Hits|Required recovery per hit (₹)|
# |---|---|---|---|
# |50|2,000|20|100|
# |50|2,000|25|80|
# |50|2,000|40|50|
#
# These are hypothetical response scenarios. Only a controlled study can tell you how often a contacted guest changes behaviour.

# %%
# ## 02 / Select a policy before testing
# Compare prespecified capacities on validation rows only. Stable sorting resolves ties by original row order. If gains tie, choose fewer calls. The zero-contact baseline protects against an intervention that costs more than it returns.

# %%
choices = [0,10,20,30,40,50]
gains = [policy(risk,actual,n)[1] for n in choices]
chosen = choices[int(np.argmax(gains))]
print("Chosen calls",chosen)
plt.bar(choices,gains,width=7)
plt.axhline(0,color="grey")
plt.xlabel("Calls")
plt.ylabel("Assumed net value (INR)")
plt.title("Capacity selected on validation bookings")
plt.show()

# %%
# ## 03 / Audit a fixed recommendation
# Use the last 200 rows once for this worked demonstration. These public rows were also used in M08, so the class must use a different batch for assessed work.

# %%
final = model.predict_proba(X.iloc[800:])[:,1]
labels = y.iloc[800:].to_numpy()
assert len(labels)==200 and chosen<=50
for value in [60,120,180]:
    print("Value per hit",value,"Hits, net INR",policy(final,labels,chosen,value))
print("Booking rows to audit",800+np.argsort(-final,kind="stable")[:chosen][:5])

# %%
# The three outcomes change assumed recoverable value without changing the chosen audience. A result that depends on optimistic assumptions warrants a small controlled pilot. To measure true lift compare net contribution per assigned guest in randomised treatment and control groups.
#
# ## 04 / Deliver and defend
# Choose a brief in the [project handbook](https://github.com/businessanalyticslab/mlpa/tree/main/projects). Freeze the evaluation rule before opening the assessment batch. Submit runnable code, a one-page decision memo, an audit log and a three-minute oral defence. A reviewer must reproduce one number without guidance.

# %%
# ## Reading the result
# The chosen 50 calls cover 36 historical cancellations. Break-even recovery is ₹2,000 divided by 36, about ₹55.56 per hit.

# %%
# ## In class · 60 minutes
# Choose one of the three briefs. Write the decision, deadline, target, available fields and error costs first. Compare a simple policy and a challenger. Have another team rerun the code, change one constraint and record whether the decision survives.
#
# **Exit question** · Why keep a final batch separate? Choose between “To assess a frozen rule” and “To keep tuning until it wins”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m15-capstone-and-peer-audit/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
