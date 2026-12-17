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
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M15.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m15)

# %%
# ## The final product is a decision someone else can audit
#
# Your team has a prediction, a business constraint and a deadline. Before fitting, write one sentence that names the decision maker, the action, the unit of analysis and the time the action occurs. For example, the reservations manager will choose up to 50 bookings from tomorrow’s arrivals for reminder calls at 5 pm today. This determines which features are legitimate and how performance should be measured.
#
# ### Separate prediction from intervention
#
# An accurate forecast of cancellations can still be a poor guide to reminders. Some high-risk guests have already changed flights and cannot be persuaded. Others would stay with no call. The quantity the business ultimately needs is the change caused by contact. Historical risk can help decide where to test, but a randomised comparison is needed to measure the added value of the new policy reliably.
#
# Suppose 100 contacted guests generate ₹42,000 of contribution before call costs. Another 100 comparable, randomly withheld guests generate ₹39,000. The observed difference is ₹30 per assigned guest. Calls cost ₹40 each. Net incremental contribution is therefore −₹10 per guest. Comparing the contacted group only with zero revenue would have made almost any programme look successful.
#
# ### Register the comparison
#
# Write down the baseline, the candidate, the split and the metric before accessing the assessment batch. A baseline must be feasible under the same constraints. Comparing a model allowed 50 calls with a rule allowed only ten confuses a larger budget with better ranking. Include no action when spending nothing is a realistic alternative.
#
# For a time series, move the origin forward. For multiple purchases by the same customer, decide whether the task is predicting another purchase for known customers or generalising to new customers. The latter needs distinct customers across partitions. For each choice, specify when outcomes mature.
#
# ### Hand over a reproducible record
#
# A peer should be able to find one booking, reconstruct its available features, reproduce its score and determine why it landed above or below the cutoff. Record input version, package versions, seeds, transformations, comparison table and decision rule. Use a stable tie-breaker and report the number of affected rows. Keep holdout labels away from model authors until their code is frozen.
#
# **Defence question.** If the intervention becomes half as effective, which part of your analysis changes? The stored risk scores may stay exactly the same. Expected value, optimal contact volume and the launch recommendation can all change. Show this distinction in the memo.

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
