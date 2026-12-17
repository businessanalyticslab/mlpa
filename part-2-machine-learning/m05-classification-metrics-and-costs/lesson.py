# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#M05) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m05-classification-metrics-and-costs/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m05-classification-metrics-and-costs/lesson.py)
#
# # Who gets one of 50 reminder calls?
#
# **M05 · Classification metrics and cost**
#
# You can call at most 50 guests. A false alarm wastes staff time. A missed cancellation can leave a room unsold. Work on validation data and make the trade-off explicit.
#
# **Simulated data** · One booking known at reservation time. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#bookings). The setup recreates these rows offline.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M05.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m05)

# %%
# ## A score is only useful after you choose an action
#
# Stand at the hotel desk with 200 reservations and 50 calls. The model supplies one continuous score per booking. The manager needs a yes or no decision. A threshold says “call if the score reaches this level”. A capacity rule says “take the highest scores until we run out of time”. A fixed threshold may produce far more calls on a busy day. A fixed count can force low-value calls on a quiet one.
#
# ### Read a confusion matrix in two directions
#
# Assign “positive” to cancellation. A positive prediction places the guest on the call list. The true outcome comes from historical reservations, before a new policy changes behaviour. In our worked case the 50 selected include 28 cancellations and 22 stays. Among the 150 others, 31 cancelled and 119 stayed.
#
# Read down the selected column to answer the caller’s question. Of the people I call, how many were at risk? Precision is 28/50. Read along the cancelled row to answer the manager’s question. How many of the cancellations did we cover? Recall, also called sensitivity, is 28/59. Specificity is 119/141 among guests who stayed. Accuracy counts correct decisions of either kind, 147/200. Always predicting stay gets 141/200 right and catches no cancellations.
#
# The F1 score is 2 × TP divided by 2 × TP + FP + FN. This gives 56/109, about 0.514. It balances precision and recall without assigning a rupee value to either error. A hotel with real costs should examine those costs directly.
#
# ### Move the threshold one guest at a time
#
# Lowering a threshold adds guests. Recall cannot decrease. Precision can move either way. A precision–recall curve traces these pairs. A ROC curve instead plots recall against the false positive rate, FP divided by all actual stays. ROC AUC describes how often a randomly chosen canceller outranks a randomly chosen guest who stayed, giving ties half credit. Neither area tells us the exact gain at capacity 50.
#
# ### Derive a call rule
#
# Suppose a successful rescue is worth ₹200 and a call prevents half of otherwise certain cancellations. Expected recovery is risk × 0.5 × ₹200. Pay ₹40 only if this exceeds the cost. Break-even risk is 0.40. At 0.60 the expected net is ₹20. If only one in five can be persuaded, even risk 1 barely covers cost.
#
# **Pause.** Would you treat a fall in measured cancellations after calling as proof the old predictions were poor? The action can change the outcome. Keep a randomised comparison group to estimate that effect. The historical confusion matrix evaluates identification, while an experiment evaluates intervention.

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
# ## 01 / Turn scores into decisions
# Recreate M04. A threshold of 0.5 is one policy. Sorting risk from high to low enforces capacity directly. Stable sorting uses booking order to break ties.

# %%
from sklearn.linear_model import LogisticRegression
features = ["lead","prepaid","nights"]
X, y = df[features], df.cancelled
model = LogisticRegression().fit(X.iloc[:600], y.iloc[:600])
risk = model.predict_proba(X.iloc[600:800])[:,1]
actual = y.iloc[600:800].to_numpy()
order = np.argsort(-risk,kind="stable")
print("Calls at 0.5",(risk>=.5).sum())
print("First 5 booking rows",600+order[:5])

# %%
# ### Audit the 50-call policy
#
# |Actual outcome|Selected|Unselected|
# |---|---|---|
# |Cancelled|28 true positives|31 false negatives|
# |Stayed|22 false positives|119 true negatives|
#
# Total guests = 200. Precision = 28/50. Recall = 28/59. The 22 unnecessary calls and the 31 missed opportunities have different costs.

# %%
# ## 02 / Count four outcomes
# A true positive is a selected booking that subsequently cancels in our historical data. Precision is the fraction of calls reaching would-be cancellers. Recall is the fraction of all cancellations covered. They have different denominators.

# %%
from sklearn.metrics import confusion_matrix
def evaluate(n):
    selected = np.zeros(len(risk),dtype=int)
    selected[order[:n]] = 1
    tn,fp,fn,tp = confusion_matrix(actual,selected,labels=[0,1]).ravel()
    return [n,tn,fp,fn,tp,tp/n if n else np.nan,tp/(tp+fn)]
result = pd.DataFrame([evaluate(n) for n in [0,10,20,30,40,50]],
                      columns=["calls","TN","FP","FN","TP","precision","recall"])
print(result.round(3))

# %%
# The zero-call policy has undefined precision. For any row, TP + FN equals all cancellations. Precision need not fall with every extra call.
# ## 03 / Price the mistakes
# Charge ₹40 per call and an assumed avoidable loss per missed cancellation. This proxy assumes contacting a future canceller avoids that loss. Test the assumption before using it to forecast savings.

# %%
for loss in [50,100,300]:
    cost = 40*result.calls + loss*result.FN
    print(loss,"best tested capacity",result.calls.loc[cost.idxmin()])
    plt.plot(result.calls,cost,marker="o",label=f"Miss INR {loss}")
plt.xlabel("Calls")
plt.ylabel("Policy cost (INR)")
plt.title("The preferred call volume depends on avoidable loss")
plt.legend()
plt.show()

# %%
# A guest at high risk might ignore reminders. Randomly withhold some calls among equally eligible guests and compare net contribution. Risk and responsiveness answer different questions.

# %%
# ## Reading the result
# With 50 calls, 28 cancellations are reached and 31 missed. That gives 56% precision and about 47.5% recall.

# %%
# ## In class · 15 minutes
# Set the call cost to ₹65 and the missed loss to ₹120. Evaluate every capacity from 0 to 50, plot cost and propose a tie-break. Explain how the best policy changes if only half the missed loss can be avoided.
#
# **Exit question** · Which denominator belongs to recall? Choose between “All actual cancellations” and “All calls”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m05-classification-metrics-and-costs/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
