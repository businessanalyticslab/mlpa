# Python cell script · M05 · Classification metrics and cost
# https://businessanalyticslab.github.io/mlpa/guides/M05.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M05.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m05-classification-metrics-and-costs/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m05-classification-metrics-and-costs/practice.ipynb)
# # M05 · Classification metrics and cost
#
# ### Four calls, three cancellations
#
# Ten guests booked. The desk calls four. Two called guests and one uncalled guest cancel. How successful was the queue?

# %%
found, false_alerts, missed = 2, 2, 1
print("Precision", found / (found + false_alerts))
print("Recall", round(found / (found + missed), 3))

# Half the calls reached guests who cancelled. The same two cases represent two thirds of all cancellations. Precision looks down the call list. Recall looks across the cancellations.
#
# **Check yourself.** How many cancellations did those calls prevent?
#
# **Reasoning.** The historical table cannot answer. Compare equivalent eligible guests randomly assigned to a call or usual service.
# ![Which group is the denominator? Calls — Precision. Cases — Recall.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/M05.png)
# ### The business decision
#
# The reservation manager has fifty calls left before lunch. Finance wants every empty room prevented. Guest services wants loyal customers left alone. Work out which promise the data can actually support.
#
# |Question|What matters in this case|
# |---|---|
# |What is one observation?|One eligible guest|
# |What are we trying to learn?|Historical cancellation|
# |Which evidence is unavailable at decision time?|Post-call response|
# |What can the team do?|Choose a contact queue|
#
# Precision measures workload quality. Incremental rescue measures the effect of intervention. They need different evidence.
#
# Predict an outcome before running the case. Compare it with the evidence and give one reason you might change your mind. The final brief asks you to defend your choice.
# ### Try this in class
#
# Hand ten students hidden outcome cards. Give four students a visible alert badge. Ask the class to commit to calls before it can see the outcomes. Arrange two cancellations inside the badge group and one outside. Then uncover the cards.
#
# **Check yourself.** What did the group discover?
#
# **Reasoning.** Two of four calls find a cancellation. Two of three cancellations enter the queue. The seven stays consist of two false alerts and five people left alone. Precision is one half, recall two thirds and specificity five sevenths. No card tells us whether a conversation would save that booking.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M05.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m05)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Try the final task before opening the worked answers or comparing your approach with a partner.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m05-classification-metrics-and-costs/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m05-classification-metrics-and-costs/lesson.py)
# ## 01 · Open the case file
# Our working file is [bookings.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv). One row represents **one eligible guest**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
#
# `df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv")`
#
# The first number in shape is the number of observations. The second is the number of fields, including any answer column. Look at the first few entries and describe one row in everyday language. The display is deliberately narrow for wide files. The remaining fields stay available to Python.

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

def load_table(name):
    filename = name + ".csv"
    for folder in (Path("data"),Path("../../data")):
        if (folder/filename).exists():
            return pd.read_csv(folder/filename)
    return pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/"+filename)
df=load_table("bookings")
print(df.shape)
display(df.iloc[:4,:8])

# ## 02 · Audit before you fit
# Check for incomplete rows and apparent duplicates. Before changing anything, ask what makes two observations distinct. A repeated feature pattern may describe two different customers. A missing value may be a measurement problem. Inspect a few examples and document why you keep or exclude them.

# %%
print("Incomplete rows", df.isna().any(axis=1).sum())
print("Exact repeats", df.duplicated().sum())
display(df.iloc[:, :7].describe(include="all").T.round(2))

# ## 03 · Seat the guests in four rooms
# Imagine a desk that predicts cancellation whenever risk reaches 0.4. First split the bookings into called and uncalled. Then reveal who cancelled in the historical records. A true positive is a flagged cancellation. A false positive is an alert for someone who stayed. A false negative is a cancellation outside the queue. The remaining stays are true negatives. We are replaying choices without making real calls.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

X = df[["lead", "prepaid", "nights"]]
y = df.cancelled
m = LogisticRegression(max_iter=1000).fit(X[:600], y[:600])
p = m.predict_proba(X[600:800])[:, 1]
truth = y[600:800].to_numpy()


def counts(t):
    return confusion_matrix(truth, p >= t, labels=[0, 1]).ravel()


tn, fp, fn, tp = counts(0.4)
view = pd.DataFrame(
    {"Flagged": [tp, fp], "Unflagged": [fn, tn]},
    index=["Cancelled", "Stayed"],
)
view.index.name = "Actual outcome"
view.columns.name = "Guests"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot.bar(
    ax=ax,
    rot=28,
    width=0.76,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **Cancelled** on the actual outcome axis, read **Flagged** as 34 and **Unflagged** as 25.
#
# Add both bars in each row to recover the actual population. Add the flagged bars to recover workload. The matrix knows the historical outcome. It cannot reveal which cancellations a call would have prevented.
# ### Method notes
#
# **`LogisticRegression`**  The word regression refers to fitting the underlying score. The estimator produces class probabilities and class decisions. Its default regularisation discourages very large coefficients. C controls the inverse strength of that penalty. max_iter is a limit for the numerical solver. Increasing it can help convergence but does not add new evidence.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`predict_proba`**  One incoming row produces one row of class probabilities. Look up the ordering in classes_. The slice [:, 1] keeps the second column for every row. It represents the positive event here because the classes are ordered zero then one. A score needs calibration evidence before using it to provision rooms or staff.
#
# **`confusion_matrix`**  Rows describe observed classes and columns describe predictions. Explicit label order keeps the table stable even when a sample lacks a class. With zero followed by one, reading across both rows yields true negatives, false positives, false negatives and true positives.
#
# **`ravel`**  A flattened array can be a view. The default traversal reads across the last axis first. Keep the original shape and traversal convention with saved features so a future reader can reconstruct the image.
# **Check yourself.** Which cell represents an inconvenient call to a loyal guest?
#
# **Reasoning.** A false positive. A positive label here means cancellation.
# ## 04 · Change the denominator
# Precision asks how many flags correspond to cancellations. Recall asks how many cancellations were found. Specificity asks how many stays were left alone. F1 is the harmonic mean of precision and recall. It falls sharply when one is poor and ignores true negatives. A manager who values quiet treatment of reliable guests should inspect specificity too.

# %%
from sklearn.metrics import precision_score, recall_score, f1_score

ts = np.arange(0.1, 0.81, 0.1).round(2)


def rates(t):
    a, b, c, d = counts(t)
    return [
        precision_score(truth, p >= t, zero_division=0),
        d / (c + d),
        a / (a + b),
        f1_score(truth, p >= t, zero_division=0),
    ]


view = pd.DataFrame(
    [rates(t) for t in ts],
    index=ts,
    columns=["Precision", "Recall", "Specificity", "F1"],
)
view.index.name = "Risk threshold"
view.columns.name = "Rate"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot(
    ax=ax,
    marker="o",
    ms=4,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **0.8** on the risk threshold axis, read **Precision** as 1 and **Recall** as 0.0339.
#
# Increasing the cutoff cannot increase the set of flagged bookings. Precision can move unevenly when a few occupants leave the queue. We display zero by convention if there are no flagged guests, where precision is undefined.
# **Check yourself.** Which measure matters when missed cases are especially costly?
#
# **Reasoning.** Prioritise recall subject to a workload and false alarm limit.
# ## 05 · Read a ranking curve
# Slide the threshold over every distinct score. The ROC curve plots recall against the share of actual negatives flagged. The diagonal is the expected performance of random ranking. ROC area summarises how often a random positive outranks a negative with half credit for ties. The precision–recall curve instead asks about queue quality as coverage grows.

# %%
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay

fig, ax = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
RocCurveDisplay.from_predictions(truth, p, ax=ax[0], plot_chance_level=True)
PrecisionRecallDisplay.from_predictions(
    truth, p, ax=ax[1], plot_chance_level=True
)
plt.show()

# The reference precision is the cancellation share. A model with respectable ROC area might still send too many unnecessary calls in a rare-event business. Locate the region the desk can operate in. Area across every possible cutoff is a secondary consideration.
# **Check yourself.** Why will precision change across hotels?
#
# **Reasoning.** The prevalence and customer mix can change even when sensitivity and specificity remain similar.
# ## 06 · Put a price on the two mistakes
# Suppose an unnecessary contact costs ₹20 and an unflagged cancellation carries a planning penalty of ₹100. These numbers are illustrative decision weights. They omit the possibility that a called guest cancels anyway. Multiply each cell count by its own cost and add. Then repeat with a ₹40 missed-case penalty.

# %%
def bill(t, cost):
    tn, fp, fn, tp = counts(t)
    return 20 * fp + cost * fn


view = pd.DataFrame(
    {str(c) + " per miss": [bill(t, c) for t in ts] for c in [40, 100]},
    index=ts,
)
print(view.idxmin())
view.index.name = "Threshold"
view.columns.name = "Assumed penalty (INR)"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot(
    ax=ax,
    marker="o",
    ms=4,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **0.3** on the threshold axis, read **40 per miss** as 1,340 and **100 per miss** as 2,240.
#
# A different exchange rate between mistakes can move the lowest point. The low-cost threshold might need more staff than exist. Apply the capacity rule before recommending it. Validation minima are estimates, not guarantees.
# **Check yourself.** Where should cost assumptions come from?
#
# **Reasoning.** Use staffing records, booking margins, guest feedback and a test of intervention effectiveness.
# ## 07 · Fifty places in the queue
# Sorting scores and taking the first fifty directly controls workload. A fixed threshold allows volume to fluctuate. At tied scores a stable sort preserves input order, which could favour a particular channel. Declare a tie rule and check whom it affects. Compare the ranked queue with the expected result of drawing guests randomly.

# %%
order = np.argsort(-p, kind="stable")
n = np.arange(0, 101, 10)
view = pd.DataFrame(
    {
        "Ranked": [truth[order[:i]].sum() for i in n],
        "Random expectation": n * truth.mean(),
    },
    index=n,
)
print("Boundary", p[order[49:51]])
view.index.name = "Calls allocated"
view.columns.name = "Historical cancellations covered"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot(
    ax=ax,
    marker="o",
    ms=4,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **50** on the calls allocated axis, read **Ranked** as 28 and **Random expectation** as 14.75.
#
# At fifty calls the height of the curve is historical coverage. Its increase between forty and fifty is the yield of the last ten slots. The first few calls can look attractive while later additions barely improve coverage.
# **Check yourself.** Should the hotel always fill fifty places?
#
# **Reasoning.** Only if expected incremental benefit exceeds the marginal cost and the contact is appropriate.
# ## 08 · Risk versus persuasion
# Suppose each rescued stay contributes ₹900 and an attempted call costs ₹18. A flagged booking might be a customer who has already booked another hotel. Let the rescue fraction describe the share of otherwise cancelling guests who stay because of outreach. Vary it while keeping the queue fixed. This is a scenario analysis until a trial supplies evidence.

# %%
covered = truth[order[:50]].sum()
r = np.arange(0, 0.31, 0.05).round(2)
view = pd.DataFrame(
    {"Rescue value": 900 * r * covered, "Contact cost": 18 * 50}, index=r
)
print("Break even", 900 / (900 * covered))
view.index.name = "Rescue fraction"
view.columns.name = "INR"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot(
    ax=ax,
    marker="o",
    ms=4,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **0.0** on the rescue fraction axis, read **Rescue value** as 0 and **Contact cost** as 900.
#
# The first curve increases because we assumed a common rescue fraction. The cost is fixed. The point where they meet is a minimum effect requirement. Compare equivalent eligible guests assigned to a call or normal service to estimate the actual difference.
# **Check yourself.** Why avoid comparing called guests with all others?
#
# **Reasoning.** The queue deliberately contains higher-risk guests. Selection can disguise an effective intervention.
# ## 09 · Compare the same observations
# Compare no action with reserving staff attention for the first fifty guests. In this separate scenario reserve ₹20 per flagged booking and charge ₹100 per unflagged cancellation. This is a planning score, not revenue.
#
# Use the same rows for both methods. Subtract the new cost from the original cost. A positive saving favours the new method. A negative value means that case became worse.

# %%
d = df.iloc[600:800]
called = np.zeros(len(d), bool)
called[order[:50]] = True
before_cost = np.asarray(100 * d.cancelled, dtype=float)
after_cost = np.asarray(np.where(called, 20, 100 * d.cancelled), dtype=float)
print(len(before_cost), len(after_cost))


# %%
paired = pd.DataFrame(
    {"A": before_cost, "B": after_cost, "group": np.asarray(d.prepaid)}
)
assert paired.notna().all().all()
display(paired.head())


# %%
paired["saving"] = paired.A - paired.B
display(paired.head(1))


# %%
print(paired[["A", "B", "saving"]].mean())


# %%
paired["change"] = np.select(
    [paired.saving > 1e-8, paired.saving < -1e-8],
    ["Better", "Worse"],
    default="Tie",
)
print(paired.change.value_counts())


# %%
counts = paired.change.value_counts().reindex(
    ["Better", "Tie", "Worse"], fill_value=0
)
fig, ax = plt.subplots(figsize=(7, 2.6), layout="constrained")
bars = ax.barh(counts.index, counts, color=["#00695c", "#82918f", "#b34b19"])
ax.bar_label(bars)
ax.set_xlabel("Paired observations")
ax.margins(x=0.13)
plt.show()

# The flag penalty applies even to correctly identified risks. Historical outcomes tell us who would enter a queue. A trial is required before attributing any recovered room to the action.
# ## 10 · Who carries the downside?
# A team may accept a small average loss in exchange for more consistent service to a group exposed to larger harms. Another may need a clear minimum improvement in every group before rollout. State the rule before seeing the breakdown. Choose a column already meaningful in the case and check both average and total. They answer different management questions.
#
# An average gives a sense of typical exposure for someone in that group. A total gives an indication of how much that group contributes to the portfolio result. A small group can experience the largest deterioration per person and still leave barely a mark on the total. Keep groups with few examples visible and resist precise claims about them.

# %%
summary = paired.groupby("group").saving.agg(["size", "mean", "sum"])
display(summary)


# %%
print("Rows accounted for", summary["size"].sum() == len(paired))


# %%
print("Equal group weights", summary["mean"].mean())


# %%
print("Observed mix", np.average(summary["mean"], weights=summary["size"]))


# %%
fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
ax.barh(
    summary.index.astype(str),
    summary["mean"],
    color=np.where(summary["mean"] >= 0, "#00695c", "#b34b19"),
)
ax.axvline(0, color="#273847")
ax.set_xlabel("Mean saving in rupees of assumed planning penalty")
plt.show()

# The weighted calculation should reproduce the overall mean. The equally weighted calculation describes a hypothetical mix where every group contributes equally. Neither automatically represents next month. Ask operations for a forecast of the incoming mix and test a proposal under both ordinary and difficult conditions.
# ## 11 · Could a few observations change the story?
# Imagine drawing the same number of cases from this file with replacement. Some appear twice, some disappear. Keep the comparison between A and B intact by sampling complete differences. Calculate their average. Repeating this exercise creates a bootstrap distribution. Its spread shows how sensitive this summary is to the particular observations represented in the file.
#
# The fitted models stay fixed. We are not repeating training, choosing new settings or simulating new competitors. A narrow range cannot repair leakage or biased selection. If several rows describe the same person or week, sample those independent units together for a serious analysis. A class demonstration on individual rows is only a first check.
#
# Use the middle ninety percent of simulated means as a descriptive sensitivity range. A range that crosses zero allows reversals under these resampled mixes. A range entirely on one side still leaves the practical question of how large an improvement would justify the change.

# %%
gains = paired.saving.to_numpy()
draw_rng = np.random.default_rng(42)
print(draw_rng.choice(gains, size=5))


# %%
draws = np.array(
    [
        draw_rng.choice(gains, size=len(gains), replace=True).mean()
        for _ in range(1000)
    ]
)
print(draws[:5])


# %%
limits = np.quantile(draws, [0.05, 0.5, 0.95])
print(limits)


# %%
print("Resampled means below zero", sum(draws < 0))


# %%
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
ax.hist(draws, bins=22, color="#00695c")
ax.axvline(0, ls="--", color="#b34b19", label="No improvement")
ax.axvline(gains.mean(), color="#373584", label="Recorded mean")
ax.set(xlabel="Mean paired saving", ylabel="Resamples")
ax.legend(frameon=False)
plt.show()


# %%
print("Largest absolute difference", np.abs(gains).max())


# %%
print(
    "Average without largest absolute case",
    np.delete(gains, np.argmax(abs(gains))).mean(),
)


# %%
print(
    "Reversal check",
    np.sign(gains.mean())
    != np.sign(np.delete(gains, np.argmax(abs(gains))).mean()),
)

# Removing one influential record is a sensitivity question. The original result remains the primary comparison unless the underlying observation is demonstrably wrong. If a sign turns on one example, retrieve that example, document what happened and request another period before making an expensive commitment.
#
# **Brief the room.** Draw a horizontal line at zero and mark the recorded mean and both ends of the resampling range. Explain what uncertainty this drawing leaves out. Name a condition under which you would deliberately choose the method with the higher recorded cost.
# ## 12 · Worked lab · Classification metrics and cost
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### A score is only useful after you choose an action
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

# ### Turn scores into decisions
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

# ### Audit the 50-call policy
#
# |Actual outcome|Selected|Unselected|
# |---|---|---|
# |Cancelled|28 true positives|31 false negatives|
# |Stayed|22 false positives|119 true negatives|
#
# Total guests = 200. Precision = 28/50. Recall = 28/59. The 22 unnecessary calls and the 31 missed opportunities have different costs.
# ### Count four outcomes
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

# The zero-call policy has undefined precision. For any row, TP + FN equals all cancellations. Precision need not fall with every extra call.
# ### Price the mistakes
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

# A guest at high risk might ignore reminders. Randomly withhold some calls among equally eligible guests and compare net contribution. Risk and responsiveness answer different questions.
# ### Reading the result
# With 50 calls, 28 cancellations are reached and 31 missed. That gives 56% precision and about 47.5% recall.
# ### In class · 15 minutes
# Set the call cost to ₹65 and the missed loss to ₹120. Evaluate every capacity from 0 to 50, plot cost and propose a tie-break. Explain how the best policy changes if only half the missed loss can be avoided.
#
# **Exit question** · Which denominator belongs to recall? Choose between “All actual cancellations” and “All calls”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`zeros`**  A zero-initialised buffer is appropriate for accumulated counts. Keep a separate observation mask if unobserved cells must be distinguished from real zeros. Pass dtype explicitly when integer storage matters.
# ## 13 · Independent management brief
# Prepare a queue for 25 and 50 contacts. Test whether the last 25 calls pay for themselves if each costs ₹18 and a saved room contributes ₹900. Report the minimum extra saves.
#
# ### Prepare a two-minute recommendation
#
# Give your audience the decision in the first sentence. Show one figure with a labelled unit, the alternative it beats and the number of observations behind the comparison. State the price of the most important mistake. If that price is an assumption, show where a different price would reverse your recommendation.
#
# Ask a colleague to reproduce one value without opening your output. Reconcile the input file, order of operations and interpretation of the result. Keep a record of disagreements. Close with the name of the person who can pause the decision and the observation that would justify doing so.
#
# |Assessment|What earns credit|Marks|
# |---|---|---:|
# |Business judgement|A feasible action, an alternative and a measurable outcome|5|
# |Model understanding|Walk one case through the method and explain an assumption|5|
# |Visual evidence|Accurate units, honest comparison and a clearly labelled uncertainty|5|
# |Independent check|Reproducible calculation, stress test and limitation|5|
# ### Worked solution
#
# The extra calls cost ₹450. One additional saved room would cover the cost in a realised group. Across repeated groups the break-even expectation is half a saved stay. Estimate a causal improvement by comparing marginal eligible guests assigned to outreach and normal service.
#
# **Return to your first call.** Precision measures workload quality. Incremental rescue measures the effect of intervention. They need different evidence. Explain whether your recommendation changed and name the specific result that influenced it.
# **Compare with another method.** Where did the ranking probabilities come from, and are they credible forecasts? Explore [Logistic regression](https://businessanalyticslab.github.io/mlpa/guides/M04.html).
# ## 14 · Method index
#
# |Method|First use|
# |---|---|
# |`agg`|Section 10|
# |`arange`|Section 04|
# |`argmax`|Section 11|
# |`argsort`|Section 07|
# |`array`|Section 11|
# |`astype`|Section 10|
# |`average`|Section 10|
# |`axvline`|Section 10|
# |`bar`|Section 03|
# |`bar_label`|Section 09|
# |`barh`|Section 09|
# |`binomial`|Section 12|
# |`choice`|Section 11|
# |`confusion_matrix`|Section 03|
# |`DataFrame`|Section 03|
# |`default_rng`|Section 11|
# |`describe`|Section 02|
# |`duplicated`|Section 02|
# |`fit`|Section 03|
# |`groupby`|Section 10|
# |`idxmin`|Section 06|
# |`isna`|Section 02|
# |`legend`|Section 03|
# |`LogisticRegression`|Section 03|
# |`mean`|Section 07|
# |`plot`|Section 04|
# |`predict_proba`|Section 03|
# |`quantile`|Section 11|
# |`ravel`|Section 03|
# |`read_csv`|Section 01|
# |`reindex`|Section 09|
# |`subplots`|Section 03|
# |`value_counts`|Section 09|
# |`where`|Section 09|
# |`zeros`|Section 09|
