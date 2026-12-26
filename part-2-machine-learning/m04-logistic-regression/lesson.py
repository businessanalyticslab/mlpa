# Python cell script · M04 · Logistic regression
# https://businessanalyticslab.github.io/mlpa/guides/M04.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M04.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m04-logistic-regression/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m04-logistic-regression/practice.ipynb)
# # M04 · Logistic regression
#
# ### Double the odds
#
# A hotel expects one cancellation for every three stays. Another booking type has twice those odds. Does that turn 25% into 50%?

# %%
print("Original", 1 / (1 + 3))
print("Double odds", 2 / (2 + 3))

# Two cancellations for three stays make five bookings. The new risk is 40%. Logistic regression lets us add evidence on a score scale and then convert the result back to probability.
#
# **Check yourself.** How many cancellations would you expect among twenty similar guests at the new risk?
#
# **Reasoning.** Eight in expectation. A particular group can produce a different count.
# ![Which question are we answering? Probability — Out of all bookings. Odds — Compared with stays.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/M04.png)
# ### The business decision
#
# Thirty guests reach the same cancellation score. The general manager wants a list of the ten who will cancel. What can you honestly give them instead?
#
# |Question|What matters in this case|
# |---|---|
# |What is one observation?|One booking|
# |What are we trying to learn?|Cancellation before arrival|
# |Which evidence is unavailable at decision time?|A later cancellation request|
# |What can the team do?|Plan rooms and staffing|
#
# A risk estimate represents uncertainty. It becomes a workload only when somebody defines an action.
#
# Predict an outcome before running the case. Compare it with the evidence and give one reason you might change your mind. The final brief asks you to defend your choice.
# ### Try this in class
#
# Place three blue stay tokens and one orange cancellation token in a cup. Double the number of orange tokens without moving the blue ones. Ask students to forecast the new cancellation probability before counting everything again.
#
# **Check yourself.** What did the group discover?
#
# **Reasoning.** The orange count rose from one to two and the ratio to blue doubled. The total also rose from four to five. The probability therefore rose from one quarter to two fifths. This change is smaller than doubling the original probability.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M04.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m04)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Try the final task before opening the worked answers or comparing your approach with a partner.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m04-logistic-regression/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m04-logistic-regression/lesson.py)
# ## 01 · Open the case file
# Our working file is [bookings.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv). One row represents **one booking**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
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

# ## 03 · A probability is a planning quantity
# Ten reservations with a cancellation probability of 0.3 contribute three expected cancellations. The hotel cannot identify three particular guests from that statement. A linear probability rule can produce impossible values above one or below zero. Logistic regression first adds evidence on an unrestricted scale, then squeezes the total into a probability. A score of zero sits at the midpoint.

# %%
z = np.arange(-4, 5)
sig = lambda x: 1 / (1 + np.exp(-x))
view = pd.DataFrame(
    {"Logistic": sig(z), "Straight line": 0.5 + 0.25 * z}, index=z
)
view.index.name = "Evidence score"
view.columns.name = "Probability scale"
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
# At **-4** on the evidence score axis, read **Logistic** as 0.018 and **Straight line** as -0.5.
#
# The sigmoid flattens toward both ends. Moving from zero to one changes probability more than moving from three to four. This explains why the same coefficient has different visible impacts for different guests.
# **Check yourself.** What is the probability at −1?
#
# **Reasoning.** About 0.269. The score is allowed to be negative while the probability stays positive.
# ## 04 · Think in odds
# With one cancellation for every three stays the odds are one to three. The probability is one in four. Divide p by 1−p for odds, take the natural logarithm for log odds and add evidence there. A coefficient of log two doubles the odds. It does not double the probability. Convert back by dividing the new odds by one plus those odds.

# %%
p = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9])
odds = p / (1 - p)
view = pd.DataFrame(
    {"Before": p, "Double odds": 2 * odds / (1 + 2 * odds)}, index=p
)
view.index.name = "Initial probability"
view.columns.name = "Probability"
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
# At **0.9** on the initial probability axis, read **Before** as 0.9 and **Double odds** as 0.9474.
#
# At 25 percent the odds move from one third to two thirds. Two cancellations alongside three stays make 40 percent. At 50 percent the new probability is about 67 percent. Apply that distinction to promotional claims.
# **Check yourself.** Can a large odds ratio have a small absolute effect?
#
# **Reasoning.** Yes. Doubling very small odds can leave absolute risk low.
# ## 05 · Why confidence matters
# For each observation take the probability assigned to what actually happened. The negative logarithm turns a probability close to one into a tiny penalty. Giving almost no chance to the truth generates a large penalty. Logistic regression fits coefficients by minimising this loss with an optional charge for large coefficients.

# %%
p = np.arange(0.05, 1, 0.1)
view = pd.DataFrame(
    {"Cancelled": -np.log(p), "Stayed": -np.log(1 - p)}, index=p.round(2)
)
view.index.name = "Predicted risk"
view.columns.name = "Log loss"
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
# At **0.05** on the predicted risk axis, read **Cancelled** as 2.9957 and **Stayed** as 0.0513.
#
# A guest who stays despite a 95 percent cancellation forecast costs almost three units of loss. A wrong prediction at 55 percent costs much less. Both mistakes count equally under ordinary accuracy.
# ### Method notes
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** When would the forecast of 0.5 be valuable?
#
# **Reasoning.** When evidence is genuinely balanced, a cautious forecast can be more honest than pretending certainty.
# ## 06 · Read a guest profile
# Use days in advance, prepaid status and length of stay. Each coefficient shifts the cancellation log odds conditional on the other fields. Hold length fixed at three nights. Change one booking characteristic at a time. The generated curves describe the fitted hotel population. Guests who prepay may already be more committed.

# %%
from sklearn.linear_model import LogisticRegression

X = df[["lead", "prepaid", "nights"]]
y = df.cancelled
m = LogisticRegression(max_iter=1000).fit(X[:600], y[:600])
print(pd.Series(np.exp(m.coef_[0]), index=X.columns))
days = np.arange(0, 121, 15)
view = pd.DataFrame(
    {
        name: m.predict_proba(
            pd.DataFrame({"lead": days, "prepaid": flag, "nights": 3})
        )[:, 1]
        for flag, name in enumerate(["Flexible", "Prepaid"])
    },
    index=days,
)
view.index.name = "Advance days"
view.columns.name = "Cancellation risk"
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
# At **0** on the advance days axis, read **Flexible** as 0.0663 and **Prepaid** as 0.0269.
#
# Exponentiating a coefficient gives the odds multiplier per unit. For a thirty-day increase raise the daily multiplier to the thirtieth power. A curve can be useful for planning without demonstrating that a deposit causes the gap.
# ### Method notes
#
# **`LogisticRegression`**  The word regression refers to fitting the underlying score. The estimator produces class probabilities and class decisions. Its default regularisation discourages very large coefficients. C controls the inverse strength of that penalty. max_iter is a limit for the numerical solver. Increasing it can help convergence but does not add new evidence.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`predict_proba`**  One incoming row produces one row of class probabilities. Look up the ordering in classes_. The slice [:, 1] keeps the second column for every row. It represents the positive event here because the classes are ordered zero then one. A score needs calibration evidence before using it to provision rooms or staff.
#
# **`enumerate`**  This iterator supplies a counter and an item on each pass. A chosen starting number affects the displayed counter, leaving the underlying sequence positions unchanged. Use it to attach line numbers to an exception report.
# **Check yourself.** How could a hotel learn whether an incentive works?
#
# **Reasoning.** Randomly offer an eligible group the incentive and compare outcomes including lost bookings.
# ## 07 · Calibrate the staffing plan
# A ranking can order guests correctly and still overstate every risk. Calibration asks whether similar forecasts agree with observed frequencies. Sort the validation bookings into five groups. Compare average forecast with observed cancellations. The number of groups trades detail against noise. Here forty guests per band make a single outcome worth 2.5 percentage points.

# %%
risk = m.predict_proba(X[600:800])[:, 1]
audit = pd.DataFrame({"Forecast": risk, "Observed": y[600:800].values})
view = audit.groupby(
    pd.qcut(audit.Forecast.rank(method="first"), 5, labels=False)
).mean()
print(audit.sum())
view.index.name = "Risk band from low to high"
view.columns.name = "Rate"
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
# At **2** on the risk band from low to high axis, read **Forecast** as 0.2458 and **Observed** as 0.175.
#
# The sum of risks is expected cancellations. It can be accurate overall while errors in opposite directions cancel. Look for consistently high estimates before reducing staffing. Validate any recalibration on different bookings.
# **Check yourself.** Does a gap prove systematic bias?
#
# **Reasoning.** No. Small bands fluctuate. Repeat on additional periods and report group counts.
# ## 08 · Rare events and more than two outcomes
# Consider a fraud alert with 90 percent sensitivity and a 5 percent false alarm rate. At low prevalence, even a small false alarm rate acts on a large population. For several exclusive outcomes such as cancellation, no-show and arrival, a multiclass model can use softmax. Exponentiate each score and divide by the sum so the probabilities share one budget.

# %%
rates = np.array([0.001, 0.005, 0.01, 0.05, 0.1])
view = pd.DataFrame(
    {
        "True alerts": 10000 * rates * 0.9,
        "False alerts": 10000 * (1 - rates) * 0.05,
    },
    index=rates,
)
scores = np.array([1.0, 0.0, 2.0])
print(np.exp(scores) / np.exp(scores).sum())
view.index.name = "Event rate"
view.columns.name = "Expected alerts per 10000"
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
# At **0.001** on the event rate axis, read **True alerts** as 9 and **False alerts** as 499.5.
#
# At one percent prevalence expect 90 true alerts and 495 false alarms. A review queue would be mostly ordinary cases. Softmax is appropriate when one and only one outcome occurs. Multiple simultaneous complaints require different labels.
# **Check yourself.** Would an alert justify automatic refusal?
#
# **Reasoning.** A large false alarm burden makes review and a route to correction essential.
# ## 09 · Compare the same observations
# Run the same fitted model with the correct payment field and with a faulty feed that reports every booking as flexible. This simulates repairing a technical failure.
#
# Use the same rows for both methods. Subtract the new cost from the original cost. A positive saving favours the new method. A negative value means that case became worse.

# %%
d = df.iloc[600:800]
p1 = m.predict_proba(d[["lead", "prepaid", "nights"]])[:, 1]
p0 = m.predict_proba(d[["lead", "prepaid", "nights"]].assign(prepaid=0))[
    :, 1
]
before_cost = np.asarray((d.cancelled - p0) ** 2, dtype=float)
after_cost = np.asarray((d.cancelled - p1) ** 2, dtype=float)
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

# Bookings that were already flexible are unchanged. The exercise measures reliance on a field. It cannot show that persuading guests to prepay would cause cancellations to fall.
# ## 10 · Worked lab · Logistic regression
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### From a booking to a probability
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

# ### Convert evidence into probability
# A linear score z can be any number. The logistic curve 1 / (1 + exp(−z)) maps it to a probability between zero and one. At z = 0 the probability is 0.5. A coefficient adds to log odds, so a one-unit change multiplies the odds by exp(coefficient), holding the other predictors fixed.

# %%
z = np.array([-3,-1,0,1,3])
print(pd.DataFrame({"score":z,"probability":1/(1+np.exp(-z))}))
print(df.iloc[:600].groupby("prepaid").cancelled.mean())

# ### Separate odds and probability
#
# |Probability|Odds for cancellation|Log odds|
# |---|---|---|
# |0.20|1 to 4|−1.386|
# |0.50|1 to 1|0|
# |0.80|4 to 1|1.386|
#
# For p = 0.20 the odds are p/(1−p) = 0.25. Doubling odds gives 0.5, which translates to probability 0.5/1.5 = 0.333. Doubling odds does not double probability.
# ### Fit on information available at booking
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

# ### Check calibration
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

# Points above the diagonal indicate underprediction in that band. A tiny band is noisy. A model can rank bookings correctly and still misstate total demand. Deposit status is associated with risk here. Estimating the effect of a new deposit rule requires a different design.
# ### In class · 15 minutes
# Compare predicted and observed cancellations for prepaid and unpaid reservations in the validation batch. Test four versus eight bands and identify one conclusion sensitive to sample size.
#
# **Exit question** · What does a calibrated 0.30 mean? Choose between “About 30 cancellations per 100 similar bookings” and “Every third guest cancels”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`cut`**  Supply ordered boundary values and define which endpoint belongs to each interval. Values outside the supplied limits become missing. Verify the first and final groups, especially when the lower boundary equals a real observation.
#
# **`linspace`**  The third argument counts samples. With both ends included, n samples make n−1 intervals. Use endpoint=False when adjoining grids must share a boundary without sampling that point twice.
# ## 11 · Independent management brief
# Make a staffing forecast for two groups of twenty guests with estimated risks 0.15 and 0.45. Produce a range of possible outcomes and explain what correlated cancellations would do.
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
# Expect three and nine cancellations respectively. Twelve is an expectation over repeated similar groups. A flight cancellation could move many guests together and widen the range. Test common shocks before using independent booking simulations for overbooking.
#
# **Return to your first call.** A risk estimate represents uncertainty. It becomes a workload only when somebody defines an action. Explain whether your recommendation changed and name the specific result that influenced it.
# **Compare with another method.** Which risk threshold would fit a team with fifty calls? Explore [Classification metrics and cost](https://businessanalyticslab.github.io/mlpa/guides/M05.html).
# ## 12 · Method index
#
# |Method|First use|
# |---|---|
# |`agg`|Section 10|
# |`arange`|Section 03|
# |`array`|Section 04|
# |`bar`|Section 07|
# |`bar_label`|Section 09|
# |`barh`|Section 09|
# |`binomial`|Section 10|
# |`cut`|Section 10|
# |`DataFrame`|Section 03|
# |`default_rng`|Section 10|
# |`describe`|Section 02|
# |`duplicated`|Section 02|
# |`enumerate`|Section 06|
# |`fit`|Section 06|
# |`groupby`|Section 07|
# |`isna`|Section 02|
# |`legend`|Section 03|
# |`linspace`|Section 10|
# |`LogisticRegression`|Section 06|
# |`mean`|Section 07|
# |`plot`|Section 03|
# |`predict_proba`|Section 06|
# |`read_csv`|Section 01|
# |`reindex`|Section 09|
# |`scatter`|Section 10|
# |`Series`|Section 06|
# |`subplots`|Section 03|
# |`value_counts`|Section 09|
