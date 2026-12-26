# Python cell script · M14 · Monitoring and drift
# https://businessanalyticslab.github.io/mlpa/guides/M14.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M14.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m14-model-monitoring/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m14-model-monitoring/practice.ipynb)
# # M14 · Monitoring and drift
#
# ### Why is the dashboard green?
#
# Five riders leave at the same time. Their trips take 15, 20, 30, 55 and 70 minutes. The promise is forty minutes. What will the dashboard show after half an hour?

# %%
for now in [30, 70]:
    done = [t for t in [15, 20, 30, 55, 70] if t <= now]
    print(now, "Finished", len(done), "Late", sum(t > 40 for t in done))

# At minute thirty none of the three finished trips is late. At minute seventy two of five are late. Faster completions arrive first, so the early report is biased.
#
# **Check yourself.** What should a manager show while outcomes are still missing?
#
# **Reasoning.** Report the unresolved count and the age of open orders. Compare performance across cohorts observed for equally long.
# ![Have all journeys had time to finish? No — Show unresolved orders. Yes — Compare mature groups.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/M14.png)
# ### The business decision
#
# The dashboard is green and complaints are rising in the outer zone. Is dispatch facing a broken data feed, a change in traffic or a promise that never suited that route?
#
# |Question|What matters in this case|
# |---|---|
# |What is one observation?|One completed trip|
# |What are we trying to learn?|Minutes after departure|
# |Which evidence is unavailable at decision time?|The final realised delay|
# |What can the team do?|Maintain, restrict or roll back a service|
#
# An overall average can conceal a serious local failure. The person able to intervene needs a trigger and a fallback.
#
# Predict an outcome before running the case. Compare it with the evidence and give one reason you might change your mind. The final brief asks you to defend your choice.
# ### Try this in class
#
# Give five volunteers journey cards of 15, 20, 30, 55 and 70 minutes. Start a common clock. At minute thirty let only finished riders enter the dashboard. Ask the class to announce the late share under a forty-minute promise. Then reveal all five cards.
#
# **Check yourself.** What did the group discover?
#
# **Reasoning.** The visible dashboard shows zero late journeys among three completions. The final cohort has two late journeys out of five. The first report should have said that two outcomes were unresolved. Drawing a trend from differently aged cohorts could reward the slowest operation.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M14.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m14)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Try the final task before opening the worked answers or comparing your approach with a partner.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m14-model-monitoring/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m14-model-monitoring/lesson.py)
# ## 01 · Open the case file
# Our working file is [delivery.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/delivery.csv). One row represents **one completed trip**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
#
# `df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/delivery.csv")`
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
df=load_table("delivery")
print(df.shape)
display(df.iloc[:4,:8])

# ## 02 · Audit before you fit
# Check for incomplete rows and apparent duplicates. Before changing anything, ask what makes two observations distinct. A repeated feature pattern may describe two different customers. A missing value may be a measurement problem. Inspect a few examples and document why you keep or exclude them.

# %%
print("Incomplete rows", df.isna().any(axis=1).sum())
print("Exact repeats", df.duplicated().sum())
display(df.iloc[:, :7].describe(include="all").T.round(2))

# ## 03 · Detect a change before labels arrive
# Roadworks begin after the first 450 deliveries. The current desk estimates travel time from kilometres and rain. Before any new orders finish, the team can compare incoming distances, weather and zone mix with the historical pattern. Input drift means a change in the distribution of what enters the system. It can occur even if the old travel rule remains valid.

# %%
from sklearn.linear_model import LinearRegression

old = df[:450]
new = df[450:]
cols = ["km", "rain"]
m = LinearRegression().fit(old[cols], old.minutes)
view = pd.DataFrame(
    {
        name: [
            100 * d.rain.mean(),
            100 * (d.zone == "Outer").mean(),
            100 * (d.km > 7).mean(),
        ]
        for name, d in [("Earlier", old), ("Later", new)]
    },
    index=["Rain", "Outer", "Over 7 km"],
)
view.index.name = "Indicator"
view.columns.name = "Orders (%)"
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
# At **Rain** on the indicator axis, read **Earlier** as 17.1111 and **Later** as 24.6667.
#
# A different proportion of long trips can move average delivery time without making a single journey harder to predict. A stable mix also cannot rule out a closure that slows familiar routes. These are early signals for investigation.
# ### Method notes
#
# **`LinearRegression`**  Fitting minimises the sum of squared residuals. The default intercept allows a vertical offset. After training, coef_ follows the columns of the design table and intercept_ holds the starting level. Check both against a hand calculation on one row before interpreting individual coefficients.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
# **Check yourself.** What can be monitored without completed orders?
#
# **Reasoning.** Input distributions, missing fields, impossible values, prediction distributions and system availability.
# ## 04 · Find a broken relationship
# Concept drift means the relationship between inputs and the outcome changes. Think of two trips of identical length in the same weather. A closed bridge can increase time on one side of town. Keep the trained model fixed and compare errors across time and geography. Positive signed error means the customer waited longer than the prediction.

# %%
audit = df.copy()
audit["miss"] = df.minutes - m.predict(df[cols])
audit["absolute"] = audit.miss.abs()
view = audit.groupby(["zone", "batch"]).miss.mean().unstack()[["Old", "New"]]
display(audit.groupby(["zone", "batch"]).absolute.agg(["size", "mean"]))
view.index.name = "Zone"
view.columns.name = "Mean signed error in minutes"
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
# At **Outer** on the zone axis, read **Old** as -0.09 and **New** as 11.2986.
#
# A stable central zone can dilute a serious problem elsewhere. A subgroup gap is evidence of a mismatch. It does not identify a particular bridge as the cause. Check dispatch records, measurement rules and road notices.
# ### Method notes
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
#
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** Why compare an absolute metric too?
#
# **Reasoning.** Overestimates and underestimates can cancel even while both inconvenience customers.
# ## 05 · Measure the feedback delay
# Imagine a reporting system that receives short trips first. A noon dashboard based on completed journeys can make the new policy look unusually good because the most delayed riders remain on the road. Simulate a common departure and several follow-up times. In production measure elapsed time separately for each order.

# %%
recent = audit.iloc[450:]
limits = [20, 25, 30, 35, 40, 45, 50, 60, 90]
view = pd.DataFrame(
    {
        "Observed late share": [
            100 * (recent.loc[recent.minutes <= t, "minutes"] > 40).mean()
            for t in limits
        ],
        "Final late share": 100 * (recent.minutes > 40).mean(),
    },
    index=limits,
)
print([sum(recent.minutes <= t) for t in limits])
view.index.name = "Minutes observed"
view.columns.name = "Completed orders late (%)"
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
# At **90** on the minutes observed axis, read **Observed late share** as 47.3333 and **Final late share** as 47.3333.
#
# Before forty minutes the dashboard cannot contain a completed late order. Delayed labels can create a false recovery. Compare cohorts after the same observation window, including unresolved cases as a separate count.
# ### Method notes
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** What should an executive see at noon?
#
# **Reasoning.** How many orders remain unresolved, their age and a separate performance report on mature cohorts.
# ## 06 · Design an alert with an owner
# An alarm on every unusually long trip soon loses attention. An average over a long window can hide the first hours of a disruption. Compare two trailing windows for completed outer-zone deliveries. Specify in advance who receives the alert, the tolerated delay and the fallback. The example limits are for classroom negotiation.

# %%
outer = audit[audit.zone == "Outer"].reset_index(drop=True)
series = outer.miss
roll = pd.DataFrame(
    {
        "Last five": series.rolling(5).mean(),
        "Last thirty": series.rolling(30).mean(),
    }
)
view = roll.iloc[-100::8].copy()
view["Review level"] = 4
print("Change begins at", sum(outer.batch == "Old"))
view.index.name = "Outer order index"
view.columns.name = "Trailing mean miss (minutes)"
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
# At **212** on the outer order index axis, read **Last five** as -0.2343 and **Last thirty** as 0.5418.
#
# Short windows react quickly and fluctuate. Long windows stabilise the signal at the cost of delay. Consecutive windows share observations, so two alerts are not two independent confirmations.
# **Check yourself.** What action could precede retraining?
#
# **Reasoning.** Switch affected routes to a manual estimate while investigating inputs and recent delays.
# ## 07 · Who bears the inconvenience?
# Customer-facing fairness needs a defined harm. Here count promises missed by more than five minutes. Compare zones with sample counts and inspect distance bands. A difference could arise from traffic, service coverage, modelling or unequal resource allocation. Avoid treating a geographic proxy as a demographic conclusion.

# %%
d = recent.copy()
d["harm"] = d.miss > 5
d["band"] = pd.cut(
    d.km, [0, 4, 8, np.inf], labels=["Short", "Middle", "Long"]
)
report = d.groupby(["band", "zone"], observed=True).harm.agg(
    ["size", "mean"]
)
display(report)
view = report["mean"].unstack().mul(100).dropna()
if view.empty:
    view = (
        d.groupby("zone").harm.mean().mul(100).to_frame("Over five minutes")
    )
view.index.name = "Route group"
view.columns.name = "Share harmed (%)"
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
# At **Middle** on the route group axis, read **Central** as 15.7895 and **Outer** as 100.
#
# Inspect empty combinations before generalising. If routes do not overlap, a comparison at equal distance may be impossible. A promise policy can appear fairer simply by padding one zone and losing customers. Monitor checkout abandonment too.
# **Check yourself.** Can dropping the zone variable guarantee similar service?
#
# **Reasoning.** No. Other inputs and operating conditions can still produce different errors.
# ## 08 · Compare repair with rollback
# Train a challenger using the first portion of the new regime. Include a zone indicator to represent different operating conditions. Freeze the old model, new model and a simple offset estimated from earlier new-period misses. Compare all three on the same final block. A short comparison supports a monitored pilot rather than an indefinite release.

# %%
fix = recent[:90]
hold = recent[90:]


def features(t):
    return t[cols].assign(outer=(t.zone == "Outer").astype(int))


challenger = LinearRegression().fit(features(fix), fix.minutes)
base = m.predict(hold[cols])
offset = hold.zone.map(fix.groupby("zone").miss.mean())
pred = pd.DataFrame(
    {
        "Old": base,
        "Offset": base + offset,
        "Refit": challenger.predict(features(hold)),
    },
    index=hold.index,
)
view = pred.sub(hold.minutes, axis=0).abs().groupby(hold.zone).mean()
view.index.name = "Zone"
view.columns.name = "Final block MAE (minutes)"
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
# At **Central** on the zone axis, read **Old** as 2.687 and **Offset** as 2.7581.
#
# The simple offset can be a strong competitor. If roadworks end, a correction learned during disruption could become wrong overnight. Attach an expiry date, a monitoring owner and a tested rollback to the release.
# **Check yourself.** Which result would stop the launch?
#
# **Reasoning.** A predeclared unacceptable subgroup error, a missing live field or insufficient staff for the fallback should stop expansion.
# ## 09 · Compare the same observations
# Evaluate the temporary zone correction against the unchanged dispatcher on the final sixty trips. Both make a forecast for exactly the same route and share the original model.
#
# Use the same rows for both methods. Subtract the new cost from the original cost. A positive saving favours the new method. A negative value means that case became worse.

# %%
d = hold.copy()
before = d.minutes - base
after = before - offset
before_cost = np.asarray(before.abs(), dtype=float)
after_cost = np.asarray(after.abs(), dtype=float)
print(len(before_cost), len(after_cost))


# %%
paired = pd.DataFrame(
    {"A": before_cost, "B": after_cost, "group": np.asarray(d.zone)}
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

# The offset can be valuable during roadworks yet harmful when normal traffic returns. Record an expiry time and a route-specific fallback. Repeat the check after the disruption.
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
ax.set_xlabel("Mean saving in minutes of absolute error")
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
# ## 12 · Worked lab · Monitoring and drift
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### A model can fail without a software error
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

# ### Freeze the old model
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

# ### Decide whether to page the operator
#
# |Zone|Old MAE|New MAE|New orders|
# |---|---|---|---|
# |Central|2.44|2.37|66|
# |Outer|1.98|11.33|84|
#
# The overall new MAE is about 7.39 minutes, weighting each zone by the number of orders. The response should match the affected population.
# ### Open the aggregate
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

# ### Define an operational response
# For this exercise require at least 40 completed orders and flag MAE above six minutes. The fallback is a wider manually approved range. Log model version, prediction time, zone and observed duration under an order key. Avoid retaining names or addresses in monitoring extracts.

# %%
latest = summary.xs("New",level="batch")
for zone,row in latest.iterrows():
    action = "Collect more" if row.n<40 else ("Manual range" if row.mae>6 else "Continue")
    print(zone,action)

# The Outer zone needs investigation. Check route changes and data integrity before retraining. Test any corrected model on a later period. Performance on the batch used to diagnose the issue is insufficient evidence for relaunch.
# ### Reading the result
# Outer rises from 1.98 to 11.33 minutes of MAE while Central stays near 2.4. A targeted fallback preserves the functioning part of the service.
# ### In class · 15 minutes
# Write a launch memo with separate old and new MAE, signed bias, alert volume, the responsible role and a recovery condition. Compare thresholds of four and eight minutes. Specify what happens while outcome labels are delayed.
#
# **Exit question** · Can errors rise with stable input distributions? Choose between “Yes, the relationship may change” and “No, inputs determine accuracy”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`choice`**  Random draws come from a sequence or an integer range. A size tuple specifies the output shape. Replacement permits repeated positions, an essential feature in ordinary bootstrap resampling.
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`where`**  With a condition and two alternatives, the result uses the first alternative at true positions and the second elsewhere. Both argument expressions can be evaluated before selection. Use a guarded numerical operation when an invalid division is possible.
# ## 13 · Independent management brief
# Write a one-page incident log with a leading signal, a delayed outcome, an owner and an expiry time for a temporary fix. Set a condition for reversing the change.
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
# Validate units and timestamps before attributing drift to the model. Compare mature cohorts by route. Restrict affected promises and test the repair on a later block. Remove a temporary traffic allowance when the route reopens or evidence shows it is overcompensating.
#
# **Return to your first call.** An overall average can conceal a serious local failure. The person able to intervene needs a trigger and a fallback. Explain whether your recommendation changed and name the specific result that influenced it.
# **Compare with another method.** Did the original data contract actually permit every feature at the moment of prediction? Explore [ML workflow and leakage](https://businessanalyticslab.github.io/mlpa/guides/M01.html).
# ## 14 · Method index
#
# |Method|First use|
# |---|---|
# |`agg`|Section 04|
# |`arange`|Section 12|
# |`argmax`|Section 11|
# |`array`|Section 11|
# |`astype`|Section 08|
# |`average`|Section 10|
# |`axhline`|Section 12|
# |`axvline`|Section 10|
# |`bar`|Section 03|
# |`bar_label`|Section 09|
# |`barh`|Section 09|
# |`binomial`|Section 12|
# |`choice`|Section 11|
# |`copy`|Section 04|
# |`cut`|Section 07|
# |`DataFrame`|Section 03|
# |`default_rng`|Section 11|
# |`describe`|Section 02|
# |`dropna`|Section 07|
# |`duplicated`|Section 02|
# |`fit`|Section 03|
# |`groupby`|Section 04|
# |`isna`|Section 02|
# |`legend`|Section 03|
# |`LinearRegression`|Section 03|
# |`mean`|Section 03|
# |`plot`|Section 05|
# |`predict`|Section 04|
# |`quantile`|Section 11|
# |`read_csv`|Section 01|
# |`reindex`|Section 09|
# |`reset_index`|Section 06|
# |`rolling`|Section 06|
# |`subplots`|Section 03|
# |`value_counts`|Section 09|
# |`where`|Section 10|
