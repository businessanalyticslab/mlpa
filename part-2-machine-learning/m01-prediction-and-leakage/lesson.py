# Python cell script · M01 · ML workflow and leakage
# https://businessanalyticslab.github.io/mlpa/guides/M01.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M01.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m01-prediction-and-leakage/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m01-prediction-and-leakage/practice.ipynb)
# # M01 · ML workflow and leakage
#
# The customer has one finger on the checkout button. You have five seconds to make a promise. A data scientist offers an almost perfect warning system built on yesterday’s support calls. Would you put it live?
#
# ### What you will decide
#
# A category error in the forecast changes what customers see. A category error in the data clock makes the whole service impossible.
#
# |Question|Case definition|
# |---|---|
# |What does one observation represent?|Order at checkout|
# |What do we want to learn?|Minutes from order to arrival|
# |What information must stay outside the inputs?|Support request logged later|
# |What happens after scoring?|Display a longer promise or escalate|
#
# **Make a first call.** Write the action you would authorise today and one piece of evidence that could change it. Keep the note until the final briefing. If you work in a team, ask one person to represent the customer, another to defend the budget and a third to check how the evidence was collected.
#
# ### Choose a path
#
# |Session|Activity|Your output|
# |---|---|---|
# |1 · See the model|Explore the first 6 visual explanations|A sketch and a prediction in your own words|
# |2 · Change the setting|Move the method into the cinema case|A decision with a numerical comparison|
# |3 · Check the reasoning|Run the worked lab and compare with M14|A reproducible test and a limitation|
# |4 · Defend the decision|Complete the independent brief and practice file|A short recommendation for management|
#
# Start with the pictures. Move the controls in the [interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M01.html), inspect a surprising result and try the question before opening its answer. In Colab run the cells from the beginning. Each case starts a fresh analysis and can reuse names from the previous one. In Spyder use the cell markers in the [Python file](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m01-prediction-and-leakage/lesson.py). The saved tables are a reference for checking your own run. Randomised fits, runtime measurements and small numerical details can vary across installations.
#
# [Open the classroom simulation and quiz](https://businessanalyticslab.github.io/mlpa/#M01/lab)
# ### The sealed envelope
#
# Write distance, rain, later support and actual time on four slips. Ask a classmate to hide everything that has not happened at checkout. Let the other team build its most accurate rule with all four slips. Score both teams, then ask each to operate before departure.
#
# **Check yourself.** What should we notice?
#
# **Reasoning.** The team with future information can win the retrospective competition while failing the live demonstration. Check rain too. An actual observation from halfway through the trip cannot substitute for the forecast available to the customer. A valid comparison needs a timestamp for the value, not merely the day of the order.
#
# [Watch the narrated walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M01.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m01)
# ## 01 · Open the case file
# Our working file is [delivery.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/delivery.csv). One row represents **order at checkout**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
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
# ### Check the storage types
#
# Numbers can encode categories, dates or actual measurements. Arithmetic on a room identifier has very different meaning from arithmetic on a room price. Identify which fields can sensibly be averaged. A column of text may need encoding, parsing or exclusion. An input that carries the answer must stay outside the model regardless of its storage type.

# %%
display(df.dtypes.value_counts())

# ### Count incomplete observations
#
# A blank data cell means an observation was not recorded. It does not automatically mean an event failed to happen. Count rows with at least one missing field before deciding what can be salvaged. Ask whether the people with missing records could systematically differ. A complete file can also omit entire transactions that never reached the system.

# %%
print('Rows with missing values',df.isna().any(axis=1).sum())

# ### Investigate apparent duplicates
#
# An exact repeated row is a lead for an audit. Two distinct customers can make identical choices, and repeated observations can reflect real demand. Establish the business key before deleting records. Conversely, two near-identical revisions of the same incident can escape this test and enter both training and evaluation.

# %%
print('Exact repeated rows',df.duplicated().sum())

# ### Check the range of possible answers
#
# Distinct counts expose constants, switches and possible identifiers. Two observed values could mean a genuine binary flag or a feature recorded on only two dates. Nearly one unique value per record can indicate a key that memorises rows. Check its definition before using it as evidence.

# %%
display(df.iloc[:,:7].nunique())

# ### Look for impossible values
#
# Read the minimum, middle and maximum where available. For text columns look at the common value and frequency. A summary can make an impossible value visible but cannot certify every relationship between columns. Ask what the person recording the observation was permitted to enter. Verify a surprising value against the source before changing it.

# %%
display(df.iloc[:,:7].describe(include='all').T.round(2))

# **Review decision.** Reserve support request logged later for the appropriate later audit. Name a field that would become unreliable if the source software changed. Who should be notified before the next prediction?
# ## 03 · What counts as learning?
# Suppose a courier writes “add five minutes for rain” into a handbook. That is a rule. A second dispatcher compares historical trips and estimates the allowance from observed delays. That is learning from examples. AI includes both approaches. Early expert systems relied heavily on written rules. Statistical learning made it practical to estimate patterns from records. Modern neural systems can learn representations directly from images and language. The business question still comes first. A cancellation forecast is useless if nobody can act before the driver leaves.

# %%
old = df.iloc[:450].copy()
future = df.iloc[450:].copy()
old["late"] = old.minutes > 40
view = (
    old.groupby(["zone", "rain"])
    .minutes.mean()
    .unstack()
    .rename(columns={0: "Dry", 1: "Rain"})
)
view.index.name = "Service zone"
view.columns.name = "Mean minutes"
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
# At **Central** on the service zone axis, read **Dry** as 30.4314 and **Rain** as 34.8214.
#
# Read across each pair first. A larger wet-weather mean is descriptive evidence. A forecast uses this pattern for an unseen trip. A prescription would decide whether to send another courier and needs evidence about what that action changes.
# ### Check the calculation
#
# Locate the first observation by position. Check the units before interpreting its values.

# %%
print(view.iloc[0].round(4))

# ### Method notes
#
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
# **Check yourself.** Can these records tell us what an extra rider would save?
#
# **Reasoning.** No. We have observed journeys and weather, without a controlled comparison of staffing choices.
# ## 04 · Three ways to learn
# Supervised learning gets examples with answers. Predict minutes for regression or a late flag for classification. Unsupervised learning looks for structure without that answer, such as routes with similar characteristics. Reinforcement learning studies repeated actions with feedback. A routing agent might trade immediate speed against leaving another zone short of riders. Historical labels alone cannot tell us rewards for routes we never tried. Decide what kind of feedback the business actually has.

# %%
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

coords = StandardScaler().fit_transform(old[["km", "rain"]])
groups = KMeans(3, n_init=10, random_state=12).fit_predict(coords)
view = old.groupby(groups).late.mean().mul(100).to_frame("Late")
view.index.name = "Route group"
view.columns.name = "Percent late"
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
# Compare **Late** at route group settings **0** and **2**. The displayed values are 0 and 38.961.
#
# The grouping algorithm saw only distance and weather. We attached late outcomes afterwards to interpret the groups. Group 2 has no intrinsic rank. A different seed could rename groups while preserving their members.
# ### Check the calculation
#
# Inspect the range of the displayed values in each column. The minimum and maximum may belong to different rows.

# %%
display(view.agg(['min','max']).round(4))

# ### Method notes
#
# **`StandardScaler`**  Each column gets its own training mean and scale. A transformed value of two means two fitted standard deviations above that column’s mean. It does not mean twice the original amount. Save these values for later inference. Large outliers can pull both the mean and the scale, so inspect distributions first.
#
# **`fit_transform`**  This convenience method learns a representation and returns transformed training rows. The vocabulary, medians or scaling factors become part of the recipe. To process later examples reuse the same object with transform. Asking for a fresh fit on later rows would move the reference points against which the model was trained.
#
# **`KMeans`**  n_clusters fixes how many centres must be located. n_init asks the algorithm to try several starting arrangements and keep the lowest final inertia. random_state makes those starts repeatable. The reported cluster_centers_ live on the input scale supplied to fit, including any logarithms or standardisation.
#
# **`fit_predict`**  This learns a grouping and returns assignments for the very rows used to create it. The result has one group identifier per row. A label is an arbitrary name. Whether new observations can be assigned later without refitting depends on the clustering algorithm.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** What turns this into a supervised task?
#
# **Reasoning.** Ask for a prediction of late arrival and score it against known outcomes on new trips.
# ## 05 · The information clock
# A support call often arrives after a delay has already begun. The eventual call is an excellent clue when rebuilding yesterday and impossible knowledge at checkout. This is target leakage. Draw a vertical line at the moment of prediction. For every candidate feature ask when it was first recorded, when it reached the system and whether it was later revised. A rain forecast and observed rain are different features. For this simulation assume rain is known at departure.

# %%
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score


def test(cols):
    m = DecisionTreeClassifier(max_depth=3, random_state=7).fit(
        old[cols], old.late
    )
    return [
        100 * balanced_accuracy_score(t.minutes > 40, m.predict(t[cols]))
        for t in [old, future]
    ]


view = pd.DataFrame(
    {
        "Available": test(["km", "rain"]),
        "With future call": test(["km", "rain", "support"]),
    },
    index=["Earlier", "Later"],
)
view.index.name = "Orders"
view.columns.name = "Balanced accuracy (%)"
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
# At **Earlier** on the orders axis, read **Available** as 88.4294 and **With future call** as 100.
#
# Balanced accuracy gives equal weight to identifying late and on-time journeys. Even a chronological split cannot rescue a feature created after the decision. The better-looking column may simply be answering a much easier retrospective question.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# ### Method notes
#
# **`DecisionTreeClassifier`**  At each node candidate splits compete to reduce label impurity. max_depth limits how long the longest interview may become. min_samples_leaf protects against conclusions supported by too few training examples. A leaf frequency is a coarse probability and can be unstable near a boundary. Inspect a few complete paths.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** When could a support call become valid?
#
# **Reasoning.** At a later intervention time if the call has already arrived and the outcome still lies ahead. Build a new dataset for that decision.
# ## 06 · Earn the right to complicate
# A baseline is a policy someone could actually use tomorrow. Predicting the training mean needs no route information. A group mean uses one lookup per zone. A fitted line shares evidence across distances. Compare all three on exactly the same trips. An absolute error is a miss in either direction measured in minutes. Averaging it prices an early and a late prediction equally, which may be inappropriate for a guarantee.

# %%
from sklearn.linear_model import LinearRegression

line = LinearRegression().fit(old[["km"]], old.minutes)
pred = pd.DataFrame(
    {
        "One mean": old.minutes.mean(),
        "Zone mean": future.zone.map(old.groupby("zone").minutes.mean()),
        "Distance": line.predict(future[["km"]]),
    },
    index=future.index,
)
view = pred.sub(future.minutes, axis=0).abs().groupby(future.zone).mean()
view.index.name = "Future zone"
view.columns.name = "Mean absolute error in minutes"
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
# At **Central** on the future zone axis, read **One mean** as 9.7545 and **Zone mean** as 9.7929.
#
# A manager can judge whether the improvement pays for a live distance feed. Compare errors within both zones. When the volume mix changes, a single overall average gives more influence to the busier zone.
# ### Check the calculation
#
# Inspect the last two rows. These are selected by position. Check how the source table was ordered before treating them as the latest observations.

# %%
display(view.tail(2).round(3))

# ### Method notes
#
# **`LinearRegression`**  Fitting minimises the sum of squared residuals. The default intercept allows a vertical offset. After training, coef_ follows the columns of the design table and intercept_ holds the starting level. Check both against a hand calculation on one row before interpreting individual coefficients.
#
# **`map`**  A dictionary mapping replaces each known input with its associated output and typically yields a missing value for an absent key. List the unmapped source values before using the result as a grouping variable.
# **Check yourself.** What would make the simple lookup attractive?
#
# **Reasoning.** If errors are comparable and the distance feed is expensive or unreliable, the lookup may be easier to maintain.
# ## 07 · A rehearsal for launch
# Random splitting assumes records can reasonably substitute for one another. Repeated customers may need to travel together into one partition. A future launch needs a later test period. Here a road change separates the earlier and later orders. Keep an internal validation window for choices. The later data in this demonstration have already been inspected, so a genuinely independent launch estimate requires fresh records.

# %%
from sklearn.metrics import mean_absolute_error

r = []
for end in [150, 225, 300, 375, 450, 525]:
    train = df.iloc[:end]
    check = df.iloc[end : end + 75]
    model = LinearRegression().fit(train[["km", "rain"]], train.minutes)
    err = check.minutes - model.predict(check[["km", "rain"]])
    r.append([end, err.abs().mean(), err.mean()])
view = pd.DataFrame(
    r, columns=["End", "Absolute miss", "Signed miss"]
).set_index("End")
view.index.name = "Training orders"
view.columns.name = "Minutes"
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
# At **375** on the training orders axis, read **Absolute miss** as 2.1059 and **Signed miss** as 0.3723.
#
# Each point answers a different historical launch question. A positive signed error means deliveries took longer than promised. Positive and negative misses can cancel even when passengers notice substantial errors. Keep the absolute line visible.
# ### Check the calculation
#
# Read the simple column averages. Each plotted row receives equal weight regardless of how many observations it represents.

# %%
print(view.mean().round(4))

# ### Method notes
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.
#
# **`set_index`**  An index gives meaning to label-based selection. Verify uniqueness if you expect one row per label. A repeated index can legitimately return a table where a scalar or single record was expected.
# **Check yourself.** Why might a later model improve again?
#
# **Reasoning.** Its growing training set begins to contain examples of the new operating conditions.
# ## 08 · Turn a prediction into a promise
# The output of a regression can be a planning estimate or the starting point for a customer promise. Adding a buffer buys reliability by advertising a longer wait. A very generous promise could lose sales even if it prevents every breach. Here we count late trips and unusually conservative promises separately. There is no recorded conversion response. Treat loss of orders as an unanswered commercial question.

# %%
estimate = line.predict(future[["km"]])
gap = future.minutes - estimate
view = pd.DataFrame(
    [
        [b, 100 * (gap > b).mean(), 100 * (gap < b - 10).mean()]
        for b in range(0, 19, 3)
    ],
    columns=["Buffer", "Miss promise", "Overstate by >10 min"],
).set_index("Buffer")
view.index.name = "Extra minutes"
view.columns.name = "Share of later trips (%)"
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
# At **0** on the extra minutes axis, read **Miss promise** as 80 and **Overstate by >10 min** as 0.
#
# The two curves capture different harms and need not sum to 100. A trip that arrives five minutes early creates neither harm. The crossing does not imply an optimal policy unless someone specifies the cost of both mistakes.
# ### Check the calculation
#
# Look at the last row in isolation and reconstruct its position on the chart.

# %%
print(view.iloc[-1].round(4))

# **Check yourself.** What should the pilot measure?
#
# **Reasoning.** Randomise feasible promises within service constraints and track checkout completion, complaints and repeat use alongside lateness.
# ## 09 · Compare the same observations
# Give rainy trips an extra five minutes. The original formula uses distance alone. This check is a replay on the later period and uses a rule specified without looking at a particular later route.
#
# The unit on the report is **minutes of absolute error**. Call the current arrangement A and the proposed alternative B. Lower cost is better. To compare them fairly, retain both outcomes on the same row. An easy case should help both methods, and a difficult case should challenge both. Comparing A on an ordinary Monday and B during a disruption would mix a change of method with a change of workload.
#
# We will subtract B from A. A positive number means the proposed change saves something. A negative number means it makes this case worse. This convention is easy to reverse by accident, so check the first observation by hand before showing the result to a manager.

# %%
d = df.iloc[450:].copy()
estimate = 10 + 3 * d.km
observed = d.minutes
before_cost = np.asarray(abs(observed - estimate), dtype=float)
after_cost = np.asarray(abs(observed - estimate - 5 * d.rain), dtype=float)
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
print(
    "Reconciled",
    np.isclose(paired.saving.mean(), paired.A.mean() - paired.B.mean()),
)

# The average difference should equal the difference between the averages when every row appears once on each side with equal weight. Passing that identity alone cannot detect a shuffled prediction column. Record order and identifiers matter because every later claim about winners and losers depends on correct pairing.
# ## 10 · Look beyond the average
# Ask five people to share a change worth a total of ten units. Everyone might gain two. Alternatively, one person might gain thirty and the other four lose five each. Both stories have the same mean. Only the second needs an explanation of who carries the loss. Classify rows as improvements, ties or deteriorations. A tiny tolerance stops numerical rounding from turning a tie into an apparent win.
#
# The median describes the middle observation after sorting. A mean well above the median suggests that the largest improvements deserve inspection. When most cases tie, the median can stay at zero even as the total changes. The largest gain and loss are useful starting points for investigation. They are poor estimates of what every customer should expect.

# %%
paired["change"] = np.select(
    [paired.saving > 1e-8, paired.saving < -1e-8],
    ["Better", "Worse"],
    default="Tie",
)
print(paired.change.value_counts())


# %%
display(paired.saving.quantile([0, 0.1, 0.5, 0.9, 1]))


# %%
display(paired.nlargest(3, "saving"))


# %%
display(paired.nsmallest(3, "saving"))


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

# The adjustment can help on wet days only. A dry-day tie is a built-in feature of this policy. Watch for a zone that needs a different response after the road change. Try covering the totals and reading only the three bars. What conclusion would you draw? Now recover the sizes of gains and losses. Explain why a majority vote over cases need not agree with the total saving.
# ## 11 · Who carries the downside?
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
# ## 12 · Could a few observations change the story?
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
# ## 13 · The cinema commission
# Classify the screening using only advance sales. Then compare a tree that also sees price, rating and weekend status. The final seat count exists only after doors close. The venue runs one screening of each of three film categories every day. Each auditorium has 160 seats. The manager must plan before the doors open. Advance reservations, posted ticket price, a pre-show rating and weekend status are available. Final occupancy is the answer. The busy flag is calculated from that answer at 110 seats. Both would leak the future if used as predictors.

# %%
cin = load_table("cinema")

features = cin[["advance"]]
truth = cin.busy
build = cin.day <= 126
review = cin.day.between(127, 168)
hold = cin.day > 168
assert not features.columns.isin(["seats", "busy"]).any()
display(cin.head(3))
view = cin[build].groupby("film")[["advance", "seats"]].mean()
view.index.name = "Film"
view.columns.name = "Mean tickets"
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
# At **Thriller** on the film axis, read **advance** as 32.0556 and **seats** as 90.754.
#
# The distance between advance and final counts is the walk-up audience. A popular show can sell many seats on the day even when the booking screen is quiet. These fictional records include a capacity ceiling. A sellout records seats filled and cannot tell you how many disappointed customers left.
# ### Check the calculation
#
# Locate the smallest plotted value in each column. If two rows tie the first one is returned.

# %%
print(view.idxmin())

# ### Method notes
#
# **`between`**  The result tests a range of values and includes both boundaries by default. Count observations at the endpoints before changing the inclusion rule. A narrow range can select a surprising number of exact ties in rounded data.
#
# **`idxmin`**  This returns the index label at the smallest observed value per column. Look back at the table to recover the value itself. When several settings perform almost equally, consider simplicity, sampling uncertainty and whether the improvement clears a business hurdle.
# **Check yourself.** Would you group different films shown on the same day into different random partitions?
#
# **Reasoning.** Avoid it. They share a calendar and may share outside shocks. We hold out whole dates in order.
# ## 14 · Agree on a fair comparison
# The first eighteen weeks form a training period. The next six are the rehearsal. The last six are held back for audit. A manager already knows some screenings fall on a weekend. An inexpensive alternative is to look up the average outcome for the same kind of day. Build that lookup with the training period alone. A challenger must improve on something this simple to justify its support costs.

# %%
lookup = truth[build].groupby(cin.weekend[build]).mean()
reference = cin.weekend.map(lookup)
view = (
    pd.DataFrame(
        {"Typical day": reference[review], "Observed": truth[review]}
    )
    .groupby(cin.day[review].sub(127) // 7 + 1)
    .mean()
)
view.index.name = "Rehearsal week"
view.columns.name = "Busy share"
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
# At **1** on the rehearsal week axis, read **Typical day** as 0.2698 and **Observed** as 0.0476.
#
# A quiet line can arise because every week contains the same number of weekend screenings. That tells us the average pattern is fixed. It hides differences between Friday’s thriller and Sunday’s family film. This is why we will also grade individual predictions.
# ### Check the calculation
#
# Count rows and series before comparing the bars. A summary row may represent many transactions.

# %%
print(view.shape)

# **Check yourself.** Can the weekly averages agree while every individual forecast is wrong?
#
# **Reasoning.** Yes. High and low errors can offset. Rearranging predictions across shows preserves the weekly mean.
# ## 15 · Rehearse the settings
# Change one choice at a time. Here that choice is maximum questions. Each candidate receives the same training examples and the same rehearsal dates. A fresh estimator prevents information from one trial spilling into the next. Square the difference between probability and the zero-or-one busy flag. This Brier score rewards honest probability estimates. A prediction of 0.8 costs 0.04 when the room is busy and 0.64 otherwise.

# %%
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def screen(v):
    model = DecisionTreeClassifier(
        max_depth=v, min_samples_leaf=10, random_state=5
    )
    model.fit(features[build], truth[build])
    p = pd.Series(model.predict_proba(features)[:, 1], index=cin.index)
    cost = (truth - p) ** 2
    return model, p, cost


grid = [1, 2, 3, 4, 5, 6, 8, 12]
trials = []
for v in grid:
    fitted, p, errors = screen(v)
    trials.append([errors[build].mean(), errors[review].mean()])
view = pd.DataFrame(
    trials, index=list(map(str, grid)), columns=["Training", "Rehearsal"]
)
print("Lowest rehearsal value", view.Rehearsal.idxmin())
view.index.name = "Maximum questions"
view.columns.name = "Mean squared probability error"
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
# At **8** on the maximum questions axis, read **Training** as 0.1226 and **Rehearsal** as 0.1446.
#
# A low training value is useful for diagnosing fit. It is a poor reason to prefer a model in isolation. Compare the size of any rehearsal improvement with the cost of another feature, a slower process or an extra staffing commitment. The final block is still sealed.
# ### Check the calculation
#
# Place the first and last observations side by side. Check whether looking only at these two would hide a reversal in the middle.

# %%
display(view.iloc[[0,-1]].round(3))

# ### Method notes
#
# **`predict_proba`**  One incoming row produces one row of class probabilities. Look up the ordering in classes_. The slice [:, 1] keeps the second column for every row. It represents the positive event here because the classes are ordered zero then one. A score needs calibration evidence before using it to provision rooms or staff.
# **Check yourself.** Why might the top two settings change places next month?
#
# **Reasoning.** Each is being judged on a limited number of programme weeks. A holiday or a surprise success can change their ranking.
# ## 16 · Put one forecast on the desk
# The venue proposes maximum questions of 3 as a fixed demonstration policy. It was specified before ranking the candidates and need not win the rehearsal. Keep that proposal unchanged for the audit. First read six consecutive shows. Identify the largest disagreement and explain what a manager would have seen at the time. A record number is an identifier here. It carries no legitimate information about popularity.

# %%
v = 3
candidate, p, errors = screen(v)
display(
    cin.loc[review, ["day", "film", "advance", "rating", "price"]].head(6)
)
view = pd.DataFrame(
    {
        "Chance of a crowd": p[review],
        "Observed": truth[review],
        "Simple rule": reference[review],
    }
).iloc[:6]
view.index.name = "Record"
view.columns.name = "Busy share"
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
# At **381** on the record axis, read **Chance of a crowd** as 0.4778 and **Observed** as 0.
#
# A single interesting row can expose a unit error or a missing factor. It cannot determine aggregate quality. Read examples where the simple rule is closer as carefully as the ones where the proposed model excels. For live use the observed column would be blank until after the show.
# ### Check the calculation
#
# Read the first series without the other columns. State what information is lost by showing just one measure.

# %%
print(view.iloc[:,0].round(3))

# **Check yourself.** What should a supervisor record when overriding the forecast?
#
# **Reasoning.** Keep the original number, revised decision, timestamp and reason. Later outcomes can then inform both policies.
# ## 17 · Open the final six weeks
# Keep the previous model and the simple rule frozen. Group their losses by programme. An attractive venue-wide result might conceal an unworkable service for families. Conversely, an expensive intervention across all auditoriums might be unnecessary if the problem is confined to one audience. Use the same loss rule for the reference and challenger.

# %%
baseline_loss = (truth - reference) ** 2
audit_loss = pd.DataFrame(
    {"Simple": baseline_loss[hold], "Candidate": errors[hold]}
)
display(audit_loss.mean())
view = audit_loss.groupby(cin.film[hold]).mean()
print("Counts", cin.film[hold].value_counts())
view.index.name = "Programme"
view.columns.name = "Mean squared probability error"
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
# At **Comedy** on the programme axis, read **Simple** as 0.1682 and **Candidate** as 0.1722.
#
# A lower bar is preferable under the stated measure. Check the count before giving a subgroup veto power. A film festival or unusual run of weather could dominate a short test. Ask for operational records from the same dates to investigate causes.
# ### Check the calculation
#
# Identify the tick labels used in this comparison. They describe the groups or settings, not necessarily a continuous timeline.

# %%
print(view.index.tolist())

# ### Method notes
#
# **`value_counts`**  A frequency table counts observed occurrences, normally in descending frequency order. Pass dropna=False to expose missing entries. With normalize=True the denominator depends on which records survived the selection.
# **Check yourself.** Can a poor result be deleted because the rival cinema opened?
#
# **Reasoning.** It describes exactly the environment the business now faces. Report it and define a new trial if conditions warrant a change.
# ## 18 · Stress the business case
# Imagine a manager who can absorb idle capacity but faces escalating complaints when too few resources are available. Keep the forecasts fixed. Increase the charge for underestimating demand. The comparison is about the consequences of the policy. Changing a price in this calculation does not change the history of the screenings.

# %%
def penalty(est, mult):
    flag = est[hold] >= 0.4
    return 180 * (flag.astype(float) + mult * (flag) * truth[hold]).mean()


rates = [1, 2, 3, 4, 5, 6]
view = pd.DataFrame(
    {
        name: [penalty(est, c) for c in rates]
        for name, est in [("Simple", reference), ("Candidate", p)]
    },
    index=rates,
)
view.index.name = "Shortfall multiplier"
view.columns.name = "Assumed INR per show"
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
# At **6** on the shortfall multiplier axis, read **Simple** as 180 and **Candidate** as 222.8571.
#
# A flag triggers ₹180 of staffing. Every uncovered busy show costs the multiplier times ₹180. The default flag threshold is 0.4 unless the policy explicitly set a different threshold. The slope reveals exposure to shortages. Parallel lines suggest similar exposure under these assumptions.
# ### Check the calculation
#
# Switch the rows and columns. The same observations can be easier to inspect across a row than down a long table.

# %%
display(view.round(2).T)

# ### Method notes
#
# **`astype`**  This conversion asks for a representation, not a cleaning strategy. A narrow integer type may discard fractional detail or overflow. Test both the range before conversion and a small round trip afterwards.
# **Check yourself.** What could make these straight lines inappropriate?
#
# **Reasoning.** Overtime bands, fixed shift lengths and penalties that jump after the first serious incident all create nonlinear costs.
# ## 19 · Cross-examine the result
# The finance director asks whether the result depends on one unusually good week. Remove one complete audit week at a time and recalculate the advantage of the candidate. Positive values mean the proposed method has lower average loss. Removing an entire week keeps the weekday mix balanced. It also treats shows sharing the same dates as a group.

# %%
week = (cin.day[hold] - 169) // 7
delta = audit_loss.Simple - audit_loss.Candidate
view = pd.DataFrame(
    {
        "With one week removed": [delta[week != i].mean() for i in range(6)],
        "Full period": delta.mean(),
    },
    index=range(1, 7),
)
print("Weekly advantage", delta.groupby(week).mean())
view.index.name = "Week removed"
view.columns.name = "Reduction in primary loss"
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
# At **1** on the week removed axis, read **With one week removed** as 0.0255 and **Full period** as 0.0057.
#
# If the sign changes, one week can reverse the decision. If it stays positive, the result survives this particular challenge. Neither result guarantees future performance. Six overlapping recalculations reuse most observations, so do not treat them as six fresh experiments.
# ### Check the calculation
#
# Read the highest value in each series. Use the full table to find the observation behind it.

# %%
print(view.max().round(3))

# **Check yourself.** What would make a stronger replication?
#
# **Reasoning.** Freeze the procedure, collect another programme cycle at a comparable venue and agree on a minimum operational improvement before viewing results.
# ## 20 · Worked lab · ML workflow and leakage
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### What does a machine actually learn?
#
# A dispatcher can write a rule such as “warn the customer when the route exceeds nine kilometres.” A learning algorithm takes historical examples, compares candidate rules and chooses one according to a numerical criterion. The **algorithm** is the procedure for finding the rule. The **model** is what remains after fitting, ready to accept a new order. The **policy** decides how to act on its output. You can change the warning threshold without teaching the model anything new.
#
# ### Turn the business question into rows
#
# Picture one order placed at 12:10. The route is eight kilometres and it is raining. It arrives at 12:54. The input row is a set of features available at 12:10. Its later label is 44 minutes. If the service promise is 40 minutes, we could instead label this order 1 for late. The same order supports two different models.
#
# | Question | Target or feedback | Form of learning |
# |---|---|---|
# | When will lunch arrive? | Observed minutes | Supervised regression |
# | Will it exceed 40 minutes? | Late or on time | Supervised classification |
# | Which customers behave similarly? | No assigned group | Unsupervised clustering |
# | Which offer should we try next? | Response to the offer actually shown | Sequential learning from rewards |
#
# **Features** are commonly written as X, with one row per order and one column per attribute. The letter y denotes the target values in the same row order. A single order can have multiple inputs and just one target. Shuffling X separately from y destroys that connection.
#
# ### Learning, choosing and examining
#
# Consider three rules predicting a duration of 30, 40 and 50 minutes for our 44-minute trip. Their absolute errors are 14, 4 and 6. If every error minute costs the same, the middle rule does best here. Across a fleet we need a summary over many trips. The quantity used to penalise an error is called a **loss**. Fitting searches for parameters that make training loss small. Even perfect recall of yesterday’s orders would be useless if tomorrow’s orders are different.
#
# Use **training** data to learn, **validation** data to choose settings and **test** data to estimate performance after your choices are frozen. Think of exercises, a mock exam and an unseen exam. Repeatedly revising the model in response to the final score turns the exam into another practice set. Here the most recent period also lets us ask whether the operating environment changed.
#
# ### Read the lab without knowing decision trees yet
#
# The tree asks questions such as “Is the trip longer than nine kilometres?” It uses historical labels to decide which questions help most. A depth limit restricts how many successive questions it can ask. In the lab, `fit` learns from old orders and `predict` applies the learned questions to unseen inputs. M07 opens the tree and explains how it selects questions.
#
# **Pause.** The platform records its final refund amount perfectly. Can you use it to forecast late orders at checkout? No. Availability at the moment of action matters more than its correlation with the outcome.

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

# ### 01 / Write the prediction contract
# A feature is an input available at decision time. The label is the outcome learned later. Predicting minutes is regression. Predicting whether a deadline is missed is classification. Both are supervised because past labels guide learning. Grouping customers without such a label is unsupervised.

# %%
old = df.iloc[:450].copy()
old["late"] = (old.minutes > 40).astype(int)
print(old.head())
print(old.late.value_counts())

# At checkout the system knows distance, zone and rain. Minutes and the simulated support flag arrive later. Training on information from the future is target leakage.
# ### Draw the feature timeline
#
# |Moment|Available field|Use at checkout?|
# |---|---|---|
# |Before payment|Delivery distance|Yes|
# |Checkout|Current rain flag|Yes|
# |After arrival|Duration|Target only|
# |After complaint|Support flag|No|
#
# A feature is admissible only if the same value would exist when the live decision is made. A later database export can obscure this timing.
# ### 02 / Challenge a baseline
# Train on the first 300 orders and validate on the next 150. Keep the validation rows out of fitting. A constant majority decision provides a baseline. Accuracy gives each order one vote, even when missing a late delivery is expensive.

# %%
from sklearn.tree import DecisionTreeClassifier
train, valid = old.iloc[:300],old.iloc[300:]
def predict(cols):
    tree = DecisionTreeClassifier(max_depth=3,random_state=4)
    tree.fit(train[cols],train.late)
    return tree.predict(valid[cols])
pred = {"Majority":np.repeat(train.late.mode()[0],len(valid)),
        "Checkout":predict(["km","rain"]),"Leaked":predict(["km","rain","support"])}
scores = {}
for name,p in pred.items():
    scores[name] = (p==valid.late).mean()
    print(name,round(scores[name],3),"missed late",((p==0)&(valid.late==1)).sum())

# ### 03 / Find the shortcut

# %%
print(pd.crosstab(old.support,old.late))
plt.bar(scores.keys(), scores.values(),color=["grey","#0072B2","#D55E00"])
plt.ylim(0,1)
plt.ylabel("Validation accuracy")
plt.title("A perfect score from a future field")
plt.show()

# In this simulation every late order generates a support flag. Even a correct chronological split cannot rescue an unavailable feature. Reserve a final test batch for one evaluation after the workflow is fixed.
# ### Reading the result
# The majority rule misses 34 late orders. The checkout tree misses 12. The perfect model relies on a later field.
# ### In class · 15 minutes
# Draw a checkout → arrival → complaint timeline. Create a 35-minute target, compare distance alone with distance plus rain, and count missed late orders. Explain why support is still invalid even if it no longer perfectly matches.
#
# **Exit question** · Which field leaks the future? Choose between “Complaint after delivery” and “Rain at checkout”. Defend your answer before checking the interactive reader.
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
#
# **`crosstab`**  With two categorical inputs the default cells contain counts. Normalising across rows changes each row into a conditional distribution. Confirm which axis supplies the population before interpreting a percentage.
# ## 21 · Compare methods · Monitoring and drift
# Delivery time can shift after roadworks. Is a model with perfectly legal inputs still safe to use?
#
# Use this companion case from M14 to compare assumptions. Identify one idea that transfers to the opening decision and one that would give a misleading answer. The exercise uses its own sample and operating assumptions.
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

# ### 01 / Freeze the old model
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
# ### 02 / Open the aggregate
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

# ### 03 / Define an operational response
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
# ## 22 · Independent management brief
# Draw three clocks for checkout, dispatch and arrival. Place every column on the earliest clock that can supply it. Prepare a second warning at dispatch with one extra field that could genuinely be collected by then.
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
# A dispatch-only variable might be a rider assignment timestamp. Label elapsed time already spent separately from remaining travel. Rebuild historical rows at that moment and replay the dispatch rule on later dates. Keep support calls recorded after dispatch outside the feature list.
#
# **Return to your first call.** A category error in the forecast changes what customers see. A category error in the data clock makes the whole service impossible. Explain whether your recommendation changed and name the specific result that influenced it.
# ## 23 · Method index
# |Method|First note|
# |---|---|
# |`agg`|Section 04|
# |`append`|Section 07|
# |`arange`|Section 20|
# |`astype`|Section 18|
# |`between`|Section 13|
# |`binomial`|Section 20|
# |`choice`|Section 20|
# |`crosstab`|Section 20|
# |`DecisionTreeClassifier`|Section 05|
# |`default_rng`|Section 20|
# |`fit`|Section 05|
# |`fit_predict`|Section 04|
# |`fit_transform`|Section 04|
# |`groupby`|Section 03|
# |`idxmax`|Section 05|
# |`idxmin`|Section 13|
# |`KMeans`|Section 04|
# |`LinearRegression`|Section 06|
# |`map`|Section 06|
# |`mean`|Section 03|
# |`predict`|Section 05|
# |`predict_proba`|Section 15|
# |`set_index`|Section 07|
# |`StandardScaler`|Section 04|
# |`value_counts`|Section 17|
# |`where`|Section 20|
