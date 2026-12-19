# Python cell script · M02 · Simple linear regression
# https://businessanalyticslab.github.io/mlpa/guides/M02.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M02.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m02-linear-regression/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m02-linear-regression/practice.ipynb)
# # M02 · Simple linear regression
#
# Dispatch wants a promise a driver can calculate in their head. The analyst wants the best-fitting equation. If both miss by roughly three minutes, what would earn the analyst’s version a place on the screen?
#
# ### What you will decide
#
# The same average miss can hide a promise that is consistently too short on rainy days.
#
# |Question|Case definition|
# |---|---|
# |What does one observation represent?|One delivery|
# |What do we want to learn?|Journey minutes|
# |What information must stay outside the inputs?|Actual arrival time|
# |What happens after scoring?|Quote a duration|
#
# **Make a first call.** Write the action you would authorise today and one piece of evidence that could change it. Keep the note until the final briefing. If you work in a team, ask one person to represent the customer, another to defend the budget and a third to check how the evidence was collected.
#
# ### Choose a path
#
# |Session|Activity|Your output|
# |---|---|---|
# |1 · See the model|Explore the first 6 visual explanations|A sketch and a prediction in your own words|
# |2 · Change the setting|Move the method into the cinema case|A decision with a numerical comparison|
# |3 · Check the reasoning|Run the worked lab and compare with M01|A reproducible test and a limitation|
# |4 · Defend the decision|Complete the independent brief and practice file|A short recommendation for management|
#
# Start with the pictures. Move the controls in the [interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M02.html), inspect a surprising result and try the question before opening its answer. In Colab run the cells from the beginning. Each case starts a fresh analysis and can reuse names from the previous one. In Spyder use the cell markers in the [Python file](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m02-linear-regression/lesson.py). The saved tables are a reference for checking your own run. Randomised fits, runtime measurements and small numerical details can vary across installations.
#
# [Open the classroom simulation and quiz](https://businessanalyticslab.github.io/mlpa/#M02/lab)
# ### A string and five pins
#
# Draw a grid with distance along the floor and minutes up the wall. Mark the five small-example deliveries. Stretch a string through their centre. Measure each vertical gap in grid squares. Square each gap on paper, add the results and compare against a second team’s string.
#
# **Check yourself.** What should we notice?
#
# **Reasoning.** Rotating around the mean preserves the fitted value at the centre. The longest horizontal distances give the end points considerable influence. Ask whether a correction to one extreme record would make you move the string. Then check the slope numerically.
#
# [Watch the narrated walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M02.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m02)
# ## 01 · Open the case file
# Our working file is [delivery.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/delivery.csv). One row represents **one delivery**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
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

# **Review decision.** Reserve actual arrival time for the appropriate later audit. Name a field that would become unreliable if the source software changed. Who should be notified before the next prediction?
# ## 03 · Draw a line with a ruler
# A rider spends time collecting a parcel even if the address is next door. Add travel time for each kilometre. In the rule 10 + 3 × distance, ten is the intercept and three is the slope. Its units are minutes per kilometre. The intercept is a mathematical prediction at zero distance. It need not equal measured packing time, especially when the closest observation is several kilometres away.

# %%
x = np.array([1, 2, 3, 4, 5])
y = np.array([12, 17, 17, 24, 25])
guess = 10 + 3 * x
view = pd.DataFrame({"Observed": y, "Proposed": guess}, index=x)
view.index.name = "Distance in km"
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
# At **1** on the distance in km axis, read **Observed** as 12 and **Proposed** as 13.
#
# At three kilometres the estimate is 19 and the rider took 17. The residual is actual minus fitted, so this point contributes −2 minutes. Compare distances vertically. We are trying to predict time from a known distance.
# ### Check the calculation
#
# Locate the first observation by position. Check the units before interpreting its values.

# %%
print(view.iloc[0].round(4))

# ### Method notes
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.
# **Check yourself.** What does a positive residual mean?
#
# **Reasoning.** The parcel took longer than predicted. The promise may have been too optimistic.
# ## 04 · Find the balance point
# A least-squares line with an intercept passes through the average distance and average time. Centre both columns by subtracting their means. A long journey that also takes longer than average contributes a positive product. A short, fast delivery does too. Sum those products and divide by the sum of squared distance deviations. That ratio translates a one-kilometre change into fitted minutes.

# %%
dx = x - x.mean()
dy = y - y.mean()
b = (dx * dy).sum() / (dx**2).sum()
a = y.mean() - b * x.mean()
print(a, b)
view = pd.DataFrame(
    {
        "Distance × time deviation": dx * dy,
        "Squared distance deviation": dx**2,
    },
    index=x,
)
view.index.name = "Distance in km"
view.columns.name = "Contributions to the two sums (different units)"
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
# At **5** on the distance in km axis, read **Distance × time deviation** as 12 and **Squared distance deviation** as 4.
#
# The middle distance contributes nothing to the slope numerator because its centred distance is zero. Its time still influences the intercept. Equal distances everywhere would give a zero denominator and leave no evidence for a slope.
# ### Check the calculation
#
# Inspect the range of the displayed values in each column. The minimum and maximum may belong to different rows.

# %%
display(view.agg(['min','max']).round(4))

# ### Method notes
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** Why calculate the intercept last?
#
# **Reasoning.** Once the slope is fixed, the intercept places the line through the two means.
# ## 05 · Price a large miss
# Errors of plus and minus five cancel in an ordinary sum. Squaring makes both contribute 25. A single ten-minute error costs 100 squared minutes, twice the combined cost of two five-minute errors. Least squares searches for the smallest sum of these penalties. Try competing slopes while keeping each candidate line balanced at the sample means.

# %%
slopes = np.arange(1, 6, 0.5)
loss = [np.sum((dy - s * dx) ** 2) for s in slopes]
view = pd.DataFrame({"Total squared error": loss}, index=slopes)
print("Exact minimum at", b)
view.index.name = "Slope"
view.columns.name = "Squared minutes"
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
# Compare **Total squared error** at slope settings **5.5** and **1.0**. The displayed values are 57.5 and 62.
#
# The lowest sampled point need not be the exact answer. A smooth bowl permits a minimum between the proposed settings. The business might instead want a penalty that charges more for a late rider than an early one.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# ### Method notes
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** Will doubling a residual double its squared penalty?
#
# **Reasoning.** It quadruples the penalty, so unusual journeys can pull this line substantially.
# ## 06 · Grade the promise
# Mean absolute error counts the average size of a miss. Root mean squared error squares, averages and takes the square root to restore minutes. R² compares squared mistakes with predicting the evaluation sample mean. One is a perfect fit. A negative test value is possible. The evaluation mean is a mathematical reference, unavailable as a live forecast.

# %%
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

tr = df[:350]
te = df[350:450]
m = LinearRegression().fit(tr[["km"]], tr.minutes)
pred = m.predict(te[["km"]])
print("R squared", r2_score(te.minutes, pred))
view = pd.DataFrame(
    [
        [
            mean_absolute_error(te.minutes, p),
            root_mean_squared_error(te.minutes, p),
        ]
        for p in [10 + 3 * te.km, pred]
    ],
    index=["Rule", "Fitted"],
    columns=["MAE", "RMSE"],
)
view.index.name = "Policy"
view.columns.name = "Minutes"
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
# At **Fitted** on the policy axis, read **MAE** as 2.8466 and **RMSE** as 3.6335.
#
# Check the gap between the two bars for each policy. A few exceptionally long trips often increase RMSE more. Neither number identifies where the failures occur. Inspect individual misses before paying for a more elaborate model.
# ### Check the calculation
#
# Inspect the last two rows. These are selected by position. Check how the source table was ordered before treating them as the latest observations.

# %%
display(view.tail(2).round(3))

# ### Method notes
#
# **`import`**  An import makes another module available in the running process. An alias such as np is just a shorter local name. Run the import cell after every restart. If the module is missing, install the package in the environment used by this notebook.
#
# **`LinearRegression`**  Fitting minimises the sum of squared residuals. The default intercept allows a vertical offset. After training, coef_ follows the columns of the design table and intercept_ holds the starting level. Check both against a hand calculation on one row before interpreting individual coefficients.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
#
# **`mean_absolute_error`**  The first argument contains actual outcomes and the second contains predictions for those same rows. Absolute values prevent positive and negative misses cancelling. A value of three means three units away on average. It makes no claim that every error is smaller than three.
#
# **`root_mean_squared_error`**  Take actual minus predicted for each observation, square, average and take a square root. This restores the target units while putting more influence on large misses. It helps when unusually long waits damage customer trust disproportionately.
# **Check yourself.** Is R² the percentage of trips delivered on time?
#
# **Reasoning.** No. It concerns squared deviations around a mean. A deadline needs its own indicator.
# ## 07 · Inspect what remains
# A fitting algorithm always returns a line when it can. A useful conditional mean should leave little systematic shape in the residuals. A widening cloud implies uncertainty depends on distance. Dependence between trips sharing one driver makes a collection of records less informative than the same number of independent journeys. Approximate normal errors matter for some textbook intervals. They are unnecessary for drawing the fitted line.

# %%
res = te.minutes - pred
fig, ax = plt.subplots(figsize=(8, 4))
for flag, color in [(0, "#00695c"), (1, "#b65015")]:
    use = te.rain == flag
    ax.scatter(
        te.km[use], res[use], c=color, label=["Dry", "Rain"][flag], alpha=0.7
    )
ax.axhline(0, color="black")
ax.set(xlabel="Distance (km)", ylabel="Actual minus predicted (min)")
ax.legend()
plt.show()

# Compare orange and green marks at similar distances. A separation suggests useful information is missing from the distance model. A prediction interval for one rider needs to include individual variation. A confidence interval for the average journey answers a narrower question.
# **Check yourself.** Could a tight interval around the mean guarantee a particular arrival?
#
# **Reasoning.** No. Individual traffic, parking and handling delays remain.
# ## 08 · Transfer to advertising
# A store records spend and sales in thousands of rupees. The owner wants to double the largest budget. Historical sales rise and then flatten. A straight line continues to add the same amount forever. Extrapolation carries a local relationship beyond its evidence. Compare two curves through the observed range and follow them into the proposed budget.

# %%
spend = np.arange(1, 7)
sales = np.array([12, 20, 26, 30, 32, 33])
grid = np.arange(1, 13)
view = pd.DataFrame(
    {
        "Linear": np.polyval(np.polyfit(spend, sales, 1), grid),
        "Log spend": np.polyval(
            np.polyfit(np.log(spend), sales, 1), np.log(grid)
        ),
    },
    index=grid,
)
view.index.name = "Spend in thousands"
view.columns.name = "Projected sales in thousands"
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
# At **1** on the spend in thousands axis, read **Linear** as 15.1429 and **Log spend** as 12.0772.
#
# Neither curve observes a budget of twelve. A manager might spend more before a festival, so demand can cause both spend and sales to rise. A forecast slope cannot by itself establish incremental return on advertising.
# ### Check the calculation
#
# Look at the last row in isolation and reconstruct its position on the chart.

# %%
print(view.iloc[-1].round(4))

# **Check yourself.** What would justify a larger commitment?
#
# **Reasoning.** Test smaller increases in comparable markets with an agreed holdout and measure incremental contribution after spend.
# ## 09 · Compare the same observations
# Put the timetable and the fitted line on the same hundred journeys. Treat one minute early and one minute late as equally inconvenient. Ask whether a more elaborate service can justify itself.
#
# The unit on the report is **minutes of absolute error**. Call the current arrangement A and the proposed alternative B. Lower cost is better. To compare them fairly, retain both outcomes on the same row. An easy case should help both methods, and a difficult case should challenge both. Comparing A on an ordinary Monday and B during a disruption would mix a change of method with a change of workload.
#
# We will subtract B from A. A positive number means the proposed change saves something. A negative number means it makes this case worse. This convention is easy to reverse by accident, so check the first observation by hand before showing the result to a manager.

# %%
d = df.iloc[350:450]
fixed = 10 + 3 * d.km
learned = m.predict(d[["km"]])
before_cost = np.asarray(abs(d.minutes - fixed), dtype=float)
after_cost = np.asarray(abs(d.minutes - learned), dtype=float)
print(len(before_cost), len(after_cost))


# %%
paired = pd.DataFrame(
    {"A": before_cost, "B": after_cost, "group": np.asarray(d.rain)}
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

# The two lines can exchange small advantages on many individual trips even when the grand total barely moves. A slightly better average does not automatically compensate for maintaining a fitted service. Try covering the totals and reading only the three bars. What conclusion would you draw? Now recover the sizes of gains and losses. Explain why a majority vote over cases need not agree with the total saving.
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
# Estimate final bookings from advance sales alone. Preview a range of planning buffers. A buffer shifts the quantity planned after forecasting and leaves the learned slope unchanged. The venue runs one screening of each of three film categories every day. Each auditorium has 160 seats. The manager must plan before the doors open. Advance reservations, posted ticket price, a pre-show rating and weekend status are available. Final occupancy is the answer. The busy flag is calculated from that answer at 110 seats. Both would leak the future if used as predictors.

# %%
cin = load_table("cinema")

features = cin[["advance"]]
truth = cin.seats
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
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.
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
view.columns.name = "Seats"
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
# At **1** on the rehearsal week axis, read **Typical day** as 87.4497 and **Observed** as 68.9048.
#
# A quiet line can arise because every week contains the same number of weekend screenings. That tells us the average pattern is fixed. It hides differences between Friday’s thriller and Sunday’s family film. This is why we will also grade individual predictions.
# ### Check the calculation
#
# Count rows and series before comparing the bars. A summary row may represent many transactions.

# %%
print(view.shape)

# ### Method notes
#
# **`map`**  A dictionary mapping replaces each known input with its associated output and typically yields a missing value for an absent key. List the unmapped source values before using the result as a grouping variable.
# **Check yourself.** Can the weekly averages agree while every individual forecast is wrong?
#
# **Reasoning.** Yes. High and low errors can offset. Rearranging predictions across shows preserves the weekly mean.
# ## 15 · Rehearse the settings
# Change one choice at a time. Here that choice is planning buffer. Each candidate receives the same training examples and the same rehearsal dates. A fresh estimator prevents information from one trial spilling into the next. Absolute error treats a shortfall and a surplus of the same size equally. Inspect this symmetric benchmark first.

# %%
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge


def screen(v):
    model = LinearRegression()
    model.fit(features[build], truth[build])
    p = pd.Series(model.predict(features) + v, index=cin.index)
    cost = np.abs(truth - p)
    return model, p, cost


grid = [-15, -10, -5, 0, 5, 10, 15]
trials = []
for v in grid:
    fitted, p, errors = screen(v)
    trials.append([errors[build].mean(), errors[review].mean()])
view = pd.DataFrame(
    trials, index=list(map(str, grid)), columns=["Training", "Rehearsal"]
)
print("Lowest rehearsal value", view.Rehearsal.idxmin())
view.index.name = "Planning buffer"
view.columns.name = "MAE in seats"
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
# At **0** on the planning buffer axis, read **Training** as 18.622 and **Rehearsal** as 18.5928.
#
# A low training value is useful for diagnosing fit. It is a poor reason to prefer a model in isolation. Compare the size of any rehearsal improvement with the cost of another feature, a slower process or an extra staffing commitment. The final block is still sealed.
# ### Check the calculation
#
# Place the first and last observations side by side. Check whether looking only at these two would hide a reversal in the middle.

# %%
display(view.iloc[[0,-1]].round(3))

# ### Method notes
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.
# **Check yourself.** Why might the top two settings change places next month?
#
# **Reasoning.** Each is being judged on a limited number of programme weeks. A holiday or a surprise success can change their ranking.
# ## 16 · Put one forecast on the desk
# The venue proposes planning buffer of 0 as a fixed demonstration policy. It was specified before ranking the candidates and need not win the rehearsal. Keep that proposal unchanged for the audit. First read six consecutive shows. Identify the largest disagreement and explain what a manager would have seen at the time. A record number is an identifier here. It carries no legitimate information about popularity.

# %%
v = 0
candidate, p, errors = screen(v)
display(
    cin.loc[review, ["day", "film", "advance", "rating", "price"]].head(6)
)
view = pd.DataFrame(
    {
        "Projected seats": p[review],
        "Observed": truth[review],
        "Simple rule": reference[review],
    }
).iloc[:6]
view.index.name = "Record"
view.columns.name = "Seats"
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
# At **381** on the record axis, read **Projected seats** as 99.332 and **Observed** as 52.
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
baseline_loss = np.abs(truth - reference)
audit_loss = pd.DataFrame(
    {"Simple": baseline_loss[hold], "Candidate": errors[hold]}
)
display(audit_loss.mean())
view = audit_loss.groupby(cin.film[hold]).mean()
print("Counts", cin.film[hold].value_counts())
view.index.name = "Programme"
view.columns.name = "MAE in seats"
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
# At **Comedy** on the programme axis, read **Simple** as 21.1296 and **Candidate** as 18.621.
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
    diff = truth[hold] - est[hold]
    return ((-diff).clip(lower=0) + mult * diff.clip(lower=0)).mean()


rates = [1, 2, 3, 4, 5, 6]
view = pd.DataFrame(
    {
        name: [penalty(est, c) for c in rates]
        for name, est in [("Simple", reference), ("Candidate", p)]
    },
    index=rates,
)
view.index.name = "Shortfall multiplier"
view.columns.name = "Weighted seats per show"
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
# At **6** on the shortfall multiplier axis, read **Simple** as 69.6095 and **Candidate** as 54.0849.
#
# One excess seat costs one unit. A shortage costs the multiplier for each missing seat. Both curves reflect identical dates and different forecast errors. The slope reveals exposure to shortages. Parallel lines suggest similar exposure under these assumptions.
# ### Check the calculation
#
# Switch the rows and columns. The same observations can be easier to inspect across a row than down a long table.

# %%
display(view.round(2).T)

# ### Method notes
#
# **`clip`**  A value outside the supplied bounds is replaced by the nearest allowed boundary. Preserve an indicator for the values that changed. Capping implausible values can otherwise hide a source error or a genuinely important case.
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
# At **6** on the week removed axis, read **With one week removed** as 7.1771 and **Full period** as 5.6854.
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
# ## 20 · Worked lab · Simple linear regression
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### Why a straight line is a useful first model
#
# Imagine standing beside dispatch with a ruler and a map. An order needs time for preparation before anyone travels. Each extra kilometre then adds travel time. A line expresses these two parts separately. Write **predicted minutes = b + w × kilometres**. The intercept b sets the starting level and the weight w sets the increase per kilometre. At b = 10 and w = 3, a five-kilometre order takes 25 predicted minutes. Increasing the slope to four adds five minutes on this route but ten minutes on a ten-kilometre route.
#
# The model makes a simplifying assumption. A kilometre has the same incremental effect at both distances. This may fail when long routes enter faster roads or cross a congested bridge. A good fit is evidence about prediction in these data. It does not isolate the causal effect of moving the destination.
#
# ### How training chooses a line
#
# Start with three illustrative orders. Distances are 1, 2 and 3 km. Times are 13, 17 and 18 minutes. For a candidate line calculate an error at every point, square each one, then add. The squares make a miss of four minutes count as much as four misses of two minutes. Positive and negative mistakes cannot cancel.
#
# | Candidate | Predicted minutes | Residuals | Sum of squares |
# |---|---|---|---:|
# | Always 16 | 16, 16, 16 | −3, 1, 2 | 14 |
# | 10 + 3x | 13, 16, 19 | 0, 1, −1 | 2 |
# | 11 + 2.5x | 13.5, 16, 18.5 | −0.5, 1, −0.5 | 1.5 |
#
# The last line goes through the point of averages, (2,16). The centred distances are −1, 0, 1. The centred times are −3, 1, 2. Their paired products sum to 5. Divide by the sum of squared centred distances, 2, to get a slope of 2.5. Subtract 2.5 × 2 from 16 to get the intercept 11. The full lab performs exactly these operations on 300 orders.
#
# ### What should the manager report?
#
# For the last line, mean squared error is 1.5/3 = 0.5 squared minutes. Taking its square root gives an RMSE of about 0.71 minutes. Mean absolute error is 1/3 minute. An R² compares squared errors with always predicting the observed mean. Here 1 − 1.5/14 is about 0.893. That is a relative reduction in squared error on this tiny sample, not an 89.3% probability of getting an order right. On new data R² can be negative.
#
# **Diagnostic.** A curved pattern in residuals suggests missing curvature. A widening fan warns that the range of plausible arrival times grows with distance. If rain separates the residuals into two bands, try a rain indicator as a second input. This is the transition from simple to multiple regression.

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

# ### 01 / Draw a line by hand
# Write predicted time as intercept + slope × distance. The intercept is the fitted time at zero km. The slope is extra minutes per kilometre. A residual is actual minus predicted. Positive means the promise was too short.

# %%
train, valid = df.iloc[:300], df.iloc[300:450]
hand = 10 + 3*valid.km
print(pd.DataFrame({"actual":valid.minutes,"hand":hand,"residual":valid.minutes-hand}).head())

# ### Calculate a loss by hand
#
# |Distance (km)|Observed (min)|Predicted (min)|Residual|
# |---|---|---|---|
# |2|18|16|+2|
# |5|21|25|−4|
# |8|36|34|+2|
#
# For these illustrative orders the mean signed residual is zero. MAE is 8/3 minutes and mean squared error is 24/3 squared minutes. Squaring makes the four-minute miss count four times as much as either two-minute miss.
# ### 02 / Fit by least squares
# Squaring avoids cancellation of early and late arrivals. The least-squares slope divides the sum of centred distance-time products by the sum of squared centred distances. The intercept forces the line through the training means.

# %%
x,y = train.km,train.minutes
slope = ((x-x.mean())*(y-y.mean())).sum()/((x-x.mean())**2).sum()
intercept = y.mean()-slope*x.mean()
fit = intercept + slope*valid.km
print("Intercept and slope",round(intercept,2),round(slope,2))
for name,p in [("Median",train.minutes.median()),("Hand",hand),("Fit",fit)]:
    print(name,"MAE (min)",round((valid.minutes-p).abs().mean(),2))

# Mean absolute error averages the size of mistakes in minutes. The fitted line minimises squared training errors. A lower validation MAE is possible but never guaranteed.
# ### 03 / Read the residuals

# %%
err = valid.minutes-fit
fig, axes = plt.subplots(1,2,figsize=(10,4))
axes[0].scatter(valid.km,valid.minutes,alpha=.5)
line = np.array([1,12])
axes[0].plot(line,intercept+slope*line,color="#D55E00",label="Fit")
axes[0].plot(line,10+3*line,ls="--",color="black",label="Hand")
axes[0].set(xlabel="km",ylabel="Minutes")
axes[0].legend()
for flag in [0,1]:
    mask = valid.rain==flag
    axes[1].scatter(valid.km[mask],err[mask],label=["Dry","Rain"][flag],alpha=.6)
axes[1].axhline(0,color="grey")
axes[1].set(xlabel="km",ylabel="Residual (minutes)")
axes[1].legend()
plt.tight_layout()
plt.show()
print(err.groupby(valid.rain).mean())

# Rainy deliveries sit higher. A positive mean residual indicates underestimation. Try a separate rain term before adding complicated distance curves. Avoid interpreting the intercept as measured packing time because the sample starts at one kilometre.
# ### Reading the result
# Both lines round to 3.04 minutes of MAE. The fitted line underestimates rainy trips by 5.41 minutes on average and overestimates dry trips by 0.94 minutes.
# ### In class · 15 minutes
# The app wants to limit underestimates over five minutes. Add buffers of 0, 2 and 5 minutes to the hand line. Compare MAE and breach rates by weather. Recommend a policy with evidence.
#
# **Exit question** · What does a +7 minute residual mean? Choose between “Seven minutes later than predicted” and “Seven minutes earlier”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`choice`**  Random draws come from a sequence or an integer range. A size tuple specifies the output shape. Replacement permits repeated positions, an essential feature in ordinary bootstrap resampling.
#
# **`astype`**  This conversion asks for a representation, not a cleaning strategy. A narrow integer type may discard fractional detail or overflow. Test both the range before conversion and a small round trip afterwards.
#
# **`where`**  With a condition and two alternatives, the result uses the first alternative at true positions and the second elsewhere. Both argument expressions can be evaluated before selection. Use a guarded numerical operation when an invalid division is possible.
#
# **`median`**  Sort the measurements first. For an odd count the middle observation determines the result. For an even count average the central pair. The median can resist an extreme value while still changing when many observations move together.
# ## 21 · Compare methods · ML workflow and leakage
# What happens if we turn a time estimate into a warning about being late?
#
# Use this companion case from M01 to compare assumptions. Identify one idea that transfers to the opening decision and one that would give a misleading answer. The exercise uses its own sample and operating assumptions.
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
# **`DecisionTreeClassifier`**  At each node candidate splits compete to reduce label impurity. max_depth limits how long the longest interview may become. min_samples_leaf protects against conclusions supported by too few training examples. A leaf frequency is a coarse probability and can be unstable near a boundary. Inspect a few complete paths.
#
# **`crosstab`**  With two categorical inputs the default cells contain counts. Normalising across rows changes each row into a conditional distribution. Confirm which axis supplies the population before interpreting a percentage.
# ## 22 · Independent management brief
# Draw the simplest feasible line for dry orders and another for rain. Compare both with the single-line benchmark. Explain what a driver should do outside the recorded range.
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
# Start with one shared slope and estimate separate average residuals for dry and wet journeys using training data. Evaluate the adjusted promise separately on both groups. If the slope itself changes with weather, test that additional interaction on a fresh period.
#
# **Return to your first call.** The same average miss can hide a promise that is consistently too short on rainy days. Explain whether your recommendation changed and name the specific result that influenced it.
# ## 23 · Method index
# |Method|First note|
# |---|---|
# |`agg`|Section 04|
# |`append`|Section 15|
# |`arange`|Section 05|
# |`array`|Section 03|
# |`astype`|Section 20|
# |`between`|Section 13|
# |`binomial`|Section 20|
# |`choice`|Section 20|
# |`clip`|Section 18|
# |`crosstab`|Section 21|
# |`DecisionTreeClassifier`|Section 21|
# |`default_rng`|Section 20|
# |`fit`|Section 06|
# |`groupby`|Section 13|
# |`idxmax`|Section 05|
# |`idxmin`|Section 13|
# |`import`|Section 06|
# |`LinearRegression`|Section 06|
# |`map`|Section 14|
# |`mean`|Section 04|
# |`mean_absolute_error`|Section 06|
# |`median`|Section 20|
# |`predict`|Section 06|
# |`root_mean_squared_error`|Section 06|
# |`value_counts`|Section 17|
# |`where`|Section 20|
