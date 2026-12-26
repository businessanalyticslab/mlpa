# Python cell script · M02 · Simple linear regression
# https://businessanalyticslab.github.io/mlpa/guides/M02.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M02.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m02-linear-regression/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m02-linear-regression/practice.ipynb)
# # M02 · Simple linear regression
#
# ### Estimate a trip without a model
#
# A driver needs ten minutes to collect the order and three minutes per kilometre. For eight kilometres, what should the customer see if the actual journey later takes 39 minutes?

# %%
promise = 10 + 3 * 8
print("Quote", promise, "Miss", 39 - promise)

# Quote 34 minutes. The positive five-minute residual means the driver took longer. A prediction can be useful even when it needs a separate buffer for a service guarantee.
#
# **Check yourself.** If the trip were two kilometres longer, how much would the estimate increase?
#
# **Reasoning.** Six minutes. The collection allowance stays fixed.
# ![Where is the observed arrival? Above line — Longer than quoted. Below line — Earlier than quoted.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/M02.png)
# ### The business decision
#
# Dispatch wants a promise a driver can calculate in their head. The analyst wants the best-fitting equation. If both miss by roughly three minutes, what would earn the analyst’s version a place on the screen?
#
# |Question|What matters in this case|
# |---|---|
# |What is one observation?|One delivery|
# |What are we trying to learn?|Journey minutes|
# |Which evidence is unavailable at decision time?|Actual arrival time|
# |What can the team do?|Quote a duration|
#
# The same average miss can hide a promise that is consistently too short on rainy days.
#
# Predict an outcome before running the case. Compare it with the evidence and give one reason you might change your mind. The final brief asks you to defend your choice.
# ### Try this in class
#
# Draw a grid with distance along the floor and minutes up the wall. Mark the five small-example deliveries. Stretch a string through their centre. Measure each vertical gap in grid squares. Square each gap on paper, add the results and compare against a second team’s string.
#
# **Check yourself.** What did the group discover?
#
# **Reasoning.** Rotating around the mean preserves the fitted value at the centre. The longest horizontal distances give the end points considerable influence. Ask whether a correction to one extreme record would make you move the string. Then check the slope numerically.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M02.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m02)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Try the final task before opening the worked answers or comparing your approach with a partner.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m02-linear-regression/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m02-linear-regression/lesson.py)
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
# Check for incomplete rows and apparent duplicates. Before changing anything, ask what makes two observations distinct. A repeated feature pattern may describe two different customers. A missing value may be a measurement problem. Inspect a few examples and document why you keep or exclude them.

# %%
print("Incomplete rows", df.isna().any(axis=1).sum())
print("Exact repeats", df.duplicated().sum())
display(df.iloc[:, :7].describe(include="all").T.round(2))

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
# **Check yourself.** What would justify a larger commitment?
#
# **Reasoning.** Test smaller increases in comparable markets with an agreed holdout and measure incremental contribution after spend.
# ## 09 · Compare the same observations
# Put the timetable and the fitted line on the same hundred journeys. Treat one minute early and one minute late as equally inconvenient. Ask whether a more elaborate service can justify itself.
#
# Use the same rows for both methods. Subtract the new cost from the original cost. A positive saving favours the new method. A negative value means that case became worse.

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

# The two lines can exchange small advantages on many individual trips even when the grand total barely moves. A slightly better average does not automatically compensate for maintaining a fitted service.
# ## 10 · Worked lab · Simple linear regression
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

# ### Draw a line by hand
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
# ### Fit by least squares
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
# ### Read the residuals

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
# ## 11 · Independent management brief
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
# **Compare with another method.** What happens if we turn a time estimate into a warning about being late? Explore [ML workflow and leakage](https://businessanalyticslab.github.io/mlpa/guides/M01.html).
# ## 12 · Method index
#
# |Method|First use|
# |---|---|
# |`arange`|Section 05|
# |`array`|Section 03|
# |`astype`|Section 10|
# |`axhline`|Section 07|
# |`bar`|Section 04|
# |`bar_label`|Section 09|
# |`barh`|Section 09|
# |`binomial`|Section 10|
# |`choice`|Section 10|
# |`DataFrame`|Section 03|
# |`default_rng`|Section 10|
# |`describe`|Section 02|
# |`duplicated`|Section 02|
# |`fit`|Section 06|
# |`groupby`|Section 10|
# |`import`|Section 06|
# |`isna`|Section 02|
# |`legend`|Section 03|
# |`LinearRegression`|Section 06|
# |`mean`|Section 04|
# |`mean_absolute_error`|Section 06|
# |`median`|Section 10|
# |`plot`|Section 03|
# |`predict`|Section 06|
# |`read_csv`|Section 01|
# |`reindex`|Section 09|
# |`root_mean_squared_error`|Section 06|
# |`scatter`|Section 07|
# |`subplots`|Section 03|
# |`value_counts`|Section 09|
# |`where`|Section 10|
