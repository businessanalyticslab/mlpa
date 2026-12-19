# Python cell script · M11 · Time series and inventory
# https://businessanalyticslab.github.io/mlpa/guides/M11.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M11.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m11-forecasting-and-inventory/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m11-forecasting-and-inventory/practice.ipynb)
# # M11 · Time series and inventory
#
# At 7 am the kitchen needs a number of portions, not a graph of expected sales. A stockout loses ₹60 and a leftover costs ₹25. Should the chef deliberately cook above the central forecast?
#
# ### What you will decide
#
# A forecast answers what might happen. An order reflects the cost of being wrong and the lead time to replenish.
#
# |Question|Case definition|
# |---|---|
# |What does one observation represent?|One trading date|
# |What do we want to learn?|Meals demanded as approximated by sales|
# |What information must stay outside the inputs?|End-of-day sales|
# |What happens after scoring?|Set the morning order|
#
# **Make a first call.** Write the action you would authorise today and one piece of evidence that could change it. Keep the note until the final briefing. If you work in a team, ask one person to represent the customer, another to defend the budget and a third to check how the evidence was collected.
#
# ### Choose a path
#
# |Session|Activity|Your output|
# |---|---|---|
# |1 · See the model|Explore the first 6 visual explanations|A sketch and a prediction in your own words|
# |2 · Change the setting|Move the method into the cinema case|A decision with a numerical comparison|
# |3 · Check the reasoning|Run the worked lab and compare with M02|A reproducible test and a limitation|
# |4 · Defend the decision|Complete the independent brief and practice file|A short recommendation for management|
#
# Start with the pictures. Move the controls in the [interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M11.html), inspect a surprising result and try the question before opening its answer. In Colab run the cells from the beginning. Each case starts a fresh analysis and can reuse names from the previous one. In Spyder use the cell markers in the [Python file](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m11-forecasting-and-inventory/lesson.py). The saved tables are a reference for checking your own run. Randomised fits, runtime measurements and small numerical details can vary across installations.
#
# [Open the classroom simulation and quiz](https://businessanalyticslab.github.io/mlpa/#M11/lab)
# ### Sell the last lunch
#
# The chef has already cooked ninety portions. Across ten equally likely forecasts, four would sell portion ninety-one and six would leave it unsold. Calculate the expected benefit of one more lunch using the course costs. Repeat with only two forecasts above ninety.
#
# **Check yourself.** What should we notice?
#
# **Reasoning.** In the first case the expected gain is 0.4 × 60 minus 0.6 × 25, or ₹9. In the second it is 0.2 × 60 minus 0.8 × 25, or a loss of ₹8. A forecast that customers probably will not buy the last unit can still justify preparing it.
#
# [Watch the narrated walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M11.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m11)
# ## 01 · Open the case file
# Our working file is [demand.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/demand.csv). One row represents **one trading date**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
#
# `df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/demand.csv")`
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
df=load_table("demand")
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

# **Review decision.** Reserve end-of-day sales for the appropriate later audit. Name a field that would become unreliable if the source software changed. Who should be notified before the next prediction?
# ## 03 · Read the kitchen calendar
# A meal is perishable. A Monday forecast made on Sunday can use Sunday sales, but a seven-day procurement order cannot. Define the origin when the manager decides and the horizon until the quantity is needed. Sort dates, check duplicates and compare against a complete calendar. A closed café and an absent till file require different treatment.

# %%
d = df.assign(date=pd.to_datetime(df.date)).set_index("date").sort_index()
assert d.index.is_unique
s = d.meals.asfreq("D")
print(s.isna().sum())
assert s.notna().all()
view = (
    s.iloc[:112]
    .groupby(s.iloc[:112].index.day_of_week)
    .agg(["mean", "median"])
)
view.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
view.index.name = "Trading day"
view.columns.name = "Portions"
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
# At **Mon** on the trading day axis, read **mean** as 72.375 and **median** as 72.5.
#
# A repeated weekly pattern makes the previous day a poor comparison across a weekend. If stock ran out, sales may understate demand. Record denied orders before assuming low observed sales mean low interest.
# ### Check the calculation
#
# Locate the first observation by position. Check the units before interpreting its values.

# %%
print(view.iloc[0].round(4))

# ### Method notes
#
# **`to_datetime`**  Supply a format when date order could be ambiguous. In a format code, uppercase M is minutes and lowercase m is month. Check the resulting date bounds and count unparsed entries before sorting or deriving time features.
#
# **`set_index`**  An index gives meaning to label-based selection. Verify uniqueness if you expect one row per label. A repeated index can legitimately return a table where a scalar or single record was expected.
#
# **`isna`**  This test produces a Boolean marker for each missing value. Ordinary equality against a missing value is unreliable. Combine the markers by row to count people affected and by column to locate the source of the problem.
#
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** What should happen to an unknown Tuesday?
#
# **Reasoning.** Investigate the gap. A zero would teach the system that nobody wanted lunch.
# ## 04 · Separate recurring patterns
# Trend describes a sustained movement. Seasonality repeats on a known cycle. The remainder includes events, measurement problems and chance variation. An additive decomposition assumes a broadly stable seasonal size in portions. Multiplicative patterns scale with the level. Use only history for exploration because a centred smoother can borrow future observations.

# %%
from statsmodels.tsa.seasonal import seasonal_decompose

history = s.iloc[:112]
parts = seasonal_decompose(history, period=7)
fig = parts.plot()
fig.set_size_inches(9, 6)
fig.tight_layout()
plt.show()

# Read vertically at a date. The trend and weekday contribution explain part of the observed height. Residual spikes are questions for the kitchen diary. Missing trend estimates at the ends arise from the centred window.
# **Check yourself.** Why avoid using this fitted trend directly as a live feature?
#
# **Reasoning.** Some values depend on later days that were unavailable at the forecast origin.
# ## 05 · Let yesterday compete with last week
# A moving average gives equal weight to recent days. Exponential smoothing updates the previous level by a fraction of its most recent error. Larger alpha reacts quickly. A seasonal naive rule repeats the demand from seven days ago. Shift before calculating rolling summaries so each forecast uses only known observations.

# %%
bench = pd.DataFrame(
    {
        "Actual": s,
        "Week ago": s.shift(7),
        "Rolling": s.shift().rolling(7).mean(),
        "Smoothed": s.shift().ewm(alpha=0.4, adjust=False).mean(),
    }
)
view = bench.iloc[98:112].copy()
view.index = view.index.strftime("%d %b")
view.index.name = "Date"
view.columns.name = "Meals"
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
# At **24 Apr** on the date axis, read **Actual** as 98 and **Week ago** as 82.
#
# A smooth projection may miss both weekday peaks and weekend troughs. The weekly rule adapts to the calendar but repeats a one-off event for another week. Keep this inexpensive competitor in the final comparison.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# ### Method notes
#
# **`shift`**  A positive displacement places earlier observations beside later rows. Sort chronologically first. For several independent entities, shift within each entity to avoid using the last record of a different person or branch.
#
# **`rolling`**  An integer window uses the specified number of consecutive records. It is a time interval only if the observations are evenly spaced as expected. Specify the minimum number of valid records when missing dates are possible.
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** Would the rolling rule be valid for an entire week ordered today?
#
# **Reasoning.** Only the first forecast can use yesterday’s actual. Later forecasts must avoid consuming unknown actuals.
# ## 06 · Rehearse each ordering morning
# Create lagged inputs from yesterday, last week and two weeks ago. SVR fits a function with a tolerance band. Errors inside the band cost nothing under its insensitive loss. Outside the band they incur a penalty controlled by C. A radial kernel allows a curved response. Refit only with information preceding each decision.

# %%
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

lags = pd.concat([s.shift(j) for j in [1, 7, 14]], axis=1)
lags.columns = ["one", "seven", "fourteen"]
forecast = []
for i in range(84, 112):
    model = make_pipeline(StandardScaler(), SVR(C=30, epsilon=3)).fit(
        lags.iloc[14:i], s.iloc[14:i]
    )
    forecast.append(model.predict(lags.iloc[[i]])[0])
errors = pd.DataFrame(
    {
        "Weekly": s.iloc[84:112].values - s.shift(7).iloc[84:112].values,
        "SVR": s.iloc[84:112].values - forecast,
    }
)
view = errors.abs().groupby(np.arange(28) // 7 + 1).mean()
view.index.name = "Validation week"
view.columns.name = "Mean absolute miss"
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
# At **1** on the validation week axis, read **Weekly** as 5.2857 and **SVR** as 6.2294.
#
# Each week summarises seven genuine one-day forecasts. A model can lose on holiday weeks even if it wins overall. Select the competitor before opening the last 28 days. A next-week task needs a separate backtest.
# ### Check the calculation
#
# Inspect the last two rows. These are selected by position. Check how the source table was ordered before treating them as the latest observations.

# %%
display(view.tail(2).round(3))

# ### Method notes
#
# **`concat`**  Concatenation aligns the other axis by its labels. Check column names and types before stacking rows. A source identifier can distinguish original offsets after the combined table receives a new index.
#
# **`make_pipeline`**  Follow the arguments from left to right like stations at an airport. Each intermediate station must know how to transform a table. The final station makes the decision or estimate. A validation routine can copy and fit this entire chain in each round, protecting the validation rows from the learning steps.
#
# **`StandardScaler`**  Each column gets its own training mean and scale. A transformed value of two means two fitted standard deviations above that column’s mean. It does not mean twice the original amount. Save these values for later inference. Large outliers can pull both the mean and the scale, so inspect distributions first.
#
# **`SVR`**  This estimator predicts a number using a tolerance band. Within epsilon, small misses do not add to the prediction-loss term. C balances deviations outside the band against model complexity. If the target remains in business units, epsilon is in those same units. Input scaling still matters to the kernel.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
# **Check yourself.** What does epsilon equal to three mean?
#
# **Reasoning.** A prediction within three portions incurs no error penalty in the SVR fitting objective.
# ## 07 · Order for asymmetric losses
# Waste costs ₹25 per portion and a shortage costs ₹60. Under a continuous demand approximation the critical fraction is 60 divided by 85, about 0.706. A further portion helps when it prevents a stockout and hurts when it goes unused. Find a historical forecast-error quantile at that fraction. Positive errors mean underproduction.

# %%
err = errors.Weekly
print("Buffer", err.quantile(60 / 85))
buffers = np.arange(-8, 17, 2)
view = pd.DataFrame(
    {
        "Waste": [25 * (b - err).clip(lower=0).mean() for b in buffers],
        "Shortage": [60 * (err - b).clip(lower=0).mean() for b in buffers],
    },
    index=buffers,
)
view["Total"] = view.sum(axis=1)
view.index.name = "Extra portions"
view.columns.name = "Average daily INR"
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
# At **4** on the extra portions axis, read **Waste** as 132.1429 and **Shortage** as 143.5714.
#
# Minimise total cost. The point where waste and shortage bills cross has no general optimality property. Discrete portions, kitchen capacity and changing menus can shift the best practical order.
# ### Check the calculation
#
# Read the simple column averages. Each plotted row receives equal weight regardless of how many observations it represents.

# %%
print(view.mean().round(4))

# ### Method notes
#
# **`quantile`**  The probability argument is a fraction between zero and one. With linear interpolation the result can lie between observations. Keep the chosen interpolation method consistent across groups and report how many measurements support the estimate.
#
# **`clip`**  A value outside the supplied bounds is replaced by the nearest allowed boundary. Preserve an indicator for the values that changed. Capping implausible values can otherwise hide a source error or a genuinely important case.
# **Check yourself.** What if unused meals have salvage value?
#
# **Reasoning.** The effective overage cost falls and stocking more becomes attractive, all else equal.
# ## 08 · Transfer to airline traffic
# Monthly passenger totals grow and the seasonal peaks widen. Stationarity means relevant properties such as mean, variance and lag relationships remain stable over time. Logs can stabilise proportional growth. Differencing subtracts earlier observations. ARIMA combines autoregression on past values, differencing and moving-average terms for past forecast innovations. A seasonal extension repeats these ideas at lag twelve.

# %%
from statsmodels.tsa.statespace.sarimax import SARIMAX

air = load_table("passengers")
series = air.Passengers
log = np.log(series[:-12])
fit = SARIMAX(log, order=(1, 1, 0), seasonal_order=(0, 1, 1, 12)).fit(
    disp=False
)
f = fit.get_forecast(12)
view = pd.DataFrame(
    {
        "Actual": series[-12:].values,
        "Same month last year": series[-24:-12].values,
        "Seasonal ARIMA": np.exp(f.predicted_mean.values),
    },
    index=air.Month.iloc[-12:].str[-2:],
)
print(np.exp(f.conf_int().head()))
view.index.name = "Final year month"
view.columns.name = "Passengers in thousands"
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
# At **01** on the final year month axis, read **Actual** as 417 and **Same month last year** as 360.
#
# The model uses one recent autoregressive term, an ordinary difference, a seasonal difference and one seasonal innovation term. Exponentiating a central log forecast gives a median under log-normal errors. The interval grows from model assumptions. Compare it with actual coverage across several origins.
# ### Check the calculation
#
# Look at the last row in isolation and reconstruct its position on the chart.

# %%
print(view.iloc[-1].round(4))

# **Check yourself.** Can we promise every flight will fit inside these bounds?
#
# **Reasoning.** No. These are monthly aggregates under a model, with uncertainty and a different unit from an individual flight.
# ## 09 · Compare the same observations
# Compare last week with a seven-day rolling mean under the kitchen’s stated prices. Treat quantities as divisible for this approximation. Round to feasible batches before issuing orders.
#
# The unit on the report is **rupees of portion mismatch**. Call the current arrangement A and the proposed alternative B. Lower cost is better. To compare them fairly, retain both outcomes on the same row. An easy case should help both methods, and a difficult case should challenge both. Comparing A on an ordinary Monday and B during a disruption would mix a change of method with a change of workload.
#
# We will subtract B from A. A positive number means the proposed change saves something. A negative number means it makes this case worse. This convention is easy to reverse by accident, so check the first observation by hand before showing the result to a manager.

# %%
d = bench.iloc[84:112]
w = d.Actual - d["Week ago"]
r1 = d.Actual - d.Rolling
before_cost = np.asarray(
    60 * w.clip(lower=0) + 25 * (-w).clip(lower=0), dtype=float
)
after_cost = np.asarray(
    60 * r1.clip(lower=0) + 25 * (-r1).clip(lower=0), dtype=float
)
print(len(before_cost), len(after_cost))


# %%
paired = pd.DataFrame(
    {
        "A": before_cost,
        "B": after_cost,
        "group": np.asarray(
            np.where(d.index.day_of_week >= 5, "Weekend", "Weekday")
        ),
    }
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

# Days in a time series share events and forecast history. The row resampling below is an illustration of sensitivity only. For a temporal audit resample whole weeks and evaluate successive forecast origins. Try covering the totals and reading only the three bars. What conclusion would you draw? Now recover the sizes of gains and losses. Explain why a majority vote over cases need not agree with the total saving.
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
ax.set_xlabel("Mean saving in rupees of portion mismatch")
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
# Forecast one screening at a time using current reservations and the previous week’s matching film category. This time the daily pattern and individual programme both matter. The venue runs one screening of each of three film categories every day. Each auditorium has 160 seats. The manager must plan before the doors open. Advance reservations, posted ticket price, a pre-show rating and weekend status are available. Final occupancy is the answer. The busy flag is calculated from that answer at 110 seats. Both would leak the future if used as predictors.

# %%
cin = load_table("cinema")
cin["lag"] = cin.groupby("film").seats.shift(7)
cin = cin.dropna().copy()
features = pd.get_dummies(
    cin[["advance", "price", "rating", "weekend", "film", "lag"]],
    dtype=float,
)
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
# At **Thriller** on the film axis, read **advance** as 32.4034 and **seats** as 90.6639.
#
# The distance between advance and final counts is the walk-up audience. A popular show can sell many seats on the day even when the booking screen is quiet. These fictional records include a capacity ceiling. A sellout records seats filled and cannot tell you how many disappointed customers left.
# ### Check the calculation
#
# Locate the smallest plotted value in each column. If two rows tie the first one is returned.

# %%
print(view.idxmin())

# ### Method notes
#
# **`dropna`**  Specify the columns necessary for the particular analysis in subset. Dropping every row with any missing field can remove valid observations and change the study population. Compare inclusion rates across groups.
#
# **`get_dummies`**  A text category becomes a collection of indicator columns. The cinema programme is predeclared as Comedy, Family and Thriller throughout the simulation. In a live pipeline fit an encoder on training records and define an explicit response to a category outside the approved catalogue.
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
# At **1** on the rehearsal week axis, read **Typical day** as 87.535 and **Observed** as 68.9048.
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
# Change one choice at a time. Here that choice is svr penalty. Each candidate receives the same training examples and the same rehearsal dates. A fresh estimator prevents information from one trial spilling into the next. Absolute error treats a shortfall and a surplus of the same size equally. Inspect this symmetric benchmark first.

# %%
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR


def screen(v):
    model = make_pipeline(StandardScaler(), SVR(C=v, epsilon=4))
    model.fit(features[build], truth[build])
    p = pd.Series(model.predict(features), index=cin.index)
    cost = np.abs(truth - p)
    return model, p, cost


grid = [0.1, 1, 5, 10, 25, 50, 100]
trials = []
for v in grid:
    fitted, p, errors = screen(v)
    trials.append([errors[build].mean(), errors[review].mean()])
view = pd.DataFrame(
    trials, index=list(map(str, grid)), columns=["Training", "Rehearsal"]
)
print("Lowest rehearsal value", view.Rehearsal.idxmin())
view.index.name = "SVR penalty"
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
# At **100** on the svr penalty axis, read **Training** as 7.6928 and **Rehearsal** as 12.487.
#
# A low training value is useful for diagnosing fit. It is a poor reason to prefer a model in isolation. Compare the size of any rehearsal improvement with the cost of another feature, a slower process or an extra staffing commitment. The final block is still sealed.
# ### Check the calculation
#
# Place the first and last observations side by side. Check whether looking only at these two would hide a reversal in the middle.

# %%
display(view.iloc[[0,-1]].round(3))

# **Check yourself.** Why might the top two settings change places next month?
#
# **Reasoning.** Each is being judged on a limited number of programme weeks. A holiday or a surprise success can change their ranking.
# ## 16 · Put one forecast on the desk
# The venue proposes svr penalty of 25 as a fixed demonstration policy. It was specified before ranking the candidates and need not win the rehearsal. Keep that proposal unchanged for the audit. First read six consecutive shows. Identify the largest disagreement and explain what a manager would have seen at the time. A record number is an identifier here. It carries no legitimate information about popularity.

# %%
v = 25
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
# At **381** on the record axis, read **Projected seats** as 59.9139 and **Observed** as 52.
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
# At **Comedy** on the programme axis, read **Simple** as 21.1541 and **Candidate** as 10.7857.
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
# At **6** on the shortfall multiplier axis, read **Simple** as 69.438 and **Candidate** as 41.0413.
#
# One excess seat costs one unit. A shortage costs the multiplier for each missing seat. Both curves reflect identical dates and different forecast errors. The slope reveals exposure to shortages. Parallel lines suggest similar exposure under these assumptions.
# ### Check the calculation
#
# Switch the rows and columns. The same observations can be easier to inspect across a row than down a long table.

# %%
display(view.round(2).T)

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
# At **5** on the week removed axis, read **With one week removed** as 11.257 and **Full period** as 10.5139.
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
# ## 20 · Worked lab · Time series and inventory
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### Why a forecast requires a clock
#
# Write the question as if you are placing an order. At closing time on Sunday, how many lunches will we need on Monday? The **forecast origin** is Sunday evening. The **horizon** is one trading day. The **frequency** is daily. The choice fixes what is knowable. On Thursday evening a forecast for the entire next week cannot use observed sales from next Monday.
#
# ### Separate the patterns
#
# A level is the typical demand around which orders move. A trend is a persistent change, perhaps growth after a new hostel opens. Seasonality is a recurring pattern at a known interval. A campus café may have a seven-day cycle. Residual variation includes unexpected events and measurement error. Long-term business cycles have less regular timing than weekday effects.
#
# A lag of one simply retrieves yesterday’s value. A lag of seven retrieves the same weekday a week ago, provided the table contains one row per calendar day in order. A missing date breaks that equivalence. Distinguish zero sales on a closed day from an absent observation. Build a complete calendar before creating lags.
#
# ### Compare plausible forecasting rules
#
# Suppose the last four Mondays sold 70, 85, 75 and 90 portions. A seasonal naïve forecast gives 90. A four-Monday mean gives 80. The mean dampens one unusual week but reacts slowly to growth. Simple exponential smoothing updates a level by moving part of the way towards the newest observation. A previous level of 80, observation of 90 and weight 0.3 produce 83. Explicit seasonal smoothing can maintain a separate adjustment for each weekday.
#
# An autoregression learns weights on past values instead of fixing them. Differencing subtracts a preceding value to model changes when the level drifts. An ARIMA model combines autoregressive terms, differencing and past forecast errors. Here short history and strong weekdays make a simple seasonal benchmark essential before considering that complexity.
#
# ### Why ordering differs from forecasting
#
# An extra portion loses ₹25 when wasted but avoids ₹60 of lost contribution when needed. If demand exceeds the current stock with probability 0.4, the expected gain from the next portion is 0.4 × 60 − 0.6 × 25 = ₹9. Keep adding while that gain is positive. At the balance point the probability of sufficient stock is roughly 60/85. This is the target quantile used below. Real batch sizes and capacity may restrict the final decision.
#
# **Check yourself.** A store always sells exactly the 80 meals it prepares. Can you conclude expected demand is 80? No. Sales have been capped. Record unfilled orders and stockout time before training on sales as demand.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(41)
dates = pd.date_range("2026-01-05",periods=140)
meals = np.array([74,80,84,82,95,48,38])[dates.day_of_week] + rng.normal(0,7,140)
df = pd.DataFrame(dict(date=dates, meals=meals.round().astype(int)))
print(df.head().to_string(index=False))

# ### 01 / Simulate the information boundary
# A lag looks backwards. For a one-day-ahead forecast, yesterday is known. Last week’s same weekday may be more useful. A random split can put future demand in training.

# %%
df["yesterday"] = df.meals.shift(1)
df["last_week"] = df.meals.shift(7)
df["four_weeks"] = pd.concat([df.meals.shift(j) for j in [7,14,21,28]],axis=1).mean(axis=1)
print(df.iloc[28:32])

# ### Compare two stocking mistakes
#
# |Demand|Prepared|Waste (₹)|Lost sales cost (₹)|
# |---|---|---|---|
# |80|76|0|240|
# |80|84|100|0|
# |80|80|0|0|
#
# Both misses have magnitude four. The shortage costs ₹140 more. An error metric that weights both equally misses that commercial difference.
# ### 02 / Walk forward one day at a time
# Use days 29–112 to compare rules. Each forecast uses only values preceding its date. Tomorrow’s forecast can use today’s realised demand. This evaluation would be inappropriate for an entire month ordered in advance.

# %%
dev = df.iloc[28:112]
test = df.iloc[112:]
rules = ["yesterday","last_week","four_weeks"]
mae = dev[rules].sub(dev.meals,axis=0).abs().mean()
print(mae)
rule = mae.idxmin()
errors = dev.meals-dev[rule]
lo,hi = errors.quantile([.1,.9])
plt.figure(figsize=(10,3))
plt.plot(test.index,test.meals,label="Actual")
plt.plot(test.index,test[rule],label="Forecast",color="#D55E00")
plt.fill_between(test.index,test[rule]+lo,test[rule]+hi,alpha=.15)
plt.ylabel("Meals")
plt.xlabel("Day index")
plt.legend()
plt.show()

# The shaded range adds the historical 10th and 90th percentile errors to each forecast. Its intended coverage is about 80% when errors remain similar. Check coverage instead of promising it.
# ### 03 / Convert errors into stock
# One extra meal saves ₹60 when short and costs ₹25 when left over. Balance these by targeting the 60/(60+25) quantile of demand. Estimate its adjustment from past forecast errors.

# %%
buffer = errors.quantile(60/85)
def cost(q,observed):
    return 25*np.maximum(q-observed,0)+60*np.maximum(observed-q,0)
for extra in [0,buffer]:
    q = (test[rule]+extra).round()
    print("Buffer",round(extra,2),"Total INR",cost(q,test.meals).sum())
print("Coverage",(test.meals-test[rule]).between(lo,hi).mean())

# The buffer can lose on a small batch. The calculation assumes recorded meals equal demand. If sales stop when stock runs out, the data conceal how much customers wanted.
# ### Reading the result
# The four-week rule averages six meals of development error. The buffer reduces final cost from ₹6,490 to ₹5,155.
# ### In class · 15 minutes
# Play four rounds of seven trading days. Freeze a rule on the development window and change waste to ₹50. Record waste, unmet demand, cost and coverage on the last 28 days. Compare with always ordering last week’s demand.
#
# **Exit question** · What would leak future demand? Choose between “A centred rolling average” and “Last Monday’s demand”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.
#
# **`astype`**  This conversion asks for a representation, not a cleaning strategy. A narrow integer type may discard fractional detail or overflow. Test both the range before conversion and a small round trip afterwards.
# ## 21 · Compare methods · Simple linear regression
# How would a straight-line forecast cope with weekly variation?
#
# Use this companion case from M02 to compare assumptions. Identify one idea that transfers to the opening decision and one that would give a misleading answer. The exercise uses its own sample and operating assumptions.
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
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`choice`**  Random draws come from a sequence or an integer range. A size tuple specifies the output shape. Replacement permits repeated positions, an essential feature in ordinary bootstrap resampling.
#
# **`where`**  With a condition and two alternatives, the result uses the first alternative at true positions and the second elsewhere. Both argument expressions can be evaluated before selection. Use a guarded numerical operation when an invalid division is possible.
#
# **`median`**  Sort the measurements first. For an odd count the middle observation determines the result. For an even count average the central pair. The median can resist an extreme value while still changing when many observations move together.
# ## 22 · Independent management brief
# Compare a rule for daily cooking with a supplier order placed seven days in advance. Specify what is observable at both origins. Show the effect of changing the shortage cost to ₹25.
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
# Use only values already observed at each origin. A weekly seasonal forecast is feasible for the full next week. A lag-one forecast would need recursive estimates for later days. Equal shortage and waste costs give a median target in the simple single-period model.
#
# **Return to your first call.** A forecast answers what might happen. An order reflects the cost of being wrong and the lead time to replenish. Explain whether your recommendation changed and name the specific result that influenced it.
# ## 23 · Method index
# |Method|First note|
# |---|---|
# |`agg`|Section 03|
# |`append`|Section 06|
# |`arange`|Section 06|
# |`array`|Section 20|
# |`astype`|Section 20|
# |`between`|Section 13|
# |`binomial`|Section 21|
# |`choice`|Section 21|
# |`clip`|Section 07|
# |`concat`|Section 06|
# |`default_rng`|Section 20|
# |`dropna`|Section 13|
# |`fit`|Section 06|
# |`get_dummies`|Section 13|
# |`groupby`|Section 03|
# |`idxmax`|Section 05|
# |`idxmin`|Section 13|
# |`isna`|Section 03|
# |`make_pipeline`|Section 06|
# |`map`|Section 14|
# |`mean`|Section 05|
# |`median`|Section 21|
# |`predict`|Section 06|
# |`quantile`|Section 07|
# |`rolling`|Section 05|
# |`set_index`|Section 03|
# |`shift`|Section 05|
# |`StandardScaler`|Section 06|
# |`SVR`|Section 06|
# |`to_datetime`|Section 03|
# |`value_counts`|Section 17|
# |`where`|Section 21|
