# Python cell script · M11 · Time series and inventory
# https://businessanalyticslab.github.io/mlpa/guides/M11.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M11.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m11-forecasting-and-inventory/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m11-forecasting-and-inventory/practice.ipynb)
# # M11 · Time series and inventory
#
# ### Should the chef cook one more lunch?
#
# On four of ten comparable days the last portion would sell. A sale adds ₹60. An unsold lunch wastes ₹25. Is the next portion worth cooking?

# %%
print("Expected gain", 0.4 * 60 - 0.6 * 25)

# The expected gain is ₹9 even though the portion is more likely to be wasted than sold. The unequal costs change the choice.
#
# **Check yourself.** What if it sells on just two days out of ten?
#
# **Reasoning.** The expected gain becomes ₹12 minus ₹20. Skip the last portion under those assumptions.
# ![Will the extra meal sell? 40% — Earn ₹60. 60% — Waste ₹25.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/M11.png)
# ### The business decision
#
# At 7 am the kitchen needs a number of portions, not a graph of expected sales. A stockout loses ₹60 and a leftover costs ₹25. Should the chef deliberately cook above the central forecast?
#
# |Question|What matters in this case|
# |---|---|
# |What is one observation?|One trading date|
# |What are we trying to learn?|Meals demanded as approximated by sales|
# |Which evidence is unavailable at decision time?|End-of-day sales|
# |What can the team do?|Set the morning order|
#
# A forecast answers what might happen. An order reflects the cost of being wrong and the lead time to replenish.
#
# Predict an outcome before running the case. Compare it with the evidence and give one reason you might change your mind. The final brief asks you to defend your choice.
# ### Try this in class
#
# The chef has already cooked ninety portions. Across ten equally likely forecasts, four would sell portion ninety-one and six would leave it unsold. Calculate the expected benefit of one more lunch using the course costs. Repeat with only two forecasts above ninety.
#
# **Check yourself.** What did the group discover?
#
# **Reasoning.** In the first case the expected gain is 0.4 × 60 minus 0.6 × 25, or ₹9. In the second it is 0.2 × 60 minus 0.8 × 25, or a loss of ₹8. A forecast that customers probably will not buy the last unit can still justify preparing it.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M11.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m11)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 11–17 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m11-forecasting-and-inventory/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m11-forecasting-and-inventory/lesson.py)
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
# Check for incomplete rows and apparent duplicates. Before changing anything, ask what makes two observations distinct. A repeated feature pattern may describe two different customers. A missing value may be a measurement problem. Inspect a few examples and document why you keep or exclude them.

# %%
print("Incomplete rows", df.isna().any(axis=1).sum())
print("Exact repeats", df.duplicated().sum())
display(df.iloc[:, :7].describe(include="all").T.round(2))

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
# **Check yourself.** Can we promise every flight will fit inside these bounds?
#
# **Reasoning.** No. These are monthly aggregates under a model, with uncertainty and a different unit from an individual flight.
# ## 09 · Compare the same observations
# Compare last week with a seven-day rolling mean under the kitchen’s stated prices. Treat quantities as divisible for this approximation. Round to feasible batches before issuing orders.
#
# Use the same rows for both methods. Subtract the new cost from the original cost. A positive saving favours the new method. A negative value means that case became worse.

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

# Days in a time series share events and forecast history. The row resampling below is an illustration of sensitivity only. For a temporal audit resample whole weeks and evaluate successive forecast origins.
# ## 10 · Worked lab · Time series and inventory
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

# ### Simulate the information boundary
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
# ### Walk forward one day at a time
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
# ### Convert errors into stock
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
# ## 11 · Extension · The cinema commission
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
# ## 12 · Extension · Agree on a fair comparison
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
# ## 13 · Extension · Rehearse the settings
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
# ## 14 · Extension · Put one forecast on the desk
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
# ## 15 · Extension · Open the final six weeks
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
# ## 16 · Extension · Stress the business case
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
# ## 17 · Extension · Cross-examine the result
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
# ## 18 · Independent management brief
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
# **Compare with another method.** How would a straight-line forecast cope with weekly variation? Explore [Simple linear regression](https://businessanalyticslab.github.io/mlpa/guides/M02.html).
# ## 19 · Method index
#
# |Method|First use|
# |---|---|
# |`agg`|Section 03|
# |`append`|Section 06|
# |`arange`|Section 06|
# |`array`|Section 10|
# |`astype`|Section 10|
# |`bar`|Section 03|
# |`bar_label`|Section 09|
# |`barh`|Section 09|
# |`between`|Section 10|
# |`clip`|Section 07|
# |`concat`|Section 06|
# |`copy`|Section 05|
# |`DataFrame`|Section 05|
# |`default_rng`|Section 10|
# |`describe`|Section 02|
# |`dropna`|Section 11|
# |`duplicated`|Section 02|
# |`fit`|Section 06|
# |`get_dummies`|Section 11|
# |`groupby`|Section 03|
# |`idxmin`|Section 10|
# |`isna`|Section 02|
# |`legend`|Section 03|
# |`make_pipeline`|Section 06|
# |`mean`|Section 05|
# |`plot`|Section 04|
# |`predict`|Section 06|
# |`quantile`|Section 07|
# |`read_csv`|Section 01|
# |`reindex`|Section 09|
# |`rolling`|Section 05|
# |`Series`|Section 13|
# |`set_index`|Section 03|
# |`shift`|Section 05|
# |`StandardScaler`|Section 06|
# |`subplots`|Section 03|
# |`SVR`|Section 06|
# |`to_datetime`|Section 03|
# |`value_counts`|Section 09|
# |`where`|Section 09|
