# Python cell script · V02 · Statistical graphics with Seaborn
# https://businessanalyticslab.github.io/mlpa/guides/V02.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/V02.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v02-seaborn/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v02-seaborn/practice.ipynb)
# # V02 · Statistical graphics with Seaborn
#
# ### Do equal averages mean equal service?
#
# Two routes both average 30 minutes. One dispatcher claims that a single average hides the worst customer experience. Look at the individual trips.

# %%
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

trips = pd.DataFrame(
    {"Route": ["A"] * 3 + ["B"] * 3, "Minutes": [29, 30, 31, 15, 25, 50]}
)
sns.stripplot(
    data=trips,
    x="Minutes",
    y="Route",
    jitter=False,
    size=10,
    color="#00695c",
)
plt.axvline(40, color="#b34b19", ls="--")
plt.show()

# Route A is tightly grouped. Route B includes a fifty-minute trip. The line marks a forty-minute promise. Dots let us see all six observations.
#
# **Check yourself.** Can three trips establish the better route?
#
# **Reasoning.** They illustrate a difference in this sample. Collect comparable trips across shifts before changing routes.
# ![How many observations are there? Few — Plot every trip. Many — Show a distribution.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/V02.png)
# ### The full case
#
# The dispatch team has hundreds of records and a new operating pattern. Can you show where delays concentrate without hiding sample sizes behind an attractive plot?
#
# ### Before you begin
#
# Review pandas grouping, uncertainty and Matplotlib axes. The generated classroom deliveries reproduce the published delivery.csv table.
#
# Use the interactive guide to read, search and try the experiments without an account. For editable code, open the lesson in Colab, save a copy and run the first cell with Shift + Enter. The output belongs to the code directly above it. A saved result can remain visible after you disconnect. Run from the beginning whenever you reopen the notebook so that the names in memory match the examples.
#
# In Spyder, open the lesson script, place the cursor in the first block and use Run cell. Work down the file. Compare the console or Plots pane with the illustrated guide. For a local installation use the [course requirements](https://github.com/businessanalyticslab/mlpa/blob/main/requirements.txt). If a module cannot be found, check which Python interpreter your editor uses.
#
# ### Study plan
#
# | Session | Sections | Focus |
# |---|---|---|
# |1|01–06|Encode a table|
# |2|07–12|Compare distributions|
# |3|13–18|Fit and facet|
# |4|19–24|Audit and report|
#
# Finish each session by explaining one output to a classmate without showing the code. After the four sessions, use sections 25–30 to test assumptions and the final assignment to make your own recommendation. In a short class, complete one session and one experiment, then use the worked answers for revision.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 25–31 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v02-seaborn/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/v02-seaborn/lesson.py)
# ## 01 · A question for the dispatch team
#
# The outer delivery zone appears slower. Does the difference persist on dry days, in both periods and at similar distances? Seaborn maps columns in a table to visual properties. It can also perform statistical calculations before drawing. Always determine whether a displayed mark represents one journey or an estimate based on many.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(27)
n = 600
km = rng.uniform(1, 12, n).round(1)
rain = rng.binomial(1, 0.22, n)
zone = rng.choice(["Central", "Outer"], n)
later = np.arange(n) >= 450
minutes = np.round(
    9
    + 3 * km
    + 6 * rain
    + rng.normal(0, 3, n)
    + later * (zone == "Outer") * 11,
    1,
)
df = pd.DataFrame(
    dict(
        km=km,
        rain=rain,
        zone=zone,
        minutes=minutes,
        support=(minutes > 40).astype(int),
        batch=np.where(later, "New", "Old"),
    )
)
print(df.head().to_string(index=False))

# ### Read the code
#
# **`import`**  An import makes another module available in the running process. An alias such as np is just a shorter local name. Run the import cell after every restart. If the module is missing, install the package in the environment used by this notebook.
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`choice`**  Random draws come from a sequence or an integer range. A size tuple specifies the output shape. Replacement permits repeated positions, an essential feature in ordinary bootstrap resampling.
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`DataFrame`**  A dictionary of same-length columns builds one row per position. Check that values in corresponding positions actually describe the same event. A Series inside the dictionary can align by its own index, which is useful when keys are reliable.
#
# **`dict`**  Constructing a mapping from pairs keeps one value per key. A repeated key receives the later value. Preserve a list of events if earlier submissions have an independent audit purpose.
#
# **`astype`**  This conversion asks for a representation, not a cleaning strategy. A narrow integer type may discard fractional detail or overflow. Test both the range before conversion and a small round trip afterwards.
#
# **`where`**  With a condition and two alternatives, the result uses the first alternative at true positions and the second elsewhere. Both argument expressions can be evaluated before selection. Use a guarded numerical operation when an invalid division is possible.
#
# **`print`**  A print call displays each argument from left to right. A comma separates arguments in the call. Python normally puts a space between displayed values and a newline after the last one. To reuse a calculation, give its value a name before printing it.

# %%
import seaborn as sns

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="colorblind",
    rc={"figure.figsize": (7, 3.6), "figure.dpi": 95},
)
print(df.shape, df.dtypes)

# ### Read the code
#
# **`set_theme`**  Seaborn sets shared plotting defaults for the session. A later chart can inherit these choices even when written with Matplotlib. Use a local style context when you need only one exception.

# %%
print(
    df.groupby("zone")
    .minutes.agg(["size", "mean", "median", "max"])
    .round(2)
)

# ### Read the code
#
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# The simulated file has 600 journeys. Central has 296 rows and Outer has 304. The overall mean difference is a little over two minutes. The maximum separation is larger. Neither number describes how the two periods differ.
#
# **Check yourself.** Why start with a numerical table?
#
# **Reasoning.** A plotted average can hide unequal group sizes and long delays. The table also gives a reference for checking the scale and order of the eventual chart.
# ## 02 · Prepare a long table
#
# One row should describe one journey. Keep weather, zone and operating period in separate columns so you can map them to different aspects of the graphic. Convert coded categories into readable labels. A numeric rain flag might otherwise be treated like a continuous measurement.

# %%
df["weather"] = df.rain.map({0: "Dry", 1: "Rain"})
df["late"] = df.minutes.gt(40)
print(df[["zone", "weather", "batch", "late"]].head())

# ### Read the code
#
# **`map`**  A dictionary mapping replaces each known input with its associated output and typically yields a missing value for an absent key. List the unmapped source values before using the result as a grouping variable.

# %%
print(pd.crosstab(df.zone, df.weather))

# ### Read the code
#
# **`crosstab`**  With two categorical inputs the default cells contain counts. Normalising across rows changes each row into a conditional distribution. Confirm which axis supplies the population before interpreting a percentage.

# %%
print(df[["weather", "minutes", "zone", "batch"]].isna().sum())

# ### Read the code
#
# **`isna`**  This test produces a Boolean marker for each missing value. Ordinary equality against a missing value is unreliable. Combine the markers by row to count people affected and by column to locate the source of the problem.
#
# **`sum`**  Adding a collection is meaningful when its entries share a unit and refer to nonoverlapping contributions. For a table or array specify the direction if there is any ambiguity. For incomplete data inspect the missing-value policy.
# There are 114 rainy journeys and 486 dry journeys. The rain groups happen to be equally large across zones. A blank weather field could exclude an observation from a chart using that field even if its journey time was recorded.
#
# **Check yourself.** What would happen if one column held dry times and another rainy times?
#
# **Reasoning.** Melt the two measurement columns into a weather label and a duration column. Retain identifiers so each reshaped observation can be traced.
# ## 03 · Understand visual mappings
#
# The data argument supplies the table. The x and y arguments name measurements. hue assigns colour and style can assign marker shapes. Seaborn reads the named columns together so the marker reflects one source row. Use a fixed mapping across charts to keep meanings consistent.

# %%
palette = {"Dry": "#006b62", "Rain": "#b54b00"}
print(df.weather.value_counts())

# ### Read the code
#
# **`value_counts`**  A frequency table counts observed occurrences, normally in descending frequency order. Pass dropna=False to expose missing entries. With normalize=True the denominator depends on which records survived the selection.

# %%
print(df.groupby("weather").minutes.mean().round(1))

# ### Read the code
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.

# %%
sns.scatterplot(
    data=df,
    x="km",
    y="minutes",
    hue="weather",
    style="weather",
    palette=palette,
    alpha=0.62,
)
plt.show()

# ### Read the code
#
# **`scatterplot`**  The named fields are resolved against the supplied table. A categorical hue creates groups while a numeric hue can map to a continuous scale. Use a consistent dictionary for group colours across filtered datasets.
# Trips generally take longer at larger distances. Rainy observations often lie above dry observations at a similar distance. The colour and marker encode the same category, which aids accessibility. A busy cloud can still hide several overlapping points.
#
# **Check yourself.** Should you map all available columns at once?
#
# **Reasoning.** Begin with the comparison that answers the question. If several groups compete for attention, place one variable in separate panels and keep common axis limits.
# ## 04 · Choose a theme deliberately
#
# A theme supplies defaults for background, ticks, fonts and spacing. A plotting context scales elements for a reading situation. A style change can affect later Matplotlib charts in the same Python session. A context manager confines the change to one block.

# %%
print(sns.axes_style()["axes.grid"])


# %%
print(
    sns.plotting_context("paper")["font.size"],
    sns.plotting_context("talk")["font.size"],
)


# %%
with sns.axes_style("ticks"), sns.plotting_context("notebook"):
    sns.scatterplot(data=df.head(80), x="km", y="minutes", color="#354a91")
    sns.despine()
    plt.title("First 80 recorded journeys")
    plt.show()

# The first eighty rows belong to the older period. They are useful for learning the plotting interface but would misrepresent the later operating environment. A style demonstration must still label its population honestly.
#
# **Check yourself.** Why might a presentation context make a small chart worse?
#
# **Reasoning.** Larger type needs more room. Increase figure dimensions or reduce the number of labels alongside the context change.
# ## 05 · Histogram counts
#
# A histogram groups durations into intervals. The bar height depends on how many records landed in each bin. Choose an interval width with a business interpretation, such as five minutes of waiting. Check the count of late journeys separately when the promise falls exactly on a bin edge.

# %%
bins = np.arange(0, 71, 5)
print(np.histogram(df.minutes, bins=bins)[0])

# ### Read the code
#
# **`histogram`**  The numerical histogram returns counts and bin boundaries. There is one more boundary than count. Check that all observations lie inside the chosen range before using the returned total as the denominator.

# %%
print(df.late.sum(), df.minutes.eq(40).sum())


# %%
ax = sns.histplot(data=df, x="minutes", bins=bins, color="#354a91")
ax.axvline(40, color="#b54b00", ls="--")
ax.set(xlabel="Minutes", ylabel="Journeys")
plt.show()

# ### Read the code
#
# **`histplot`**  Specify common bins before comparing groups. With a probability statistic and separate normalisation, the heights in each group add to one. With density, it is area rather than the simple sum of heights that carries probability.
#
# **`axvline`**  The x position uses the measured horizontal scale. A vertical reference helps identify a deadline or a distribution centre. A line drawn through a bin cannot reveal how many observations lie on each side within that bin.
#
# **`set`**  A set keeps unique hashable members. Its iteration order is unsuitable for reconstructing arrival or priority. Use a sorted presentation when the report needs a stable display order.
# The vertical line marks the deadline. Only values strictly above forty breach it. A bin beginning at forty can also contain exactly on-time trips. Use the underlying comparison for an exact rate. A chart is useful for locating where evidence is concentrated.
#
# **Check yourself.** What does changing bin width do?
#
# **Reasoning.** Wide bins smooth out local differences and narrow bins can make random variation look like multiple peaks. Compare at least two choices before describing the shape.
# ## 06 · Compare unequal populations
#
# A count histogram naturally gives more visual weight to dry journeys because there are more of them. To compare distribution shapes, normalise separately within each weather group. State whether a height represents a fraction of the whole file or a fraction within a group.

# %%
table = pd.crosstab(df.weather, df.late)
print(table)


# %%
print(table.div(table.sum(axis=1), axis=0).round(3))


# %%
sns.histplot(
    data=df,
    x="minutes",
    bins=bins,
    hue="weather",
    stat="probability",
    common_norm=False,
    element="step",
    fill=False,
    palette=palette,
)
plt.show()

# The bar heights now sum to one separately for each weather category. The rainy sample receives equal visual standing despite fewer records. A step outline helps readers compare overlapping groups without hiding the smaller one behind an opaque bar.
#
# **Check yourself.** When should the groups keep their original sizes?
#
# **Reasoning.** Use counts for staffing the support desk, where the total number of affected orders matters. Use conditional fractions to compare risks.
# ## 07 · Kernel density estimation
#
# Imagine placing a small smooth bump over every observed time and adding the bumps. Kernel density estimation turns those contributions into a smooth curve. Its vertical height represents density, and area over an interval represents estimated probability. Bandwidth controls how broadly each point contributes.

# %%
print(df.minutes.agg(["min", "median", "max"]))


# %%
print(df.minutes.between(25, 35).mean())

# ### Read the code
#
# **`between`**  The result tests a range of values and includes both boundaries by default. Count observations at the endpoints before changing the inclusion rule. A narrow range can select a surprising number of exact ties in rounded data.

# %%
fig, ax = plt.subplots()
for scale in [0.5, 1, 2]:
    sns.kdeplot(
        data=df,
        x="minutes",
        bw_adjust=scale,
        cut=0,
        label=f"Bandwidth × {scale}",
        ax=ax,
    )
ax.legend()
plt.show()

# ### Read the code
#
# **`subplots`**  This constructor returns the whole Figure and either a single Axes or an array of panels. Use the Figure for export and shared layout, then address each panel by its reference. The shape of the returned axes depends on the grid.
#
# **`kdeplot`**  The estimated curve depends on bandwidth. Smaller bandwidth can follow sampling noise, while excessive smoothing can erase subgroups. Compare the underlying observations and disclose the smoothing parameter before discussing multiple peaks.
#
# **`legend`**  Labels identify plotted artists. Keep the order and styling consistent with the reader’s task. Place a legend outside a dense area when it covers evidence, or label a small number of series directly.
# The same observations can produce noticeably different peaks. A small bandwidth follows local variation. A large bandwidth can merge distinct groups. Setting cut to zero limits displayed extension beyond the sample bounds but does not correct boundary bias.
#
# **Check yourself.** Would a density curve suit the binary rain flag?
#
# **Reasoning.** Two categories are better represented by counts or rates. Smoothing between zero and one would suggest unobserved intermediate weather codes.
# ## 08 · Read a cumulative curve
#
# An empirical cumulative distribution function rises by one observation’s share at each recorded time. At a given x coordinate the height is the fraction completed by then. No bin width or smoothing parameter is required. This matches the service promise directly.

# %%
deadlines = [30, 40, 50]
print([(t, round(df.minutes.le(t).mean(), 3)) for t in deadlines])


# %%
print(df.minutes.le(40).groupby(df.weather).mean())


# %%
ax = sns.ecdfplot(data=df, x="minutes", hue="weather", palette=palette)
ax.axvline(40, color="black", ls="--")
ax.set(ylabel="Share completed by this minute")
plt.show()

# ### Read the code
#
# **`ecdfplot`**  The vertical coordinate is the observed share at or below a measurement. Distinct repeated values create larger jumps. Unlike a smoothed estimate this display requires no choice of bins or bandwidth.
# At forty minutes the higher curve represents a larger on-time share. Horizontally, the crossing of the halfway level locates a sample median convention. A curve farther right at a fixed fraction means customers wait longer for that level of completion.
#
# **Check yourself.** How would you display the late share instead?
#
# **Reasoning.** Use complementary=True in ecdfplot or compute one minus the share completed by the deadline. Check how ties at the threshold are handled.
# ## 09 · Compare categories with counts
#
# A count plot counts records in combinations of categorical variables. It requires one row per event. A pre-aggregated table with one row for each group would yield one count per group even if the totals column were large. Decide which kind of table you hold.

# %%
print(df.batch.value_counts())


# %%
print(df.groupby(["batch", "weather"]).size())

# ### Read the code
#
# **`size`**  A grouped size counts records including those with missing measurements. A grouped column count can be smaller because it counts present values only. Exposing both helps a reviewer see the denominator behind an average.

# %%
sns.countplot(
    data=df, x="batch", order=["Old", "New"], hue="weather", palette=palette
)
plt.show()

# The newer period contains 150 journeys and the older period 450. A smaller number of late cases in a shorter period would not by itself indicate improvement. Explicit category order preserves the operating sequence.
#
# **Check yourself.** How would you plot totals already calculated in a table?
#
# **Reasoning.** Use a bar plot with the total column mapped to y. Verify that each plotted combination has one row or explicitly choose the aggregation.
# ## 10 · Box plots by subgroup
#
# A box plot compares location, spread and unusual observations in one display. A smaller box means a narrower middle half. Whiskers and separate points depend on the chosen rule. Compare quartiles with a numerical group summary before deciding that two boxes tell the full story.

# %%
print(
    df.groupby(["zone", "batch"])
    .minutes.quantile([0.25, 0.5, 0.75])
    .unstack()
    .round(1)
)

# ### Read the code
#
# **`quantile`**  The probability argument is a fraction between zero and one. With linear interpolation the result can lie between observations. Keep the chosen interpolation method consistent across groups and report how many measurements support the estimate.

# %%
print(df.groupby(["zone", "batch"]).size())


# %%
sns.boxplot(
    data=df,
    x="zone",
    y="minutes",
    hue="batch",
    hue_order=["Old", "New"],
    palette=["#9daec5", "#006b62"],
)
plt.axhline(40, color="black", ls="--")
plt.show()

# ### Read the code
#
# **`boxplot`**  A box describes the quartiles and median. Default whiskers usually end at observations within the interquartile fences. Points beyond the whiskers can be genuine measurements. Hiding flier marks changes the display, not the source.
#
# **`axhline`**  The y coordinate uses the plotted quantity while the default endpoints stretch across the axes. A constant service promise belongs here. State the comparison direction and whether equality satisfies the rule.
# Outer journeys in the new period sit higher than their earlier counterparts. The change looks different in Central. The plot gives each box similar width regardless of sample size, so print counts alongside it. Investigate whether the distance mix also changed.
#
# **Check yourself.** What can overlap between boxes establish?
#
# **Reasoning.** Only that their middle ranges share some observed scale. It cannot establish equality of population means or absence of an operationally important difference.
# ## 11 · Violin plots and shape
#
# A violin mirrors an estimated density around the centre of a category. Width indicates where observations concentrate. Choose a common interpretation for widths and show quartiles or individual points. Smooth outlines can make a small sample appear much more precise than it is.

# %%
print(df.groupby("weather").minutes.agg(["size", "median", "std"]).round(1))


# %%
print(df.groupby("weather").minutes.quantile(0.9))


# %%
sns.violinplot(
    data=df,
    x="weather",
    y="minutes",
    hue="weather",
    palette=palette,
    legend=False,
    inner="quart",
    cut=0,
    density_norm="width",
)
plt.show()

# ### Read the code
#
# **`violinplot`**  A mirrored density describes how observations concentrate across a measurement scale. The width normalisation determines whether sizes can be compared across groups. Include counts or individual data when small groups might look misleadingly smooth.
# Each violin reaches the same maximum width under width normalisation. A broader area around a particular duration describes relative concentration within that group. It cannot be read as the number of rainy versus dry deliveries.
#
# **Check yourself.** Why keep cut at zero here?
#
# **Reasoning.** A smoothed tail might otherwise extend into impossible negative travel times. The boundary of an estimate is a modelling choice worth disclosing.
# ## 12 · Show individual observations
#
# A strip plot offsets marks horizontally so repeated values remain visible. A swarm plot instead moves points to reduce overlap. A swarm is more computationally expensive and can struggle to fit many observations into a narrow panel. Reserve it for a manageable number of cases.

# %%
recent = df[df.batch.eq("New")]
print(recent.shape)


# %%
storm = recent[recent.rain.eq(1)]
print(storm.zone.value_counts())


# %%
np.random.seed(8)
fig, axes = plt.subplots(
    1, 2, figsize=(8, 3.5), sharey=True, layout="constrained"
)
sns.stripplot(data=storm, x="zone", y="minutes", jitter=0.17, ax=axes[0])
sns.swarmplot(data=storm, x="zone", y="minutes", size=4, ax=axes[1])
axes[0].set_title("Jitter")
axes[1].set_title("Swarm")
plt.show()

# ### Read the code
#
# **`swarmplot`**  The algorithm adjusts positions along the category direction to reduce overlap. The numeric measurement coordinate stays meaningful. If a warning says markers cannot fit, reduce marker size or use another display.
# Both panels use the same 37 recent rainy trips. The horizontal offsets within a category carry no distance information. The heights remain the observed times. The plots expose how little evidence lies behind a summary of a small subgroup.
#
# **Check yourself.** Why set a random seed for jitter?
#
# **Reasoning.** It keeps the small horizontal offsets reproducible during this comparison. The measured journey durations remain unchanged.
# ## 13 · Bar plots estimate a statistic
#
# A bar plot with repeated measurements at each category normally estimates a mean. It does not count those rows. A Boolean outcome coded as zero and one has a mean equal to the fraction of ones. Multiply by one hundred to make the unit explicit.

# %%
df["late_pct"] = 100 * df.late.astype(int)
print(df.late_pct.mean())


# %%
print(df.groupby(["zone", "batch"]).late_pct.mean().round(1))


# %%
ax = sns.barplot(
    data=df,
    x="zone",
    y="late_pct",
    hue="batch",
    hue_order=["Old", "New"],
    estimator="mean",
    errorbar=None,
)
ax.set(ylim=(0, 100), ylabel="Late journeys (%)")
plt.show()

# ### Read the code
#
# **`barplot`**  An axes-level Seaborn bar chart can compute an estimator over repeated rows. For one mean per category, print the grouped sample counts as well. Confirm whether any intervals represent uncertainty or raw variation.
# Each height measures the share late among the journeys in that exact combination. No interval is displayed. Without counts the precision of those shares is unclear. A chart showing only averages should direct readers to the supporting sample sizes.
#
# **Check yourself.** What would a countplot of late status show?
#
# **Reasoning.** It would count on-time and late records. A group twice as large might contribute more late journeys even with a lower underlying late rate.
# ## 14 · Estimate uncertainty with points
#
# A point plot can show a group estimate and an uncertainty interval without using bar length. Specify the estimator and meaning of the interval. Here a bootstrap resamples records within groups. Repeated records for the same rider would require a sampling plan reflecting that dependence.

# %%
print(df.groupby(["batch", "zone"]).minutes.mean().round(2))


# %%
print(df.groupby(["batch", "zone"]).minutes.sem().round(2))


# %%
sns.pointplot(
    data=df,
    x="batch",
    order=["Old", "New"],
    y="minutes",
    hue="zone",
    errorbar=("ci", 95),
    n_boot=1000,
    seed=42,
    dodge=0.1,
    capsize=0.12,
)
plt.ylabel("Mean minutes with 95% bootstrap intervals")
plt.show()

# ### Read the code
#
# **`pointplot`**  A point can represent a mean or another explicitly selected estimator. The connecting line helps compare a series of categories but does not imply repeated observations on the same individual. Explain the resampling unit.
# The connecting segments show changes in group estimates. They do not trace the same rider twice. Standard errors quantify uncertainty in means under independent observations. Standard deviations would describe variation among individual trips instead.
#
# **Check yourself.** Can the two separate intervals test the difference directly?
#
# **Reasoning.** Estimate the difference itself and construct its interval under the correct design. Simple overlap of separate intervals is an unreliable substitute.
# ## 15 · Lines and aggregation
#
# When x values repeat, a line plot normally summarises y at each x. This can be helpful when a distance band contains several journeys. Define the grouping intentionally. Rounding distance creates a band centred around a number and can hide differences within that band.

# %%
df["band"] = df.km.round().astype(int)
print(df.groupby("band").size())


# %%
print(
    df.groupby(["band", "weather"]).minutes.mean().unstack().head().round(2)
)


# %%
sns.lineplot(
    data=df,
    x="band",
    y="minutes",
    hue="weather",
    palette=palette,
    marker="o",
    errorbar=None,
)
plt.xlabel("Distance rounded to nearest km")
plt.show()

# ### Read the code
#
# **`lineplot`**  Repeated observations can be aggregated at each x position. When the intention is to display individual trajectories, use an entity column and disable automatic estimation. Inspect the points feeding a suspicious summary.
# The lines connect band means. Each marker can represent a different number of records. A sudden peak in a sparse weather band could be due to one trip. Review the count before treating it as a systematic change in route speed.
#
# **Check yourself.** How would you show individual journeys?
#
# **Reasoning.** A scatter plot has one point per row. For repeated measurements along separate routes use a route identifier as units and set estimator=None when the source provides a genuine ordered sequence.
# ## 16 · Fit a descriptive line
#
# A regression plot overlays a fitted relationship on observed pairs. It asks what value a straight line would predict at a given distance. It can reveal a broad trend without establishing that distance is the only driver. Use an explicit numerical fit when quoting the slope.

# %%
slope, intercept = np.polyfit(df.km, df.minutes, 1)
print(round(slope, 2), round(intercept, 2))


# %%
print(round(intercept + 5 * slope, 2), df.km.min(), df.km.max())

# ### Read the code
#
# **`min`**  For several inputs this returns the smallest. For an iterable it can also choose the element with the smallest value of a supplied key function. That distinction lets you retrieve a decision such as production quantity rather than its cost.
#
# **`max`**  When applied to a sequence this retrieves its largest element under the chosen ordering. Matched maxima can be important even though one result is returned. Check for a tie before assigning a single winner.

# %%
sns.regplot(
    data=df,
    x="km",
    y="minutes",
    scatter_kws={"alpha": 0.24, "s": 15},
    line_kws={"color": "#b54b00"},
    ci=95,
    seed=7,
)
plt.show()

# ### Read the code
#
# **`regplot`**  The fitted curve comes from a statistical model. An uncertainty band around an estimated mean is different from an interval for a new observation. Inspect the residuals, data range and sample design before using the line.
# The intercept is an extrapolated zero-distance value because the shortest trip exceeds one kilometre. The confidence band describes uncertainty in the estimated mean relationship. Individual journeys can easily fall outside it. Their spread needs its own assessment.
#
# **Check yourself.** Why avoid using the fitted line to promise a delivery at 25 km?
#
# **Reasoning.** The training range stops at twelve kilometres. Route conditions outside it may differ substantially.
# ## 17 · Inspect residuals
#
# Subtract the fitted time from the observed time. Positive residuals indicate underestimation. A well-calibrated overall mean can mask an entire zone where journeys regularly take longer than predicted. Evaluate the same line across operational subgroups.

# %%
df["residual"] = df.minutes - (intercept + slope * df.km)
print(df.residual.mean().round(6))


# %%
print(df.groupby(["zone", "batch"]).residual.mean().round(2))


# %%
sns.scatterplot(
    data=df, x="km", y="residual", hue="batch", style="zone", alpha=0.48
)
plt.axhline(0, color="black", ls="--")
plt.ylabel("Actual minus fitted minutes")
plt.show()

# The near-zero overall average is expected from a least-squares fit with an intercept. Look for clusters above zero, changing spread or curvature. This fit used all records. Later prediction lessons reserve unseen cases for evaluation.
#
# **Check yourself.** Would sns.residplot on each subset reproduce these residuals?
#
# **Reasoning.** A separate fit can absorb the group shift. Keep one fitted reference when the goal is to compare how that reference performs across subsets.
# ## 18 · Facet for a fair view
#
# A figure-level function creates a grid and manages its own axes. relplot can repeat the same mapping by row and column while keeping a common visual scale. Compare the same distance range across panels. Sparse panels warrant more cautious language.

# %%
print(df.groupby(["batch", "zone", "weather"]).size().unstack())


# %%
print(df.groupby(["batch", "zone"]).km.mean().round(2))


# %%
g = sns.relplot(
    data=df,
    x="km",
    y="minutes",
    row="batch",
    row_order=["Old", "New"],
    col="zone",
    hue="weather",
    palette=palette,
    height=2.5,
    aspect=1.25,
    alpha=0.6,
)
g.set_axis_labels("Distance (km)", "Minutes")
g.set_titles("{row_name} · {col_name}")
plt.show()

# ### Read the code
#
# **`relplot`**  The figure-level interface creates a grid. Map columns to row and col to split the observations into comparable panels. Use an axes-level plotting function when a panel must fit a pre-existing Matplotlib figure.
# The four panels preserve the original journey points. A vertical shift at comparable distances becomes easier to see than in a single cloud. A common scale prevents a small within-panel range from appearing as large as a broader one.
#
# **Check yourself.** Can you supply an existing ax to relplot?
#
# **Reasoning.** Choose the axes-level scatterplot when drawing inside a pre-existing layout. The figure-level function is responsible for creating its own grid.
# ## 19 · Joint and marginal distributions
#
# A joint plot combines a central relationship with separate views of each variable along its margins. The marginal plots answer how frequently distances and times occur regardless of their pairing. The centre shows which combinations occur. Binned hexagons help with dense regions.

# %%
print(df[["km", "minutes"]].quantile([0.1, 0.5, 0.9]))


# %%
print(df[["km", "minutes"]].corr().round(2))

# ### Read the code
#
# **`corr`**  Pairwise correlation can use different subsets when some fields have missing values. Inspect paired counts before comparing coefficients. A mechanically derived variable can appear strongly associated with its inputs without offering new evidence.

# %%
g = sns.jointplot(
    data=df,
    x="km",
    y="minutes",
    kind="hex",
    height=5,
    color="#006b62",
    joint_kws={"gridsize": 18},
)
g.set_axis_labels("Distance (km)", "Duration (minutes)")
plt.show()

# A darker cell represents more observations in that region with the chosen mapping. Changing the grid size can change the apparent clusters. The marginal views help reveal whether a dense patch is mainly due to many trips of the same length.
#
# **Check yourself.** What do the margins lose?
#
# **Reasoning.** They cannot show which delivery duration belonged to which distance. Shuffling the y values leaves the marginal distributions unchanged and breaks the pairing.
# ## 20 · Pair plots as screening tools
#
# A pair plot places one variable along each row and column. The diagonal describes each variable alone. Off-diagonal panels compare pairs. Restrict the selection to interpretable measurements. Repeating every possible field can bury the useful comparison and increase rendering time quadratically.

# %%
small = df.sample(180, random_state=11)
print(small.batch.value_counts())


# %%
print(small[["km", "minutes", "residual"]].corr().round(2))


# %%
g = sns.pairplot(
    small,
    vars=["km", "minutes", "residual"],
    hue="batch",
    corner=True,
    diag_kind="hist",
    height=2.1,
    plot_kws={"s": 16, "alpha": 0.65},
)
plt.show()

# ### Read the code
#
# **`pairplot`**  Each off-diagonal panel pairs two variables from corresponding records. Diagonal panels describe a single variable. The number of panels grows quickly with the number of features, so use a deliberate shortlist.
# Read a lower panel using the bottom label for x and the left label for y. Residuals were calculated from the other two measurements, so some associations are mathematical consequences of their construction. Report statistics on the appropriate full population.
#
# **Check yourself.** Why exclude the support flag from a predictor screening chart?
#
# **Reasoning.** In this simulation it records the outcome after the promised time. It would reveal the answer when predicting whether the delivery will be late.
# ## 21 · Heatmaps for a rate table
#
# A heatmap turns a rectangular table into colour. For probabilities use known endpoints and annotate values when space allows. Use a separate matrix of counts to reveal thin cells. The order of its rows and columns must match the rate matrix exactly.

# %%
rate = df.pivot_table(
    index="zone",
    columns=["batch", "weather"],
    values="late_pct",
    aggfunc="mean",
)
print(rate.round(1))

# ### Read the code
#
# **`pivot_table`**  Group records along two or more dimensions and explicitly choose the statistic. An automatic mean can be misleading for order volumes. Show the matching count matrix for estimates based on very different sample sizes.

# %%
n = (
    df.groupby(["zone", "batch", "weather"])
    .size()
    .unstack(["batch", "weather"])
)
print(n)


# %%
sns.heatmap(
    rate,
    annot=True,
    fmt=".1f",
    vmin=0,
    vmax=100,
    cmap="YlGnBu",
    linewidths=1,
    cbar_kws={"label": "Late (%)"},
)
plt.xlabel("Period and weather")
plt.tight_layout()
plt.show()

# ### Read the code
#
# **`heatmap`**  Rows and columns in the supplied table determine the geometry. A colour bar supplies the value scale. When a second table supplies annotations, match its row and column order before drawing.
# The same shade has the same meaning everywhere. Compare the number of journeys supporting the darkest cell with those supporting the lighter cells. A missing combination would deserve a visible blank or explicit annotation instead of a zero rate.
#
# **Check yourself.** Why should a difference table use another palette?
#
# **Reasoning.** Differences can be negative and positive. Centre a diverging scale at zero and use symmetric bounds to show equal magnitudes equally strongly.
# ## 22 · Manage category order and missing groups
#
# Plot order influences how people read a result. Alphabetical order can put the new period first. A filtered extract might omit a category entirely. Establish categories before drawing and distinguish unobserved groups from measured rates of zero.

# %%
order = ["Old", "New"]
subset = df[df.zone.eq("Outer") & df.weather.eq("Rain")]
print(subset.groupby("batch").size().reindex(order))

# ### Read the code
#
# **`reindex`**  This operation requests an exact sequence of labels. Missing labels introduce missing entries unless another value is specified. Use the result to distinguish an absent category from an observed group whose mean or sum happens to be zero.

# %%
print(subset.groupby("batch").minutes.mean().reindex(order + ["Pilot"]))


# %%
sns.stripplot(
    data=subset,
    x="batch",
    y="minutes",
    order=order + ["Pilot"],
    color="#354a91",
)
plt.title("Outer zone in rain · pilot has no observations")
plt.show()

# The blank pilot position prevents an invented point at zero. A shared category order also keeps marker positions comparable across several reports. Explain whether the missing category represents a failed collection, a future period or a genuinely inapplicable case.
#
# **Check yourself.** What would a mean of zero imply?
#
# **Reasoning.** It would assert that measured trips took no time. No pilot trips have been observed, so that claim would be unsupported.
# ## 23 · Transfer to a second case
#
# A two-outlet café records fast orders and total orders for pickup and dine-in. Each row now describes a group instead of an individual order. Compute the rate before plotting. Check exactly one value exists for every outlet-channel pair before suppressing error bars.

# %%
service = pd.DataFrame(
    {
        "outlet": ["East", "East", "West", "West"],
        "channel": ["Pickup", "Dine-in"] * 2,
        "total": [20, 80, 80, 20],
        "fast": [19, 48, 72, 10],
    }
)
service["pct"] = 100 * service.fast / service.total
print(service)


# %%
assert not service.duplicated(["outlet", "channel"]).any()
print(service.groupby("outlet")[["total", "fast"]].sum())

# ### Read the code
#
# **`assert`**  An assertion states a condition that should hold if the calculation is correct. A false condition stops the example and points to the failed assumption. Test a known answer independently of the formula and retain explicit checks for invalid user input.
#
# **`duplicated`**  By default the first occurrence is retained as the reference. With keep=False all rows belonging to a duplicate group are marked. Supply a subset of fields for a key check and compare the remaining fields for potential conflicts.
#
# **`any`**  An existential check asks whether at least one condition is true. Applied across columns of an error table, it can flag an entire record when any field fails. An empty collection yields false.

# %%
sns.barplot(data=service, x="channel", y="pct", hue="outlet", errorbar=None)
plt.ylim(0, 100)
plt.ylabel("Fast orders (%)")
plt.show()

# East leads within each channel. West has more fast orders overall because most West orders use pickup. The row-level averages assign the two channels equal weight, unlike totals across actual orders. The table design changed the meaning of each plotted bar.
#
# **Check yourself.** What would countplot have shown here?
#
# **Reasoning.** Two rows per outlet. That statistic would measure how many channel summaries were supplied, rather than how many customers were served.
# ## 24 · Publish the evidence
#
# Build a compact figure for the dispatch meeting. Show the distribution of excess minutes for each period beside the late-order proportion. Keep grouping and period order identical. Save the finished Matplotlib Figure even when the marks were created with Seaborn.

# %%
from io import BytesIO

print(df.groupby(["zone", "batch"]).late_pct.agg(["size", "mean"]).round(1))


# %%
print(df.groupby(["zone", "batch"]).residual.median().round(1))

# ### Read the code
#
# **`median`**  Sort the measurements first. For an odd count the middle observation determines the result. For an even count average the central pair. The median can resist an extreme value while still changing when many observations move together.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
sns.boxplot(
    data=df, x="zone", y="residual", hue="batch", hue_order=order, ax=axes[0]
)
axes[0].axhline(0, color="black", ls="--")
axes[0].set_ylabel("Extra minutes vs fitted line")
sns.barplot(
    data=df,
    x="zone",
    y="late_pct",
    hue="batch",
    hue_order=order,
    errorbar=None,
    ax=axes[1],
)
axes[1].set(ylim=(0, 100), ylabel="Late journeys (%)")
fig.suptitle("Investigate the change in Outer journeys")
buffer = BytesIO()
fig.savefig(buffer, format="png", dpi=150)
plt.show()

# ### Read the code
#
# **`savefig`**  Give the file a format appropriate to the delivery channel. Save through a retained Figure reference and inspect the exported result. A tight crop may change the final pixel dimensions compared with the original drawing canvas.
# An operational reader can see a shift relative to distance and a change in the service measure. Neither establishes the cause. Ask for road conditions, staffing and route mix. The saved bytes can be written to a new report file after checking the labels.
#
# **Check yourself.** Which comparison should guide a follow-up?
#
# **Reasoning.** Examine comparable distance and weather conditions within the outer zone across both periods, report group sizes and collect an independent follow-up sample.
# ## 25 · Choose a duration interval
#
# Before selecting histogram bins, investigate the share of dry and rainy trips falling between twenty minutes and a moving upper boundary. Use the same endpoints for both groups and divide by each group’s own size. This isolates the effect of the interval definition.
#
# ### How to run the six experiments
#
# Start with the question and make a prediction on paper. In the reader, drag the slider to test it. For a keyboard alternative, focus the slider and press an arrow key. The Python version gives you the full calculation and the data behind the picture.
#
# Each block defines a small calculator called compare. The number in its name identifies the experiment. The input x stands for one proposed setting. The two expressions after return give the two results for that setting, in the same order as the table headings. Try calling the function with one number before reading the diagram.
#
# The supplied plotting code repeats this calculation over a list of settings. The range ends just before its upper bound. Zip gathers the first answers into one series and the second answers into another. The vertical dotted line marks the starting choice. Use the three printed rows to check the low, starting and high settings. The table below includes nearby points so you can spot a sudden change.
#
# **Predict first.** Set upper edge in minutes to 35. Estimate dry share (%) and rain share (%) before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_1(x):
    return (
        100 * df.loc[df.rain == 0, "minutes"].between(20, x).mean(),
        100 * df.loc[df.rain == 1, "minutes"].between(20, x).mean(),
    )


settings = list(range(20, 66, 1))
results = [compare_1(v) for v in settings]
first_series, second_series = zip(*results)
for v in [20, 35, 65]:
    amount_a, amount_b = compare_1(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Dry share (%)", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Rain share (%)",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(35, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Upper edge in minutes", title="Choose a duration interval")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Upper edge in minutes | Dry share (%) | Rain share (%) |
# |---:|---:|---:|
# | 20 | 0.6173 | 0 |
# | 34 | 39.3004 | 31.5789 |
# | 35 | 42.3868 | 34.2105 |
# | 36 | 46.2963 | 35.0877 |
# | 43 | 66.2551 | 64.0351 |
# | 65 | 80.6584 | 98.2456 |
#
# Between settings 34 and 36, **dry share (%)** changes by +6.996 and **rain share (%)** by +3.509.
#
# These are cumulative shares starting at twenty. They need not reach one hundred because earlier journeys have been excluded. Compare them to an ECDF that starts at the smallest observation. Explicit endpoints keep a visual comparison tied to a well-defined group of customers.
#
# **Check yourself.** Why not divide both counts by 600?
#
# **Reasoning.** That would describe contributions to the entire operation. The question here asks about duration within each type of weather. Those denominators are 486 and 114.
# ## 26 · Investigate an empirical distribution
#
# A service desk wants the probability that a delivery is complete by an announced minute. Select a deadline and calculate each empirical cumulative proportion directly. This is the numerical reading you should obtain from a vertical slice through the corresponding Seaborn ECDF.
#
# **Predict first.** Set announced minute to 40. Estimate dry complete (%) and rain complete (%) before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_2(x):
    return (
        100 * df.loc[df.rain == 0, "minutes"].le(x).mean(),
        100 * df.loc[df.rain == 1, "minutes"].le(x).mean(),
    )


settings = list(range(10, 66, 1))
results = [compare_2(v) for v in settings]
first_series, second_series = zip(*results)
for v in [10, 40, 65]:
    amount_a, amount_b = compare_2(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Dry complete (%)", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Rain complete (%)",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(40, color="#a24a11", lw=1, ls=":")
ax.set(
    xlabel="Announced minute", title="Investigate an empirical distribution"
)
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Announced minute | Dry complete (%) | Rain complete (%) |
# |---:|---:|---:|
# | 10 | 1.2346 | 0 |
# | 38 | 70.9877 | 42.1053 |
# | 39 | 74.8971 | 45.614 |
# | 40 | 77.7778 | 50 |
# | 41 | 80.6584 | 56.1404 |
# | 65 | 100 | 100 |
#
# Between settings 39 and 41, **dry complete (%)** changes by +5.761 and **rain complete (%)** by +10.526.
#
# The curves increase in steps as additional journeys qualify. The rainy group has fewer observations so an individual trip causes a larger step. Read across to a fixed completion percentage when the practical question is how much time to promise.
#
# **Check yourself.** When could the weather comparison be misleading?
#
# **Reasoning.** Rainy trips may contain more long routes or a larger share of recent outer-zone routes. Facet by those factors and review the smaller sample sizes.
# ## 27 · Monitor a conditional average
#
# Compare mean durations for the two periods using only journeys within an expanding service radius. A distance filter changes the population over which the statistic is estimated. Include both near and distant trips as the radius grows. A stable chart needs enough observations at its smallest radius.
#
# **Predict first.** Set maximum distance (km) to 6. Estimate old mean (min) and new mean (min) before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_3(x):
    return (
        df.loc[(df.batch == "Old") & (df.km <= x), "minutes"].mean(),
        df.loc[(df.batch == "New") & (df.km <= x), "minutes"].mean(),
    )


settings = list(range(2, 13, 1))
results = [compare_3(v) for v in settings]
first_series, second_series = zip(*results)
for v in [2, 6, 12]:
    amount_a, amount_b = compare_3(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Old mean (min)", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="New mean (min)",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(6, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Maximum distance (km)", title="Monitor a conditional average")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Maximum distance (km) | Old mean (min) | New mean (min) |
# |---:|---:|---:|
# | 2 | 14.2907 | 20.3353 |
# | 5 | 19.1139 | 24.4235 |
# | 6 | 20.6627 | 26.2437 |
# | 7 | 22.0479 | 28.2842 |
# | 12 | 30.5069 | 37.4627 |
#
# Between settings 5 and 7, **old mean (min)** changes by +2.934 and **new mean (min)** by +3.861.
#
# A point at six kilometres includes all trips from the shortest observed route through six. A band mean near six would ask a different question. Adjacent points reuse many of the same observations, so they cannot be treated as independent evidence.
#
# **Check yourself.** Which graphic would support a claim about exactly six kilometres?
#
# **Reasoning.** Inspect trips within a narrow preselected band around six and report the count. A fitted conditional mean would require explicit modelling assumptions.
# ## 28 · Explore tail sensitivity
#
# The service promise concerns the slow end. Compare recent Outer and Central trips at progressively higher percentiles. The sample contains 84 recent Outer journeys and 66 recent Central journeys. A high percentile can depend on only a handful of observations.
#
# **Predict first.** Set percentile to 90. Estimate outer minutes and central minutes before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_4(x):
    return recent.loc[recent.zone == "Outer", "minutes"].quantile(
        x / 100
    ), recent.loc[recent.zone == "Central", "minutes"].quantile(x / 100)


settings = list(range(50, 101, 1))
results = [compare_4(v) for v in settings]
first_series, second_series = zip(*results)
for v in [50, 90, 100]:
    amount_a, amount_b = compare_4(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Outer minutes", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Central minutes",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(90, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Percentile", title="Explore tail sensitivity")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Percentile | Outer minutes | Central minutes |
# |---:|---:|---:|
# | 50 | 44.05 | 30.2 |
# | 75 | 50.7 | 41.25 |
# | 89 | 53.683 | 44.97 |
# | 90 | 54.5 | 45.3 |
# | 91 | 54.906 | 45.735 |
# | 100 | 63.9 | 50.2 |
#
# Between settings 89 and 91, **outer minutes** changes by +1.223 and **central minutes** by +0.765.
#
# The median and maximum mark the ends of this comparison. At the upper boundary the graphic describes a single record in each group. A violin shape cannot replace the actual observations when explaining a severe delay to a supervisor.
#
# **Check yourself.** How should a team investigate the upper tail?
#
# **Reasoning.** List the longest trips with operational context, check source times and examine whether failures cluster by weather and distance. Preserve genuine extremes in the base report.
# ## 29 · Account for the period mix
#
# Compare the two zones under a shared proportion of recent journeys. Use each observed zone-period average as a fixed rate and change only its weight. The resulting curves are arithmetic scenarios. Intermediate points do not represent additional periods of observed deliveries.
#
# **Predict first.** Set share recent (%) to 25. Estimate central mean and outer mean before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_5(x):
    return np.average(
        [
            df.loc[
                (df.zone == "Central") & (df.batch == v), "minutes"
            ].mean()
            for v in ["Old", "New"]
        ],
        weights=[100 - x, x],
    ), np.average(
        [
            df.loc[(df.zone == "Outer") & (df.batch == v), "minutes"].mean()
            for v in ["Old", "New"]
        ],
        weights=[100 - x, x],
    )


settings = list(range(0, 101, 5))
results = [compare_5(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 25, 100]:
    amount_a, amount_b = compare_5(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Central mean", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Outer mean",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(25, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Share recent (%)", title="Account for the period mix")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Share recent (%) | Central mean | Outer mean |
# |---:|---:|---:|
# | 0 | 31.233 | 29.7477 |
# | 20 | 31.1676 | 32.321 |
# | 25 | 31.1513 | 32.9644 |
# | 30 | 31.1349 | 33.6077 |
# | 50 | 31.0696 | 36.181 |
# | 100 | 30.9061 | 42.6143 |
#
# Between settings 20 and 30, **central mean** changes by -0.033 and **outer mean** by +1.287.
#
# One changing mixture can affect the displayed gap even with fixed performance within every group. The line endpoints correspond to conditional estimates. Before applying this to future work, investigate whether a historical regime is actually expected to recur.
#
# **Check yourself.** Is this adjustment sufficient to establish a roadworks effect?
#
# **Reasoning.** No. It does not standardise distance, weather or unobserved scheduling. The exercise isolates one compositional influence on a descriptive statistic.
# ## 30 · Inspect the regression error
#
# Compare the share of journeys whose observed time exceeds the fitted line by more than a chosen number of minutes. Compute the two weather groups separately. Keep the line fixed so that refitting within each subgroup cannot absorb the delay under investigation.
#
# **Predict first.** Set minutes over fitted value to 5. Estimate dry trips (%) and rainy trips (%) before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_6(x):
    return (
        100 * df.loc[df.rain == 0, "residual"].gt(x).mean(),
        100 * df.loc[df.rain == 1, "residual"].gt(x).mean(),
    )


settings = list(range(0, 21, 1))
results = [compare_6(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 5, 20]:
    amount_a, amount_b = compare_6(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Dry trips (%)", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Rainy trips (%)",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(5, color="#a24a11", lw=1, ls=":")
ax.set(
    xlabel="Minutes over fitted value", title="Inspect the regression error"
)
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Minutes over fitted value | Dry trips (%) | Rainy trips (%) |
# |---:|---:|---:|
# | 0 | 29.4239 | 90.3509 |
# | 4 | 12.963 | 50.8772 |
# | 5 | 11.5226 | 42.9825 |
# | 6 | 10.2881 | 35.9649 |
# | 10 | 4.321 | 18.4211 |
# | 20 | 0 | 0.8772 |
#
# Between settings 4 and 6, **dry trips (%)** changes by -2.675 and **rainy trips (%)** by -14.912.
#
# A value above five indicates a journey more than five minutes slower than its fitted reference. A negative residual indicates an overestimate. This diagnostic was computed on the data used to fit the line, so a fresh evaluation sample is required for a performance claim.
#
# **Check yourself.** How would an absolute-error plot differ?
#
# **Reasoning.** It would also count journeys much faster than predicted. Choose a one-sided measure for broken promises and an absolute measure for general estimation accuracy.
# ## 31 · Independent assignment
#
# Examine recent trips at distances between four and eight kilometres. Show a count table, the median duration and individual points by weather and zone. Explain why a smooth density might be inappropriate in a small subgroup.
#
# Include your code, a small evidence table and a two-sentence decision. State the assumption that would most change your answer.
#
# **Discussion.** Which chart would help check a precise forty-minute service promise?
# ### Worked solution

# %%
part = df.loc[(df.batch == "New") & df.km.between(4, 8)]
print(part.groupby(["zone", "weather"]).minutes.agg(["size", "median"]))
sns.stripplot(
    data=part,
    x="zone",
    y="minutes",
    hue="weather",
    dodge=True,
    palette={"Dry": "#006b62", "Rain": "#b54b00"},
)
plt.axhline(40, ls="--", color="black")
plt.ylabel("Journey minutes")
plt.show()

# The table establishes the available support for each group. The points preserve outlying journeys. A smooth estimate in a tiny weather cell could make one unusually long trip look like a second population. Explain remaining differences in route composition before attributing a gap to a zone.
# ### Method index
#
# |Name|First explained in|
# |---|---|
# |`agg`|01 · A question for the dispatch team|
# |`any`|23 · Transfer to a second case|
# |`arange`|01 · A question for the dispatch team|
# |`assert`|23 · Transfer to a second case|
# |`astype`|01 · A question for the dispatch team|
# |`axhline`|10 · Box plots by subgroup|
# |`axvline`|05 · Histogram counts|
# |`barplot`|13 · Bar plots estimate a statistic|
# |`between`|07 · Kernel density estimation|
# |`binomial`|01 · A question for the dispatch team|
# |`boxplot`|10 · Box plots by subgroup|
# |`choice`|01 · A question for the dispatch team|
# |`corr`|19 · Joint and marginal distributions|
# |`crosstab`|02 · Prepare a long table|
# |`DataFrame`|01 · A question for the dispatch team|
# |`default_rng`|01 · A question for the dispatch team|
# |`dict`|01 · A question for the dispatch team|
# |`duplicated`|23 · Transfer to a second case|
# |`ecdfplot`|08 · Read a cumulative curve|
# |`groupby`|01 · A question for the dispatch team|
# |`heatmap`|21 · Heatmaps for a rate table|
# |`histogram`|05 · Histogram counts|
# |`histplot`|05 · Histogram counts|
# |`import`|01 · A question for the dispatch team|
# |`isna`|02 · Prepare a long table|
# |`kdeplot`|07 · Kernel density estimation|
# |`legend`|07 · Kernel density estimation|
# |`lineplot`|15 · Lines and aggregation|
# |`map`|02 · Prepare a long table|
# |`max`|16 · Fit a descriptive line|
# |`mean`|03 · Understand visual mappings|
# |`median`|24 · Publish the evidence|
# |`min`|16 · Fit a descriptive line|
# |`pairplot`|20 · Pair plots as screening tools|
# |`pivot_table`|21 · Heatmaps for a rate table|
# |`pointplot`|14 · Estimate uncertainty with points|
# |`print`|01 · A question for the dispatch team|
# |`quantile`|10 · Box plots by subgroup|
# |`regplot`|16 · Fit a descriptive line|
# |`reindex`|22 · Manage category order and missing groups|
# |`relplot`|18 · Facet for a fair view|
# |`savefig`|24 · Publish the evidence|
# |`scatterplot`|03 · Understand visual mappings|
# |`set`|05 · Histogram counts|
# |`set_theme`|01 · A question for the dispatch team|
# |`size`|09 · Compare categories with counts|
# |`subplots`|07 · Kernel density estimation|
# |`sum`|02 · Prepare a long table|
# |`swarmplot`|12 · Show individual observations|
# |`value_counts`|03 · Understand visual mappings|
# |`violinplot`|11 · Violin plots and shape|
# |`where`|01 · A question for the dispatch team|
