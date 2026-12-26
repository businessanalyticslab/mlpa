# Python cell script · P09 · Exploratory data analysis
# https://businessanalyticslab.github.io/mlpa/guides/P09.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/P09.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p09-exploratory-analysis/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p09-exploratory-analysis/practice.ipynb)
# # P09 · Exploratory data analysis
#
# ### Should we open another counter?
#
# An extra server costs ₹150 per lunch. Each additional customer contributes ₹45. How many extra purchases justify the shift?

# %%
for buyers in [3, 4, 5]:
    print(buyers, buyers * 45 - 150)

# Three extra purchases lose ₹15. Four earn ₹30 after staffing. A busy day with more staff can still lose more customers. Compare similar lunch periods before attributing a gain to staffing.
#
# **Check yourself.** What if the extra counter only shifts customers from another till?
#
# **Reasoning.** Count total additional purchases across all counters. Moving the same sale does not pay for extra labour.
# ![Are there similar lunch periods? Yes — Compare within the overlap. No — Collect new evidence.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/P09.png)
# ### The full case
#
# A second counter appears to lose more customers. The manager wants a recommendation by noon. Can you find a useful comparison without treating a historical staffing choice as a controlled experiment?
#
# ### Before you begin
#
# Review P05 through P08 and basic plotting. The simulated queue file records one lunch per row. New analyses should preserve all hundred original observations.
#
# Use the interactive guide to read, search and try the experiments without an account. For editable code, open the lesson in Colab, save a copy and run the first cell with Shift + Enter. The output belongs to the code directly above it. A saved result can remain visible after you disconnect. Run from the beginning whenever you reopen the notebook so that the names in memory match the examples.
#
# In Spyder, open the lesson script, place the cursor in the first block and use Run cell. Work down the file. Compare the console or Plots pane with the illustrated guide. For a local installation use the [course requirements](https://github.com/businessanalyticslab/mlpa/blob/main/requirements.txt). If a module cannot be found, check which Python interpreter your editor uses.
#
# ### Study plan
#
# | Session | Sections | Focus |
# |---|---|---|
# |1|01–06|Define the decision|
# |2|07–12|Explore the evidence|
# |3|13–18|Stress-test the result|
# |4|19–24|Plan a trial|
#
# Finish each session by explaining one output to a classmate without showing the code. After the four sessions, use sections 25–30 to test assumptions and the final assignment to make your own recommendation. In a short class, complete one session and one experiment, then use the worked answers for revision.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 25–31 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p09-exploratory-analysis/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p09-exploratory-analysis/lesson.py)
# ## 01 · Begin with a decision brief
#
# The café can open a second counter for ₹150 per lunch. Each recovered sale contributes ₹45. The owner has a hundred simulated daily records. Before exploring them, write what action is under consideration, who will act and what evidence would change the decision. Separate the question of busy days from the effect of adding staff.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(9)
arrivals = rng.integers(35, 111, 100)
counters = np.where(arrivals + rng.normal(0, 14, 100) > 77, 2, 1)
lost = np.maximum(
    0,
    np.rint(
        0.25 * (arrivals - 45) - 4 * (counters - 1) + rng.normal(0, 2, 100)
    ),
).astype(int)
df = pd.DataFrame(
    dict(day=range(1, 101), arrivals=arrivals, counters=counters, lost=lost)
)
print(df.head().to_string(index=False))

# ### Read the code
#
# **`import`**  An import makes another module available in the running process. An alias such as np is just a shorter local name. Run the import cell after every restart. If the module is missing, install the package in the environment used by this notebook.
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`where`**  With a condition and two alternatives, the result uses the first alternative at true positions and the second elsewhere. Both argument expressions can be evaluated before selection. Use a guarded numerical operation when an invalid division is possible.
#
# **`astype`**  This conversion asks for a representation, not a cleaning strategy. A narrow integer type may discard fractional detail or overflow. Test both the range before conversion and a small round trip afterwards.
#
# **`DataFrame`**  A dictionary of same-length columns builds one row per position. Check that values in corresponding positions actually describe the same event. A Series inside the dictionary can align by its own index, which is useful when keys are reliable.
#
# **`dict`**  Constructing a mapping from pairs keeps one value per key. A repeated key receives the later value. Preserve a list of events if earlier submissions have an independent audit purpose.
#
# **`range`**  A range represents integer values from the included start to the excluded stop in increments of the given step. It can represent a large test population without storing a separate list of all those values.
#
# **`print`**  A print call displays each argument from left to right. A comma separates arguments in the call. Python normally puts a space between displayed values and a newline after the last one. To reuse a calculation, give its value a name before printing it.

# %%
wage = 150
margin = 45
print(wage / margin, np.ceil(wage / margin))

# ### Read the code
#
# **`ceil`**  The ceiling is the smallest integer at least as large as the input. An exact multiple stays unchanged. Test a value just above a whole boundary when a single missing unit could make a plan infeasible.

# %%
print([(n, n * margin - wage) for n in range(2, 6)])

# Three recovered buyers leave a ₹15 loss. Four leave a ₹30 gain. Over many days the average number recovered can be fractional even though each lunch has a whole number of sales. Distinguish a daily requirement from an expected-value threshold.
#
# **Check yourself.** Is the number of people who left equal to the number a second worker would recover?
#
# **Reasoning.** Some would have left for unrelated reasons. Walkaways indicate an opportunity. The number genuinely recovered under another staffing arrangement is unobserved.
# ## 02 · Write a data dictionary
#
# Exploratory data analysis begins with definitions. Each record here represents a lunch period, day identifies the period, arrivals counts people who entered the measured queue, counters records staffing and lost records people who left without purchasing. The resulting decision assumes those quantities were measured consistently.

# %%
print(df.shape, df.columns.tolist())


# %%
print(df.dtypes, df.nunique())

# ### Read the code
#
# **`nunique`**  Distinct counts ignore missing observations by default. To detect duplicate keys, compare the count with the number of present records and check missingness separately. A unique value in one extract may be reused across days.

# %%
print(df.head(3), df.tail(3))

# A hundred day IDs should each appear once. Counter count is a treatment category represented by integers. Total arrivals measures exposure. Lost customers are an outcome. Numeric storage is insufficient to justify averaging IDs or treating the gap between staffing choices as a measured dose.
#
# **Check yourself.** Which definition deserves confirmation before a live trial?
#
# **Reasoning.** Check whether people who see the queue and leave before joining are recorded. Missing those visitors can make a busy period appear more successful than it was.
# ## 03 · Check the sampling frame
#
# A sequence of recorded days can omit closures or include duplicate reports. Compare actual day identifiers to an expected calendar. For this simulated exercise the intended frame is consecutive integers from one to one hundred. A real business should request shift dates, opening hours and holiday flags.

# %%
expected = set(range(1, 101))
print(sorted(expected - set(df.day)))

# ### Read the code
#
# **`set`**  A set keeps unique hashable members. Its iteration order is unsuitable for reconstructing arrival or priority. Use a sorted presentation when the report needs a stable display order.
#
# **`sorted`**  The result is a fresh list. A key function extracts the comparison value from each record. Sorting is stable, so equal comparison keys preserve the relative input order. Check whether that input order itself carries meaning.

# %%
print(df.day.duplicated().sum(), df.duplicated().sum())

# ### Read the code
#
# **`duplicated`**  By default the first occurrence is retained as the reference. With keep=False all rows belonging to a duplicate group are marked. Supply a subset of fields for a key check and compare the remaining fields for potential conflicts.
#
# **`sum`**  Adding a collection is meaningful when its entries share a unit and refer to nonoverlapping contributions. For a table or array specify the direction if there is any ambiguity. For incomplete data inspect the missing-value policy.

# %%
print(df.day.is_monotonic_increasing, df.day.diff().dropna().value_counts())

# ### Read the code
#
# **`diff`**  A first difference compares adjacent values in their current order. A sequence of differences therefore depends on sorting. A pandas result keeps the initial position with a missing value, while a NumPy difference normally shortens that axis.
#
# **`dropna`**  Specify the columns necessary for the particular analysis in subset. Dropping every row with any missing field can remove valid observations and change the study population. Compare inclusion rates across groups.
#
# **`value_counts`**  A frequency table counts observed occurrences, normally in descending frequency order. Pass dropna=False to expose missing entries. With normalize=True the denominator depends on which records survived the selection.
# The file contains consecutive distinct day numbers. That establishes structural coverage for the intended simulation. It does not establish that next term’s customers, menu or timetable will resemble these days. Generalisation requires a second argument about the operating environment.
#
# **Check yourself.** What does a gap in calendar dates prove?
#
# **Reasoning.** Only that a date is absent. Confirm whether it was a planned closure or a missing report before filling it with zero visitors.
# ## 04 · Build validation flags
#
# An assertion about the whole dataset can stop a notebook, but an exception table tells the operator which records require attention. Define valid attendance, allowed counter levels and plausible walkaway counts. Inspect missing values independently because comparisons with missing numbers can behave differently across data types.

# %%
def errors(t):
    return pd.DataFrame(
        {
            "missing": t.isna().any(axis=1),
            "bad_staff": ~t.counters.isin([1, 2]),
            "bad_count": ~t.lost.between(0, t.arrivals),
            "empty": t.arrivals.le(0),
        }
    )


print(errors(df).sum())

# ### Read the code
#
# **`isna`**  This test produces a Boolean marker for each missing value. Ordinary equality against a missing value is unreliable. Combine the markers by row to count people affected and by column to locate the source of the problem.
#
# **`any`**  An existential check asks whether at least one condition is true. Applied across columns of an error table, it can flag an entire record when any field fails. An empty collection yields false.
#
# **`between`**  The result tests a range of values and includes both boundaries by default. Count observations at the endpoints before changing the inclusion rule. A narrow range can select a surprising number of exact ties in rounded data.

# %%
bad = df.copy()
bad.loc[0, "lost"] = 99
bad.loc[1, "counters"] = 3
print(errors(bad).head(3))

# ### Read the code
#
# **`copy`**  Create a separate object before trying a destructive change. The exact sharing rules depend on the object. In particular a copied Python list can still point to the same mutable inner objects. Test independence at the level you plan to edit.

# %%
assert not errors(df).any().any()
print("Original passes")

# ### Read the code
#
# **`assert`**  An assertion states a condition that should hold if the calculation is correct. A false condition stops the example and points to the failed assumption. Test a known answer independently of the formula and retain explicit checks for invalid user input.
# The deliberately corrupted records demonstrate that the checks can fail. The source remains unchanged. The empty flag requests review because a rate would have an invalid denominator. A legitimate closure should have a recorded status.
#
# **Check yourself.** Which important mistake could pass every rule?
#
# **Reasoning.** Swapping two plausible attendance values between days may preserve every range. Compare sampled days with the original counter logs.
# ## 05 · Calculate meaningful fields
#
# Derive completed purchases and a walkaway rate. Keep the original counts so that every rate can be rebuilt. A row percentage describes a particular lunch. A ratio of summed counts describes a visitor chosen from all lunches. These are different populations.

# %%
df["served"] = df.arrivals - df.lost
df["lost_pct"] = 100 * df.lost / df.arrivals
print(df.head())


# %%
print(df[["arrivals", "lost", "served"]].sum())


# %%
print(df.lost_pct.mean(), 100 * df.lost.sum() / df.arrivals.sum())

# ### Read the code
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
# There are 7,663 arrivals, 585 walkaways and 7,078 completed purchases under the stated definition. Busy days receive more influence when customers are the unit of analysis. For a daily staffing cost the mean number of recovered purchases per lunch is a useful quantity.
#
# **Check yourself.** Why retain both rates and counts?
#
# **Reasoning.** A high rate on a small day can identify a service failure while a modest rate on a very busy day can represent a larger financial opportunity.
# ## 06 · Profile one variable at a time
#
# Univariate exploration is a search for scale, centre, spread, unexpected codes and boundary values. Keep related monetary or customer quantities clearly labelled. Start with counts and quantiles. Then compare a histogram with the numerical summary to see whether a typical value hides several regimes.

# %%
print(df[["arrivals", "lost", "lost_pct"]].describe().round(2))

# ### Read the code
#
# **`describe`**  A numerical summary includes a count, location, spread and quantiles. Check which fields were included automatically and remove identifiers from substantive interpretation. Text and categorical summaries have different output fields.

# %%
print(df.counters.value_counts(), df.lost.eq(0).sum())


# %%
fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
axes[0].hist(df.arrivals, bins=10, color="#006b62")
axes[1].hist(df.lost, bins=np.arange(-0.5, 17.5), color="#354a91")
axes[0].set(xlabel="Arrivals", ylabel="Lunches")
axes[1].set(xlabel="Walkaways", ylabel="Lunches")
plt.show()

# ### Read the code
#
# **`subplots`**  This constructor returns the whole Figure and either a single Axes or an array of panels. Use the Figure for export and shared layout, then address each panel by its reference. The shape of the returned axes depends on the grid.
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
# Traffic ranges from 35 through 110. Lost buyers range from zero to sixteen. The second histogram centres its bins on integer values. This avoids splitting a count between arbitrarily placed intervals. A day with no losses remains a real observation.
#
# **Check yourself.** Does a high number of zero days automatically mean missing data?
#
# **Reasoning.** No. It could represent quiet periods with enough capacity or a reporting convention. Compare source records and staffing before assigning a meaning.
# ## 07 · Investigate extremes
#
# The largest loss can be a genuine signal of a capacity problem. Compare the highest count with the highest proportion. Attach traffic and staffing to each display. Extremes chosen after looking at many days will tend to look unusually dramatic.

# %%
print(df.nlargest(3, "lost").round(2))


# %%
print(df.nlargest(3, "lost_pct").round(2))


# %%
print(df.loc[df.day.ne(33), "lost"].mean(), df.lost.mean())

# Day 33 lost sixteen people among 107 arrivals despite two staffed counters. Dropping it from the mean is a sensitivity calculation only. An investigation should ask about peak arrival timing, system outages, training and product complexity.
#
# **Check yourself.** Why could removing all extreme losses undermine the decision?
#
# **Reasoning.** The very purpose of opening the second counter may be to prevent severe queues. Deleting the relevant operating conditions changes the question.
# ## 08 · Explore time order
#
# A chronological plot can show level shifts, clusters of failures or changes in staffing rules. A rolling mean reduces visible day-to-day variation by averaging neighbouring periods. Distinguish a trailing window available after each period from a centred smoother using future observations.

# %%
chron = df.sort_values("day").set_index("day")
smooth = chron.lost.rolling(7).mean()
print(smooth.head(9))

# ### Read the code
#
# **`sort_values`**  Supply the ordering columns in priority order, with a direction for each. Choose a deterministic tie-breaker when selecting a top group. Retain original identifiers while rearranging rows for display.
#
# **`set_index`**  An index gives meaning to label-based selection. Verify uniqueness if you expect one row per label. A repeated index can legitimately return a table where a scalar or single record was expected.
#
# **`rolling`**  An integer window uses the specified number of consecutive records. It is a time interval only if the observations are evenly spaced as expected. Specify the minimum number of valid records when missing dates are possible.

# %%
print(chron.groupby((chron.index - 1) // 25)[["arrivals", "lost"]].mean())

# ### Read the code
#
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.

# %%
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(chron.index, chron.lost, color="#adbed3", label="Daily")
ax.plot(smooth, color="#006b62", label="Trailing seven")
ax.set(xlabel="Lunch number", ylabel="Walkaways")
ax.legend()
plt.show()

# ### Read the code
#
# **`plot`**  A line follows the supplied sequence. Sort by the intended horizontal coordinate if position represents progression. Markers reveal where observations actually exist. Lines between observations can imply values that were never measured.
#
# **`legend`**  Labels identify plotted artists. Keep the order and styling consistent with the reader’s task. Place a legend outside a dense area when it covers evidence, or label a small number of series directly.
# The first six rolling values are missing because seven complete records are required. Overlapping windows share most observations. Apparent smooth movement is partly a consequence of this overlap. The simulation supplies a sequence without weekday names.
#
# **Check yourself.** Can a seven-record window establish weekly seasonality?
#
# **Reasoning.** No. Verify a true calendar, opening pattern and repeated weekday effects. A smoothing choice alone cannot establish a recurring cycle.
# ## 09 · Inspect associations
#
# A scatter plot lets us examine two measurements together. Correlation summarises a linear association. Before calculating a matrix exclude identifiers and recognise which fields are mechanically related. Adding completed purchases to walkaways gives arrivals by construction.

# %%
print(df[["arrivals", "lost", "counters", "served"]].corr().round(2))

# ### Read the code
#
# **`corr`**  Pairwise correlation can use different subsets when some fields have missing values. Inspect paired counts before comparing coefficients. A mechanically derived variable can appear strongly associated with its inputs without offering new evidence.

# %%
print(df[["arrivals", "lost"]].corr(method="spearman").round(2))


# %%
plt.scatter(df.arrivals, df.lost, alpha=0.6)
plt.xlabel("Arrivals")
plt.ylabel("Walkaways")
plt.show()

# ### Read the code
#
# **`scatter`**  Each mark represents a paired observation when the two coordinate arrays refer to the same rows. Opacity can reveal overlap, but a darker patch cannot recover an exact count. Use a supporting summary for counts.
# The Pearson correlation between arrivals and walkaways is about 0.88. Spearman correlation instead compares ranks, which can capture a monotonic association with a bend. Neither measure by itself can establish the consequence of hiring another worker.
#
# **Check yourself.** Why might customers served and walkaways both rise?
#
# **Reasoning.** A large increase in arrivals can lift both totals even as service deteriorates. Compare rates and workloads alongside the two counts.
# ## 10 · Make the tempting comparison
#
# A manager notices more lost customers on two-counter days. Calculate that claim carefully before challenging its interpretation. Use the number of days alongside each average and compare traffic. A difference in means may mix the effect of staff with the reason managers scheduled them.

# %%
g = df.groupby("counters")
print(g.size())

# ### Read the code
#
# **`size`**  A grouped size counts records including those with missing measurements. A grouped column count can be smaller because it counts present values only. Exposing both helps a reviewer see the denominator behind an average.

# %%
print(g[["arrivals", "lost", "lost_pct"]].mean().round(2))


# %%
print(g.lost.mean().diff())

# One-counter lunches average about 54 arrivals and 2.93 walkaways. Two-counter lunches average about 94 arrivals and 8.05 walkaways. Opening another counter is more common when a queue is expected. These are two different operating conditions.
#
# **Check yourself.** Would you close the second counter based on those averages?
#
# **Reasoning.** No. The comparison gives the outcomes under existing scheduling choices. It cannot tell us what those same busy lunches would have experienced with one worker.
# ## 11 · Find common support
#
# To compare similar workloads, look for arrival counts observed under both staffing choices. The intersection of minimum-to-maximum ranges provides a first screen. It does not guarantee both choices have many examples at every value inside. Inspect the actual distribution too.

# %%
bounds = g.arrivals.agg(["min", "max"])
print(bounds)

# ### Read the code
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.

# %%
left, right = bounds["min"].max(), bounds["max"].min()
print(left, right)

# ### Read the code
#
# **`max`**  When applied to a sequence this retrieves its largest element under the chosen ordering. Matched maxima can be important even though one result is returned. Check for a tie before assigning a single winner.
#
# **`min`**  For several inputs this returns the smallest. For an iterable it can also choose the element with the smallest value of a supplied key function. That distinction lets you retrieve a decision such as production quantity rather than its cost.

# %%
print(
    pd.crosstab(pd.cut(df.arrivals, [30, 50, 65, 80, 95, 110]), df.counters)
)

# ### Read the code
#
# **`crosstab`**  With two categorical inputs the default cells contain counts. Normalising across rows changes each row into a conditional distribution. Confirm which axis supplies the population before interpreting a percentage.
#
# **`cut`**  Supply ordered boundary values and define which endpoint belongs to each interval. Values outside the supplied limits become missing. Verify the first and final groups, especially when the lower boundary equals a real observation.
# The observed ranges overlap from 63 to 95 arrivals. Very quiet days have only one worker and very busy days tend to have two. A model predicting outcomes outside observed staffing combinations relies heavily on extrapolation.
#
# **Check yourself.** Why inspect a cross-tabulation after computing the endpoints?
#
# **Reasoning.** One unusual day can extend a range far beyond the main cluster. Counts by band reveal where both alternatives are genuinely represented.
# ## 12 · Visualise selection
#
# Add the staffing category to the scatter plot and mark a comparison window of 65 to 85 arrivals. This window is a teaching choice that excludes the sparsest ends. It should be chosen using operational relevance and support before comparing outcomes. Report alternative windows too.

# %%
window = df[df.arrivals.between(65, 85)].copy()
print(window.groupby("counters").size())


# %%
print(window.groupby("counters").arrivals.mean())


# %%
fig, ax = plt.subplots(figsize=(7, 3.6))
for c, d in g:
    ax.scatter(d.arrivals, d.lost, label=f"{c} staffed", alpha=0.65)
ax.axvspan(65, 85, color="gray", alpha=0.14)
ax.set(xlabel="Visitors", ylabel="Walkaways")
ax.legend()
plt.show()

# ### Read the code
#
# **`axvspan`**  The start and end use horizontal data coordinates. A shaded interval can identify a selected comparison window. Use transparency so the underlying observations remain visible and state why those boundaries were chosen.
# There are nine lunches with one counter and fourteen with two inside the window. Their average attendance still differs by nearly five people. Restricting the range improves comparability along one dimension without making the days identical.
#
# **Check yourself.** What important variable remains unobserved?
#
# **Reasoning.** The timing of arrivals within the period. Eighty visitors spread evenly can create a shorter queue than sixty arriving together after a lecture.
# ## 13 · Estimate a descriptive gap
#
# Define the direction so a positive value means fewer lost customers with two counters. Calculate the two component means before taking the difference. Compare the result to the broad unadjusted gap and explain why the sign changes.

# %%
inside = window.groupby("counters").lost.agg(["size", "mean", "std"])
print(inside)


# %%
gap = inside.at[1, "mean"] - inside.at[2, "mean"]
print(gap)


# %%
print(gap * margin - wage)

# Inside the window the observed difference is about 2.90 walkaways per lunch. Valued as if every difference were caused by staffing, that leaves about ₹19 below the wage. This is a scenario calculation with a strong causal assumption.
#
# **Check yourself.** Can three whole buyers cover the worker?
#
# **Reasoning.** No. Three contribute ₹135. The average effect across many lunches would need to exceed 3.33 buyers to generate an expected surplus.
# ## 14 · Sensitivity to the demand band
#
# A conclusion based on one window can be fragile. Define a function that accepts lower and upper traffic limits and reports both sample sizes, the gap and a monetary translation. Avoid rounding individual means before computing the difference.

# %%
def compare(lo, hi):
    part = df[df.arrivals.between(lo, hi)].groupby("counters").lost
    means = part.mean().reindex([1, 2])
    gap = means.loc[1] - means.loc[2]
    return [
        lo,
        hi,
        part.size().get(1, 0),
        part.size().get(2, 0),
        gap,
        gap * margin - wage,
    ]


print(compare(65, 85))

# ### Read the code
#
# **`reindex`**  This operation requests an exact sequence of labels. Missing labels introduce missing entries unless another value is specified. Use the result to distinguish an absent category from an observed group whose mean or sum happens to be zero.
#
# **`get`**  A dictionary lookup with a default leaves the dictionary unchanged when a key is missing. A good default should be distinguishable from every value that carries a substantive meaning, unless the calculation explicitly treats absence as that value.

# %%
bands = pd.DataFrame(
    [compare(*b) for b in [(63, 95), (65, 85), (70, 80)]],
    columns=["low", "high", "one", "two", "gap", "net"],
)
print(bands.round(2))


# %%
print(compare(35, 50))

# The narrowest window produces a positive net scenario with only five and nine observations. The wider windows do not. The very quiet range lacks a valid two-counter comparison and returns a missing estimate. This is preferable to inventing an average of zero.
#
# **Check yourself.** Why avoid reporting only the profitable band?
#
# **Reasoning.** Selecting a favourable result after looking at several windows exaggerates the evidence. Report the complete sensitivity table and validate any proposed targeting rule on new data.
# ## 15 · Stratify by traffic
#
# Instead of combining the whole overlap into one mean, divide it into narrower bands. Group within each band and check the number of lunches contributing to each mean. Smaller bands can reduce imbalance but produce noisy or missing comparisons.

# %%
common = df[df.arrivals.between(63, 95)].copy()
common["band"] = pd.cut(common.arrivals, [62, 73, 84, 95])
print(pd.crosstab(common.band, common.counters))


# %%
avg = common.pivot_table(
    index="band",
    columns="counters",
    values="lost",
    aggfunc="mean",
    observed=True,
)
print(avg.round(2))

# ### Read the code
#
# **`pivot_table`**  Group records along two or more dimensions and explicitly choose the statistic. An automatic mean can be misleading for order volumes. Show the matching count matrix for estimates based on very different sample sizes.

# %%
print((avg[1] - avg[2]).round(2))

# A stratum with one observed lunch at a staffing level can dominate a simple average of strata. Inspect the number of matching periods before translating a difference into a staffing recommendation. There is no universally correct set of bin boundaries.
#
# **Check yourself.** What does a blank comparison mean?
#
# **Reasoning.** The data may lack a staffing choice for that traffic band. Identify the gap and design a trial where the alternatives are operationally acceptable.
# ## 16 · Reweight to a target mix
#
# A campus event organiser expects a particular mix of lunch sizes. Within each band calculate the difference in mean walkaways, then give both staffing policies the same weights. A valid target must include only supported groups or explicitly acknowledge missing evidence.

# %%
freq = common.band.value_counts(sort=False)
weights = freq / freq.sum()
print(weights)


# %%
diff = avg[1] - avg[2]
print(pd.concat([weights.rename("weight"), diff.rename("gap")], axis=1))

# ### Read the code
#
# **`concat`**  Concatenation aligns the other axis by its labels. Check column names and types before stacking rows. A source identifier can distinguish original offsets after the combined table receives a new index.

# %%
print((weights * diff).sum(min_count=len(weights)))

# ### Read the code
#
# **`len`**  Length counts the outermost entries. For text it counts characters, for a list it counts items, for a DataFrame it counts rows and for a dictionary it counts distinct keys. Decide which unit of observation the result represents.
# The weighted result describes a population with the pooled traffic mix. The minimum-count argument prevents a missing band from quietly contributing zero. Different future traffic patterns require different weights. Adjustment for observed demand still leaves other differences between days.
#
# **Check yourself.** When might this be better than a simple mean?
#
# **Reasoning.** When the staffing groups have very different mixes and a common target population is meaningful. State whose future lunches the weights represent.
# ## 17 · Bootstrap the lunch comparison
#
# Draw new samples with replacement separately within each staffing group in the 65 to 85 window. Compute a difference of means for each pair. The result explores how sensitive our estimate is to which observed lunches enter the calculation. It cannot remove systematic differences between groups.

# %%
one = window.loc[window.counters == 1, "lost"].to_numpy()
two = window.loc[window.counters == 2, "lost"].to_numpy()
print(one, two)


# %%
r = np.random.default_rng(18)
gaps = r.choice(one, (4000, len(one))).mean(1) - r.choice(
    two, (4000, len(two))
).mean(1)
print(np.quantile(gaps, [0.025, 0.5, 0.975]))

# ### Read the code
#
# **`choice`**  Random draws come from a sequence or an integer range. A size tuple specifies the output shape. Replacement permits repeated positions, an essential feature in ordinary bootstrap resampling.
#
# **`quantile`**  The probability argument is a fraction between zero and one. With linear interpolation the result can lie between observations. Keep the chosen interpolation method consistent across groups and report how many measurements support the estimate.

# %%
plt.hist(gaps, bins=24, color="#354a91")
plt.axvline(wage / margin, color="#b54b00", ls="--")
plt.xlabel("Difference in mean walkaways")
plt.ylabel("Resamples")
plt.show()

# ### Read the code
#
# **`axvline`**  The x position uses the measured horizontal scale. A vertical reference helps identify a deadline or a distribution centre. A line drawn through a bin cannot reveal how many observations lie on each side within that bin.
# The vertical rule marks financial break-even. Resamples fall on both sides. Correlated lunch shifts, shared weather and a small number of independent days can make this interval a poor guide to future variability. Treat it as sensitivity evidence.
#
# **Check yourself.** Does the share above break-even equal the probability that hiring works?
#
# **Reasoning.** No. Resampling only reproduces uncertainty from the observed groups under stated assumptions. Causal uncertainty and future operating changes remain.
# ## 18 · Translate operational uncertainty into rupees
#
# A single margin estimate may conceal different products purchased at different times. Build a grid of wages and contribution per recovered sale. Keep the observed gap fixed in this calculation. That isolates the financial assumptions from the choice of comparison window.

# %%
wages = np.array([120, 150, 180])
margins = np.array([35, 45, 55])
print(wages[:, None] / margins)

# ### Read the code
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.

# %%
net = pd.DataFrame(
    gap * margins - wages[:, None], index=wages, columns=margins
)
print(net.round(1))


# %%
print(net.gt(0))

# Rows represent staff cost and columns represent contribution. The original middle combination is negative. A lower wage or a larger contribution can change the sign. The table assumes each recovered customer purchases at the stated margin without displacing another sale.
#
# **Check yourself.** Which assumption could be checked at the till?
#
# **Reasoning.** Calculate contribution on the likely mix of additional purchases after variable costs. Gross sales revenue alone would exaggerate the value available to pay wages.
# ## 19 · Check dependence on single days
#
# A leave-one-out analysis repeats the calculation after omitting each lunch in turn. It identifies influential records without pretending that an unusual day is invalid. Preserve the ID of the omitted period and inspect the corresponding source row.

# %%
def without(day):
    m = window[window.day.ne(day)].groupby("counters").lost.mean()
    return m[1] - m[2]


check = pd.Series({d: without(d) for d in window.day})
print(check.describe().round(3))

# ### Read the code
#
# **`Series`**  A Series combines a one-dimensional sequence with an index. A comparison returns a labelled Boolean Series. Use matching row labels when applying it to another object or explicitly check the alignment first.

# %%
print(check.idxmin(), check.idxmax())


# %%
print(window[window.day.isin([check.idxmin(), check.idxmax()])])

# A large change after removing one day suggests dependence on limited evidence. Compare the range with the break-even threshold. An influential lunch could reflect an equipment failure or an ordinary peak. Investigate before deciding how it belongs in a future forecast.
#
# **Check yourself.** Why keep this separate from the bootstrap?
#
# **Reasoning.** The leave-one-out check identifies specific influential records. The bootstrap studies repeated changes in their sampling frequency. Each answers a different diagnostic question.
# ## 20 · Avoid prediction leakage
#
# Suppose the scheduler must decide at 10 in the morning. Final arrivals and walkaways are measured after lunch. Their predictive association is interesting for diagnosis but does not make them available in advance. Use only features that could be recorded before the decision.

# %%
timeline = chron[["arrivals", "lost"]].copy()
timeline["prior_mean"] = timeline.arrivals.shift(1).rolling(5).mean()
print(timeline.head(8))

# ### Read the code
#
# **`shift`**  A positive displacement places earlier observations beside later rows. Sort chronologically first. For several independent entities, shift within each entity to avoid using the last record of a different person or branch.

# %%
print(timeline.prior_mean.isna().sum())


# %%
print((timeline.arrivals - timeline.prior_mean).abs().mean())

# The first forecast uses the previous five days. Shifting first prevents the target day entering its own average. The mean absolute difference measures how far that simple proxy is from final traffic. A historical comparison based on actual arrivals may be hard to operationalise.
#
# **Check yourself.** What would improve a real scheduler’s information?
#
# **Reasoning.** Record advance reservations, timetable releases and events known before staffing. Timestamp every forecast and save it before observing the outcome.
# ## 21 · Transfer to dispatch
#
# The same reasoning applies to drivers working in different conditions. A simplified log gives late and total journeys by team and weather. Reconstruct pooled rates, then put both teams on an identical weather mix. The comparison uses counts rather than an unweighted mean of daily percentages.

# %%
dispatch = pd.DataFrame(
    {
        "team": ["A", "A", "B", "B"],
        "weather": ["Dry", "Rain"] * 2,
        "orders": [20, 80, 80, 20],
        "late": [1, 24, 8, 8],
    }
)
dispatch["rate"] = 100 * dispatch.late / dispatch.orders
print(dispatch)


# %%
totals = dispatch.groupby("team")[["late", "orders"]].sum()
print(100 * totals.late / totals.orders)


# %%
print(dispatch.groupby("team").rate.mean())

# A records 25% late overall and B records 16%. Under equal weather shares A records 17.5% and B 25%. A lower late rate is better. Write the desired direction explicitly because it reverses the usual interpretation of a higher service score.
#
# **Check yourself.** Is equal weather mix the only defensible target?
#
# **Reasoning.** A forecast for the next month may be more relevant. Use the same mix for both teams and explain how it was chosen.
# ## 22 · Design a stronger test
#
# Pair comparable lunch periods using information available ahead of time. Within each pair randomly choose which gets an extra counter. This reduces predictable scheduling bias. Record the assignment before the shift and preserve deviations separately. Only test staffing levels that meet service requirements.

# %%
trial_rng = np.random.default_rng(71)
first = trial_rng.integers(1, 3, size=8)
schedule = pd.DataFrame(
    {"pair": np.arange(1, 9), "first": first, "second": 3 - first}
)
print(schedule)


# %%
assert schedule[["first", "second"]].sum(axis=1).eq(3).all()
print("Each pair contains both options")

# ### Read the code
#
# **`all`**  A universal check requires every supplied condition to succeed. An empty collection passes this test because no failing example exists. If a nonempty sample is required, test its size separately before reporting success.

# %%
print(schedule[["first", "second"]].stack().value_counts())

# ### Read the code
#
# **`stack`**  NumPy stacking creates a new axis and requires matching input shapes. Pandas stacking instead moves a column level to the index. Inspect the shape and labels after the operation to see what has become a row.
# The eight pairs illustrate allocation mechanics. They are not a sample-size justification. Decide how large a contribution difference is worth detecting, estimate variability and allow for incomplete shifts. Check that staff reassignment does not harm another counter.
#
# **Check yourself.** Why measure actual contribution as well as walkaways?
#
# **Reasoning.** A recovered sale can be a low-margin item. Revenue and labour effects elsewhere may offset gains. The business outcome should include all affected variable costs.
# ## 23 · Prepare a reproducible memo
#
# Produce a table that carries each assumption with its result. Save full precision for downstream calculations and round only the presentation. Prefer a compact chart with an explicit zero line so readers can see which scenarios change the recommendation.

# %%
from io import StringIO

memo = bands.assign(wage=wage, unit_margin=margin)
memo["range"] = memo.low.astype(str) + "–" + memo.high.astype(str)
print(memo.round(2))


# %%
copy = pd.read_csv(StringIO(memo.to_csv(index=False)))
print(np.allclose(copy.net, memo.net))

# ### Read the code
#
# **`read_csv`**  A filename, web address or readable stream can supply comma-separated records. Check header, delimiter, missing markers and identifier types explicitly when the source is unfamiliar. Inspect both ends and the total number of records.
#
# **`StringIO`**  An in-memory text stream accepts the same reading and writing operations used by many file parsers. It allows a small reproducible test without depending on a local folder. Position matters if one stream is used for both writing and reading.
#
# **`to_csv`**  The row index is normally written unless explicitly disabled. Preserve it as a named field first if it carries the observation identifier. A text export cannot store every original dtype, so reload a sample to check interpretation.
#
# **`allclose`**  A tolerance-based comparison is suitable after floating-point operations. Set absolute and relative tolerances according to the smallest difference that matters. Also compare shapes when broadcasting could hide a missing dimension.

# %%
plt.barh(
    memo["range"],
    memo.net,
    color=np.where(memo.net > 0, "#006b62", "#b54b00"),
)
plt.axvline(0, color="black")
plt.xlabel("Scenario net contribution per lunch (INR)")
plt.ylabel("Arrival window")
plt.tight_layout()
plt.show()

# ### Read the code
#
# **`barh`**  Horizontal bars leave space for category names. The first category normally appears near the bottom of a Matplotlib axis. Reverse the order or invert that axis when the report should start with the largest value.
# The figure changes sign across windows. Label the result as a scenario based on observational differences. Include the group sizes and proposed experiment next to the chart so a reviewer can see why the positive bar alone is insufficient evidence.
#
# **Check yourself.** What makes the handover reproducible?
#
# **Reasoning.** Provide the raw file, definitions, inclusion rules, random seeds, dependency list and the command or cell order used to produce each figure.
# ## 24 · Defend a recommendation
#
# A final brief should name the decision, quantify what the current evidence can support and specify what could change it. Keep the proposed trial separate from the result of that future trial. A threshold is useful only when linked to a measurement the business can observe.

# %%
print(f"Break-even requires {wage/margin:.2f} extra sales on average.")


# %%
print(
    f"At 65–85 arrivals the descriptive gap is {gap:.2f} and scenario net is INR {margin*gap-wage:.2f}."
)


# %%
print(
    f"Range across windows INR {memo.net.min():.2f} to {memo.net.max():.2f}"
)

# The current case supports a targeted test. A permanent staffing policy would require stronger evidence that opening another counter creates enough incremental contribution. Set a service-quality safeguard, document the planned review date and avoid changing the main outcome after seeing results.
#
# **Check yourself.** How should a team respond if the owner insists on a single answer?
#
# **Reasoning.** Recommend a time-limited paired trial where demand can be forecast, explain the financial threshold and decline a permanent rollout until the evidence is stronger.
# ## 25 · Choose the unit of analysis
#
# The till records 2,331 visitors and 126 walkaways across one-counter lunches. Two-counter lunches cover 5,332 visitors and 459 walkaways. Apply each observed aggregate fraction to the same hypothetical number of visitors. The resulting values are expected counts and may be fractional.
#
# ### How to run the six experiments
#
# Start with the question and make a prediction on paper. In the reader, drag the slider to test it. For a keyboard alternative, focus the slider and press an arrow key. The Python version gives you the full calculation and the data behind the picture.
#
# Each block defines a small calculator called compare. The number in its name identifies the experiment. The input x stands for one proposed setting. The two expressions after return give the two results for that setting, in the same order as the table headings. Try calling the function with one number before reading the diagram.
#
# The supplied plotting code repeats this calculation over a list of settings. The range ends just before its upper bound. Zip gathers the first answers into one series and the second answers into another. The vertical dotted line marks the starting choice. Use the three printed rows to check the low, starting and high settings. The table below includes nearby points so you can spot a sudden change.
#
# **Predict first.** Set visitors in scenario to 80. Estimate one-counter estimate and two-counter estimate before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_1(x):
    return x * 126 / 2331, x * 459 / 5332


settings = list(range(20, 121, 5))
results = [compare_1(v) for v in settings]
first_series, second_series = zip(*results)
for v in [20, 80, 120]:
    amount_a, amount_b = compare_1(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings,
    first_series,
    label="One-counter estimate",
    color="#006b62",
    lw=2.5,
)
ax.plot(
    settings,
    second_series,
    label="Two-counter estimate",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(80, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Visitors in scenario", title="Choose the unit of analysis")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Visitors in scenario | One-counter estimate | Two-counter estimate |
# |---:|---:|---:|
# | 20 | 1.0811 | 1.7217 |
# | 70 | 3.7838 | 6.0259 |
# | 75 | 4.0541 | 6.4563 |
# | 80 | 4.3243 | 6.8867 |
# | 85 | 4.5946 | 7.3171 |
# | 120 | 6.4865 | 10.3301 |
#
# Between settings 75 and 85, **one-counter estimate** changes by +0.541 and **two-counter estimate** by +0.861.
#
# The higher pooled fraction for two counters persists in this arithmetic calculation. Multiplying by a common number of visitors does not control for the original selection of busy days. The denominator is now comparable, while the operating conditions that produced the rates still differ.
#
# **Check yourself.** What measurement would give a better comparison?
#
# **Reasoning.** Observe both staffing levels at similar traffic and compare the actual walkaways per lunch. Use a randomised design where service standards permit it.
# ## 26 · Widen the comparison window
#
# Start near 75 arrivals and widen the acceptable range equally in both directions. Count the number of lunches available under each staffing policy before calculating any financial result. The composition of the sample changes as soon as the boundary passes an observed arrival count.
#
# **Predict first.** Set half-width around 75 to 10. Estimate one-counter days and two-counter days before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_2(x):
    return int(
        ((df.arrivals - 75).abs().le(x) & df.counters.eq(1)).sum()
    ), int(((df.arrivals - 75).abs().le(x) & df.counters.eq(2)).sum())


settings = list(range(0, 26, 1))
results = [compare_2(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 10, 25]:
    amount_a, amount_b = compare_2(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="One-counter days", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Two-counter days",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(10, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Half-width around 75", title="Widen the comparison window")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Half-width around 75 | One-counter days | Two-counter days |
# |---:|---:|---:|
# | 0 | 1 | 0 |
# | 9 | 9 | 13 |
# | 10 | 9 | 14 |
# | 11 | 10 | 14 |
# | 13 | 11 | 18 |
# | 25 | 22 | 34 |
#
# Between settings 9 and 11, **one-counter days** changes by +1.000 and **two-counter days** by +1.000.
#
# At a half-width of ten the window is 65 through 85. Narrow windows bring the selected traffic levels closer but may leave only a few observations on either side. A larger sample is valuable only when the comparisons it supports remain relevant.
#
# **Check yourself.** Why inspect these counts before showing the mean gap?
#
# **Reasoning.** A dramatic gap based on a single lunch might dominate the recommendation. Predefine a minimum count and disclose unsupported regions.
# ## 27 · Price the observed difference
#
# Keep the 65 through 85 comparison window fixed. The observed gap between one and two counters is roughly 2.9 walkaways per lunch. Value that gap using different contribution amounts per sale. Compare the implied recovery with a fixed worker cost of ₹150.
#
# **Predict first.** Set contribution per buyer to 45. Estimate scenario recovery and worker cost before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_3(x):
    return gap * x, 150


settings = list(range(25, 81, 1))
results = [compare_3(v) for v in settings]
first_series, second_series = zip(*results)
for v in [25, 45, 80]:
    amount_a, amount_b = compare_3(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings,
    first_series,
    label="Scenario recovery",
    color="#006b62",
    lw=2.5,
)
ax.plot(
    settings,
    second_series,
    label="Worker cost",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(45, color="#a24a11", lw=1, ls=":")
ax.set(
    xlabel="Contribution per buyer", title="Price the observed difference"
)
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Contribution per buyer | Scenario recovery | Worker cost |
# |---:|---:|---:|
# | 25 | 72.619 | 150 |
# | 44 | 127.8095 | 150 |
# | 45 | 130.7143 | 150 |
# | 46 | 133.619 | 150 |
# | 53 | 153.9524 | 150 |
# | 80 | 232.381 | 150 |
#
# Between settings 44 and 46, **scenario recovery** changes by +5.810 and **worker cost** by +0.000.
#
# The recovery line reaches the wage at a contribution of about ₹51.64. At the current ₹45 the scenario falls short. The difference between an observed group contrast and a genuine staffing effect remains unresolved at every point on this chart.
#
# **Check yourself.** How should management estimate the margin?
#
# **Reasoning.** Use the sales mix expected among additional buyers and subtract associated variable costs. A historical average across all sales may overstate the marginal contribution.
# ## 28 · Apply a recovery fraction
#
# Imagine that an observer reliably counts eight lost customers during the lunch hour. Some would still leave even with additional staff. Estimate what happens if only a chosen share can be recovered, keeping the contribution at ₹45. Compare the recoverable value with the worker’s wage.
#
# **Predict first.** Set recoverable share (%) to 50. Estimate saved contribution and extra wage before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_4(x):
    return 8 * 45 * x / 100, 150


settings = list(range(0, 101, 5))
results = [compare_4(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 50, 100]:
    amount_a, amount_b = compare_4(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings,
    first_series,
    label="Saved contribution",
    color="#006b62",
    lw=2.5,
)
ax.plot(
    settings,
    second_series,
    label="Extra wage",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(50, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Recoverable share (%)", title="Apply a recovery fraction")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Recoverable share (%) | Saved contribution | Extra wage |
# |---:|---:|---:|
# | 0 | 0 | 150 |
# | 45 | 162 | 150 |
# | 50 | 180 | 150 |
# | 55 | 198 | 150 |
# | 100 | 360 | 150 |
#
# Between settings 45 and 55, **saved contribution** changes by +36.000 and **extra wage** by +0.000.
#
# A five-point change in the assumed share changes expected contribution by ₹18. At 50% the four recovered sales generate ₹180. The net gain is ₹30. A missed visitor may be a group sharing one purchase, so verify how a visitor maps to a transaction.
#
# **Check yourself.** Where is the break-even share?
#
# **Reasoning.** Divide 150 by 360. A recovery above roughly 41.7% covers labour on average. In a single lunch with whole purchases, at least four must return.
# ## 29 · Budget a pilot
#
# The owner can fund paired lunch tests. Each pair contains one ordinary period and one period with an extra worker. Calculate the incremental wage commitment and the gross contribution that would result if four extra purchases occurred on every treated day. The illustration excludes measurement costs.
#
# **Predict first.** Set pairs funded to 8. Estimate extra wages and four buyers per pair before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_5(x):
    return 150 * x, 4 * 45 * x


settings = list(range(1, 25, 1))
results = [compare_5(v) for v in settings]
first_series, second_series = zip(*results)
for v in [1, 8, 24]:
    amount_a, amount_b = compare_5(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Extra wages", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="Four buyers per pair",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(8, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Pairs funded", title="Budget a pilot")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Pairs funded | Extra wages | Four buyers per pair |
# |---:|---:|---:|
# | 1 | 150 | 180 |
# | 7 | 1,050 | 1,260 |
# | 8 | 1,200 | 1,440 |
# | 9 | 1,350 | 1,620 |
# | 13 | 1,950 | 2,340 |
# | 24 | 3,600 | 4,320 |
#
# Between settings 7 and 9, **extra wages** changes by +300.000 and **four buyers per pair** by +360.000.
#
# At eight pairs the additional wage budget is ₹1,200. A hypothetical four additional purchases per treated lunch contribute ₹1,440. The difference is ₹240 before administration. The number of pairs that is affordable may differ from the number needed to estimate a small effect reliably.
#
# **Check yourself.** What if the café can only fund six pairs?
#
# **Reasoning.** Treat the study as a feasibility pilot if precision is inadequate. Document recording quality and variability before promising a definitive staffing recommendation.
# ## 30 · Transfer the logic to delivery teams
#
# Driver A has late rates of 5% in dry conditions and 30% in rain. Driver B records 10% and 40%. Compare both at the same proportion of rainy journeys. This is an observed-rate projection. It requires neither driver to have experienced that exact mix.
#
# **Predict first.** Set rain share (%) to 50. Estimate a late (%) and b late (%) before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_6(x):
    return 5 + 0.25 * x, 10 + 0.30 * x


settings = list(range(0, 101, 5))
results = [compare_6(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 50, 100]:
    amount_a, amount_b = compare_6(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="A late (%)", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="B late (%)",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(50, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Rain share (%)", title="Transfer the logic to delivery teams")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Rain share (%) | A late (%) | B late (%) |
# |---:|---:|---:|
# | 0 | 5 | 10 |
# | 45 | 16.25 | 23.5 |
# | 50 | 17.5 | 25 |
# | 55 | 18.75 | 26.5 |
# | 100 | 30 | 40 |
#
# Between settings 45 and 55, **a late (%)** changes by +2.500 and **b late (%)** by +3.000.
#
# Both projected late rates increase with rain. A remains lower across every common workload. The pooled experience can still favour B because B operates mostly in dry weather. This exercise mirrors the staffing selection issue with two simple strata that are easy to check.
#
# **Check yourself.** What follow-up would you propose?
#
# **Reasoning.** Compare matched routes by distance, weather, shift and vehicle. Report where one driver has no comparable trips. Use a controlled allocation of eligible routes if the operating context permits it.
# ## 31 · Classroom case
#
# Should we add a second counter?
# ### Build a decision brief from a messy question
#
# “Do we need another counter?” combines demand, service quality and money. Specify an action you could reverse, a population and a time window. Here the action is to staff one additional counter for one lunch period. The primary outcome is contribution after wages. Walkaways measure the mechanism. Waiting time and staff workload are useful safeguards.
#
# ### What evidence can the data provide?
#
# The two groups were selected by managers. If a manager expects a long queue, opening a counter is more likely. This is **selection bias**. Even a perfect record of outcomes cannot tell you what would have happened to a particular lunch if the other staffing choice had been made. That missing alternative is the counterfactual.
#
# Look for periods where both choices occur at similar levels of traffic. If every lunch with over 100 arrivals has two counters, there is no direct evidence of performance with one counter at that volume. The safer response is to acknowledge the gap and design a trial.
#
# ### A trial you could actually run
#
# Pair the same weekday in adjacent weeks. Within each pair, use a coin toss to assign the extra worker to one lunch. Record the assigned staffing even if a worker is absent. Compare within-pair differences and show variation across pairs. Record holidays, menu changes and interruptions. Decide in advance how much queue growth would trigger emergency staffing.
#
# **Check yourself.** Can you pay for the worker with three additional buyers? Three times ₹45 is ₹135. The worker costs ₹150. A recommendation should specify how often four or more recoveries seem plausible and how the trial will find out.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(9)
arrivals = rng.integers(35,111,100)
counters = np.where(arrivals+rng.normal(0,14,100)>77,2,1)
lost = np.maximum(0, np.rint(.25*(arrivals-45)-4*(counters-1)+rng.normal(0,2,100))).astype(int)
df = pd.DataFrame(dict(day=range(1,101), arrivals=arrivals, counters=counters, lost=lost))
print(df.head().to_string(index=False))

# ### Start with an audit
# One row covers one lunch period. A lost visitor left before buying. Check for duplicated days, impossible counts and incomplete fields before calculating averages.

# %%
assert df.day.is_unique and df.notna().all().all()
assert df.lost.between(0,df.arrivals).all()
print(df.groupby("counters")[["arrivals","lost"]].agg(["size","mean"]).round(1))

# High traffic makes managers open another counter. It also creates more abandonment. An overall comparison gives busy days extra influence.
# ### Value a staffing trial
#
# |Recovered buyers|Contribution (₹)|After extra wages (₹)|
# |---|---|---|
# |2|90|−60|
# |3|135|−15|
# |4|180|30|
#
# A small error around three to four recovered sales changes the staffing decision. Report a range before recommending a permanent change.
# ### Compare similar lunches
# Use overlapping demand between 65 and 85 visitors. Read sample sizes alongside means. Narrowing the range reduces some differences while sacrificing precision.

# %%
window = df[df.arrivals.between(65,85)]
print(window.groupby("counters").lost.agg(["count","mean","std"]))
for k,g in df.groupby("counters"):
    plt.scatter(g.arrivals,g.lost,label=f"{k} staffed",alpha=.65)
plt.axvspan(65,85,color="grey",alpha=.12)
plt.xlabel("Visitors at lunch")
plt.ylabel("Walkaways")
plt.legend()
plt.title("Compare staffing where demand overlaps")
plt.show()

# ### Put a price on the evidence
# Subtract mean walkaways with two counters from those with one. The comparison below is a scenario estimate. The observed difference may still include weather, menu or staff experience.

# %%
means = window.groupby("counters").lost.mean()
gap = means[1]-means[2]
print("Observed difference",round(gap,2))
print("Illustrative net INR",round(gap*45-150,2))
print("Whole sales required",int(np.ceil(150/45)))

# Four extra sales cover staffing. A permanent hire needs stronger evidence. Pair comparable weekdays and randomly assign one lunch per pair to extra staffing. Track contribution after labour and customer waits. Decide the trial length before inspecting results.
# ### Reading the result
# Nine single-counter and fourteen two-counter lunches overlap. Recovering 2.9 sales implies about ₹19 below break-even. A targeted trial is easier to defend than immediate rollout.
# ### In class · 15 minutes
# Prepare a one-page memo. Repeat the comparison in two different overlapping demand bands. Include a chart, group sizes, the break-even threshold, a randomised trial and a reason to stop early for service quality.
#
# **Exit question** · What is the main weakness of the comparison? Choose between “Staffing responds to demand” and “The units are rupees”. Defend your answer before checking the interactive reader.
# ## 32 · Independent assignment
#
# Recalculate net value in the three traffic bands using a staff cost of ₹120 and contribution of ₹40. Identify which decisions change compared with the original scenario. Recommend a monitoring plan that could reveal an unintended effect on another service point.
#
# Include your code, a small evidence table and a two-sentence decision. State the assumption that would most change your answer.
#
# **Discussion.** What information is available when assigning the next shift?
# ### Worked solution

# %%
revised = bands[["low", "high", "gap", "net"]].copy()
revised["alternative"] = revised.gap * 40 - 120
revised["switch"] = (revised.net > 0) != (revised.alternative > 0)
print(revised.round(2))

# The alternative requires three recovered sales on average to break even. The middle window still falls slightly short and the narrow window remains positive. A sign change under one assumption would be a sensitivity finding, not evidence of an intervention effect. Record delays and total contribution across the entire service area.
# ### Method index
#
# |Name|First explained in|
# |---|---|
# |`agg`|11 · Find common support|
# |`all`|22 · Design a stronger test|
# |`allclose`|23 · Prepare a reproducible memo|
# |`any`|04 · Build validation flags|
# |`arange`|06 · Profile one variable at a time|
# |`array`|18 · Translate operational uncertainty into rupees|
# |`assert`|04 · Build validation flags|
# |`astype`|01 · Begin with a decision brief|
# |`axvline`|17 · Bootstrap the lunch comparison|
# |`axvspan`|12 · Visualise selection|
# |`barh`|23 · Prepare a reproducible memo|
# |`between`|04 · Build validation flags|
# |`ceil`|01 · Begin with a decision brief|
# |`choice`|17 · Bootstrap the lunch comparison|
# |`concat`|16 · Reweight to a target mix|
# |`copy`|04 · Build validation flags|
# |`corr`|09 · Inspect associations|
# |`crosstab`|11 · Find common support|
# |`cut`|11 · Find common support|
# |`DataFrame`|01 · Begin with a decision brief|
# |`default_rng`|01 · Begin with a decision brief|
# |`describe`|06 · Profile one variable at a time|
# |`dict`|01 · Begin with a decision brief|
# |`diff`|03 · Check the sampling frame|
# |`dropna`|03 · Check the sampling frame|
# |`duplicated`|03 · Check the sampling frame|
# |`get`|14 · Sensitivity to the demand band|
# |`groupby`|08 · Explore time order|
# |`import`|01 · Begin with a decision brief|
# |`isna`|04 · Build validation flags|
# |`legend`|08 · Explore time order|
# |`len`|16 · Reweight to a target mix|
# |`max`|11 · Find common support|
# |`mean`|05 · Calculate meaningful fields|
# |`min`|11 · Find common support|
# |`nunique`|02 · Write a data dictionary|
# |`pivot_table`|15 · Stratify by traffic|
# |`plot`|08 · Explore time order|
# |`print`|01 · Begin with a decision brief|
# |`quantile`|17 · Bootstrap the lunch comparison|
# |`range`|01 · Begin with a decision brief|
# |`read_csv`|23 · Prepare a reproducible memo|
# |`reindex`|14 · Sensitivity to the demand band|
# |`rolling`|08 · Explore time order|
# |`scatter`|09 · Inspect associations|
# |`Series`|19 · Check dependence on single days|
# |`set`|03 · Check the sampling frame|
# |`set_index`|08 · Explore time order|
# |`shift`|20 · Avoid prediction leakage|
# |`size`|10 · Make the tempting comparison|
# |`sort_values`|08 · Explore time order|
# |`sorted`|03 · Check the sampling frame|
# |`stack`|22 · Design a stronger test|
# |`StringIO`|23 · Prepare a reproducible memo|
# |`subplots`|06 · Profile one variable at a time|
# |`sum`|03 · Check the sampling frame|
# |`to_csv`|23 · Prepare a reproducible memo|
# |`value_counts`|03 · Check the sampling frame|
# |`where`|01 · Begin with a decision brief|
