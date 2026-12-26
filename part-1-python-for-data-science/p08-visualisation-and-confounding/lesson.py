# Python cell script · P08 · Visual reasoning and fair comparisons
# https://businessanalyticslab.github.io/mlpa/guides/P08.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/P08.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p08-visualisation-and-confounding/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p08-visualisation-and-confounding/practice.ipynb)
# # P08 · Visual reasoning and fair comparisons
#
# ### Which branch should earn the bonus?
#
# East serves mostly dine-in customers and West mostly pickups. East is faster within each channel. Can West still win the headline comparison?

# %%
print("East", 0.2 * 95 + 0.8 * 60)
print("West", 0.8 * 90 + 0.2 * 50)
print("Equal mix", (95 + 60) / 2, (90 + 50) / 2)

# West leads 82% to 67% with the actual mix. At equal weights East leads 77.5% to 70%. These answer different management questions.
#
# **Check yourself.** Which would you report for current customer experience?
#
# **Reasoning.** Keep the actual mix. For a future site, choose a defensible expected mix before comparing branches.
# ![What will the comparison decide? Today — Report observed rates. New site — Fix a common mix.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/P08.png)
# ### The full case
#
# The slower branch wins the headline comparison. Can four small rows explain why two careful managers read the same report and recommend different bonuses?
#
# ### Before you begin
#
# Understand rates, conditional comparisons and basic figures. V01 to V03 provide a plotting reference. Use the same branch order throughout.
#
# Use the interactive guide to read, search and try the experiments without an account. For editable code, open the lesson in Colab, save a copy and run the first cell with Shift + Enter. The output belongs to the code directly above it. A saved result can remain visible after you disconnect. Run from the beginning whenever you reopen the notebook so that the names in memory match the examples.
#
# In Spyder, open the lesson script, place the cursor in the first block and use Run cell. Work down the file. Compare the console or Plots pane with the illustrated guide. For a local installation use the [course requirements](https://github.com/businessanalyticslab/mlpa/blob/main/requirements.txt). If a module cannot be found, check which Python interpreter your editor uses.
#
# ### Study plan
#
# | Session | Sections | Focus |
# |---|---|---|
# |1|01–06|Count and compare|
# |2|07–12|Expose the mix|
# |3|13–18|Examine uncertainty|
# |4|19–24|Set a policy|
#
# Finish each session by explaining one output to a classmate without showing the code. After the four sessions, use sections 25–30 to test assumptions and the final assignment to make your own recommendation. In a short class, complete one session and one experiment, then use the worked answers for revision.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 25–31 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p08-visualisation-and-confounding/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p08-visualisation-and-confounding/lesson.py)
# ## 01 · Read the claim before the chart
#
# A restaurant chain promises service within five minutes. The regional manager sees more fast orders in West and proposes a bonus. The East manager points to the workload mix. Before designing a graphic decide whose experience the bonus should reflect and how much control each team has over the customer mix.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.DataFrame(
    {
        "branch": ["East", "East", "West", "West"],
        "channel": ["Pickup", "Dine-in"] * 2,
        "total": [20, 80, 80, 20],
        "fast": [19, 48, 72, 10],
    }
)
print(df)

# ### Read the code
#
# **`import`**  An import makes another module available in the running process. An alias such as np is just a shorter local name. Run the import cell after every restart. If the module is missing, install the package in the environment used by this notebook.
#
# **`DataFrame`**  A dictionary of same-length columns builds one row per position. Check that values in corresponding positions actually describe the same event. A Series inside the dictionary can align by its own index, which is useful when keys are reliable.
#
# **`print`**  A print call displays each argument from left to right. A comma separates arguments in the call. Python normally puts a space between displayed values and a newline after the last one. To reuse a calculation, give its value a name before printing it.

# %%
print(df.groupby("branch").size())

# ### Read the code
#
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.
#
# **`size`**  A grouped size counts records including those with missing measurements. A grouped column count can be smaller because it counts present values only. Exposing both helps a reviewer see the denominator behind an average.

# %%
print(df.groupby("branch").total.sum())

# ### Read the code
#
# **`sum`**  Adding a collection is meaningful when its entries share a unit and refer to nonoverlapping contributions. For a table or array specify the direction if there is any ambiguity. For incomplete data inspect the missing-value policy.
# Each row summarises one channel at one branch. There are four records describing two hundred orders. Counting records would suggest equal volumes for every branch-channel pair. Read the total column to recover actual exposure.
#
# **Check yourself.** What additional timing detail should be agreed?
#
# **Reasoning.** Define when the clock starts and stops, whether exactly five minutes qualifies, and how abandoned orders are treated.
# ## 02 · Choose a meaningful denominator
#
# A rate compares events with eligible opportunities. The numerator must belong to the denominator. Every fast order is part of the order count. Validate the table before division and choose how to represent groups with no recorded orders.

# %%
assert df.fast.between(0, df.total).all()
print(df.total.gt(0).all())

# ### Read the code
#
# **`assert`**  An assertion states a condition that should hold if the calculation is correct. A false condition stops the example and points to the failed assumption. Test a known answer independently of the formula and retain explicit checks for invalid user input.
#
# **`between`**  The result tests a range of values and includes both boundaries by default. Count observations at the endpoints before changing the inclusion rule. A narrow range can select a surprising number of exact ties in rounded data.
#
# **`all`**  A universal check requires every supplied condition to succeed. An empty collection passes this test because no failing example exists. If a nonempty sample is required, test its size separately before reporting success.

# %%
df["pct"] = 100 * df.fast / df.total
print(df)


# %%
print(df.assign(slow=df.total - df.fast)[["branch", "channel", "slow"]])

# An East pickup rate of 95% comes from 19 of 20. A West pickup rate of 90% comes from 72 of 80. More successful orders can coexist with a lower success rate. The first informs workload and the second describes reliability.
#
# **Check yourself.** What is the fast rate for an empty counter?
#
# **Reasoning.** With no orders the rate is undefined. Mark it as unavailable and show the zero exposure. A measured zero would require actual attempts.
# ## 03 · Compare actual customers
#
# To describe a random order from each branch, add the fast counts and divide by the corresponding total. Summing first gives each order equal influence. A simple mean of channel rates would give the two channels equal influence, a different target.

# %%
branch = df.groupby("branch")[["fast", "total"]].sum()
branch["pct"] = 100 * branch.fast / branch.total
print(branch)


# %%
print(df.groupby("branch").pct.mean())

# ### Read the code
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.

# %%
print(branch.pct["West"] - branch.pct["East"])

# West fulfils the promise for 82 of 100 orders and East for 67. West leads by 15 percentage points. If the bonus rewards the measured experience of every current customer equally, this calculation answers that policy.
#
# **Check yourself.** Does a difference of fifteen points mean fifteen percent more?
#
# **Reasoning.** Relative to 67%, the change is about 22.4%. The percentage-point statement gives the absolute rate difference directly.
# ## 04 · Compare like services
#
# Put the services into rows and branches into columns. This layout forces each horizontal comparison to involve the same channel. Check uniqueness before pivoting because a pivot cannot infer how to combine repeated measurements.

# %%
assert not df.duplicated(["branch", "channel"]).any()
rates = df.pivot(index="channel", columns="branch", values="pct")
print(rates)

# ### Read the code
#
# **`duplicated`**  By default the first occurrence is retained as the reference. With keep=False all rows belonging to a duplicate group are marked. Supply a subset of fields for a key check and compare the remaining fields for potential conflicts.
#
# **`any`**  An existential check asks whether at least one condition is true. Applied across columns of an error table, it can flag an entire record when any field fails. An empty collection yields false.
#
# **`pivot`**  The chosen index and column keys must identify at most one value in each cell. Inspect duplicates before reshaping. Use pivot_table when an explicit calculation is required for several records sharing an intersection.

# %%
print(rates.East - rates.West)


# %%
print((rates.East > rates.West).all())

# East leads by ten percentage points in dine-in and five in pickup. Neither within-channel comparison has the same sign as the overall comparison. This reversal is called Simpson’s paradox. It can arise when group proportions differ and the groups have different underlying rates.
#
# **Check yourself.** Which branch should a pickup customer prefer using these observations?
#
# **Reasoning.** East has the higher observed pickup rate. Mention the small East sample and the possibility that future demand and staffing will differ.
# ## 05 · Expose the weights
#
# An overall rate is a weighted mean. Each channel contributes its rate times its fraction of orders. Show the weights explicitly to explain how the reversal occurs. Use group totals broadcast back to the original rows so each division uses the correct branch.

# %%
df["share"] = df.total / df.groupby("branch").total.transform("sum")
print(df[["branch", "channel", "share"]])

# ### Read the code
#
# **`transform`**  The group statistic is aligned back to the original rows. This is useful for shares and deviations. Avoid adding a repeated group total across records because its influence then depends on the number of rows in the group.

# %%
df["points"] = df.share * df.pct
print(df[["branch", "channel", "points"]])


# %%
print(df.groupby("branch").points.sum())

# East receives 19 points from pickup and 48 from dine-in. West receives 72 and 10. West’s fast channel accounts for four fifths of its business. The strong pickup contribution can outweigh modest within-channel differences.
#
# **Check yourself.** How can you check that the weights are valid?
#
# **Reasoning.** Each weight must be nonnegative and the two must sum to one within each branch. Compare weighted totals against direct counts.
# ## 06 · Draw the apparent winner
#
# Use a simple bar chart to show the observed experience. It answers one clearly defined question. Start the bars at zero, use the full percentage range and state the population in the title. Place exact labels beside the marks so viewers need not estimate a small difference.

# %%
palette = {"East": "#006b62", "West": "#354a91"}
print(branch.pct.to_dict())


# %%
print(branch.total.tolist())


# %%
fig, ax = plt.subplots(figsize=(6, 3))
bars = ax.bar(branch.index, branch.pct, color=list(palette.values()))
ax.bar_label(bars, fmt="%.0f%%")
ax.set(
    ylim=(0, 100),
    ylabel="Fast orders (%)",
    title="Actual mix · 100 orders at each branch",
)
plt.show()

# ### Read the code
#
# **`subplots`**  This constructor returns the whole Figure and either a single Axes or an array of panels. Use the Figure for export and shared layout, then address each panel by its reference. The shape of the returned axes depends on the grid.
#
# **`bar`**  Vertical bars compare lengths from a baseline. When using several series give each a consistent offset or grouping rule. Before stacking, verify that components share units and can legitimately be added.
#
# **`list`**  Converting an iterator into a list consumes it and saves the resulting elements. This is handy when inspecting a small sequence twice. It may allocate substantial memory when the source is large.
#
# **`bar_label`**  The bar container records the plotted rectangles. Labels can display their values directly. Reserve room beyond the tallest or longest mark so that a numeric label is not clipped at the frame boundary.
#
# **`set`**  A set keeps unique hashable members. Its iteration order is unsuitable for reconstructing arrival or priority. Use a sorted presentation when the report needs a stable display order.
# The bars correctly describe overall order experience. The chart becomes misleading when its title claims staff skill or efficiency. Changing the claim changes the evidence required even though the numbers stay the same.
#
# **Check yourself.** Which annotation could prevent an overly broad conclusion?
#
# **Reasoning.** State the pickup shares of 20% and 80% beneath the branch names so readers know the two bars reflect different service mixes.
# ## 07 · Use direct comparisons
#
# A grouped bar chart places the branch marks next to each other for each service. Keep the branch colours and order unchanged. Use a shared baseline so the gap within a group can be compared with the other gap. Include exposure counts in an accompanying table.

# %%
print(rates.round(1))


# %%
print(df.pivot(index="channel", columns="branch", values="total"))


# %%
ax = rates.plot.bar(color=list(palette.values()), rot=0, figsize=(7, 3.4))
ax.set(
    ylim=(0, 110),
    ylabel="Fast orders (%)",
    xlabel="",
    title="Within each channel East leads",
)
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

# ### Read the code
#
# **`legend`**  Labels identify plotted artists. Keep the order and styling consistent with the reader’s task. Place a legend outside a dense area when it covers evidence, or label a small number of series directly.
# Dine-in rates are lower for both teams. West serves many more pickup orders. Sorting the branches independently inside each group would force the reader to decode the colours repeatedly. Consistent ordering helps compare the direction of the gaps.
#
# **Check yourself.** Could a grouped chart alone explain the overall result?
#
# **Reasoning.** It shows channel performance but does not show how customers are distributed. Pair it with a composition graphic.
# ## 08 · Display the mix
#
# A 100% stacked bar chart describes composition by normalising each branch’s total to the same length. Check that categories are mutually exclusive and exhaustive. Use a single starting segment for the main comparison because interior segments lack a common baseline.

# %%
mix = (
    df.pivot(index="branch", columns="channel", values="share")[
        ["Pickup", "Dine-in"]
    ]
    * 100
)
print(mix)


# %%
assert np.allclose(mix.sum(axis=1), 100)
print(mix.Pickup.diff())

# ### Read the code
#
# **`allclose`**  A tolerance-based comparison is suitable after floating-point operations. Set absolute and relative tolerances according to the smallest difference that matters. Also compare shapes when broadcasting could hide a missing dimension.
#
# **`diff`**  A first difference compares adjacent values in their current order. A sequence of differences therefore depends on sorting. A pandas result keeps the initial position with a missing value, while a NumPy difference normally shortens that axis.

# %%
ax = mix.plot.barh(
    stacked=True, color=["#216c94", "#efc077"], figsize=(7, 2.6)
)
ax.set(xlim=(0, 100), xlabel="Share of orders (%)", ylabel="")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.34), ncols=2)
plt.tight_layout()
plt.show()

# ### Read the code
#
# **`barh`**  Horizontal bars leave space for category names. The first category normally appears near the bottom of a Matplotlib axis. Reverse the order or invert that axis when the report should start with the largest value.
# West has sixty percentage points more pickup activity than East. The colours now represent channels, so the chart needs an explicit key. A 100% composition chart deliberately hides overall traffic. In this case both branches handled 100 orders.
#
# **Check yourself.** What if branches differed tenfold in volume?
#
# **Reasoning.** Supply the totals in the labels or a neighbouring view. Equal length should be read as equal composition scale only.
# ## 09 · Standardise the workload
#
# To compare service under the same assumed mix, apply one common set of channel weights to both branches. A meaningful target might be the chain’s actual pooled mix or the forecast for a proposed site. Document the target and justify the choice before examining who wins.

# %%
pooled = df.groupby("channel").total.sum() / df.total.sum()
print(pooled)


# %%
balanced = rates.mul(pooled, axis=0).sum()
print(balanced)


# %%
print(balanced - branch.pct)

# At a half-pickup mix East scores 77.5% and West 70%. Relative to the actual mix, East gains 10.5 points and West loses 12. This is arithmetic reweighting. We did not observe either branch serving exactly that workload.
#
# **Check yourself.** Why could actual performance at the new mix differ?
#
# **Reasoning.** The queue, staffing arrangement and kitchen bottleneck could change when more pickup orders arrive. Reweighting assumes the within-channel rates hold.
# ## 10 · Vary the scenario
#
# Write pickup share as p, leaving one minus p for dine-in. Each branch score traces a straight line between its dine-in and pickup rates. Compare both at every common mix to see whether your conclusion depends on the chosen standard.

# %%
p = np.linspace(0, 1, 11)
east = 60 + 35 * p
west = 50 + 40 * p
print(pd.DataFrame({"pickup": p, "East": east, "West": west}).round(1))

# ### Read the code
#
# **`linspace`**  The third argument counts samples. With both ends included, n samples make n−1 intervals. Use endpoint=False when adjoining grids must share a boundary without sampling that point twice.

# %%
print((east - west).min(), (east - west).max())

# ### Read the code
#
# **`min`**  For several inputs this returns the smallest. For an iterable it can also choose the element with the smallest value of a supplied key function. That distinction lets you retrieve a decision such as production quantity rather than its cost.
#
# **`max`**  When applied to a sequence this retrieves its largest element under the chosen ordering. Matched maxima can be important even though one result is returned. Check for a tie before assigning a single winner.

# %%
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(100 * p, east, "o-", label="East", color=palette["East"])
ax.plot(100 * p, west, "s--", label="West", color=palette["West"])
ax.set(
    xlabel="Common pickup mix (%)", ylabel="Fast orders (%)", ylim=(40, 100)
)
ax.legend()
plt.show()

# ### Read the code
#
# **`plot`**  A line follows the supplied sequence. Sort by the intended horizontal coordinate if position represents progression. Markers reveal where observations actually exist. Lines between observations can imply values that were never measured.
# East leads for every common mix because it leads at both endpoints. The gap is ten minus five times p in percentage points. At ninety percent pickup it is 5.5 points. This covers uncertainty about common weights but leaves sampling uncertainty untouched.
#
# **Check yourself.** Why can West still win overall?
#
# **Reasoning.** The observed branches occupy different positions on these lines. West uses p of 0.8 while East uses 0.2.
# ## 11 · Decompose the observed gap
#
# Hold East’s service rates fixed while substituting West’s customer mix. Then change only the rates to West’s values. This two-step calculation attributes an arithmetic component to mix and another to within-channel performance. Define the direction of subtraction before starting.

# %%
counterfactual = (rates.East * mix.loc["West"] / 100).sum()
print(counterfactual)


# %%
mix_part = counterfactual - branch.at["East", "pct"]
perf_part = branch.at["West", "pct"] - counterfactual
print(mix_part, perf_part)


# %%
print(mix_part + perf_part)

# At West’s mix East would reach 88%. The step from 67 to 88 adds 21 points. Changing from East’s rates to West’s then removes six. Together they explain the observed 15-point difference. The two components depend on the reference chosen.
#
# **Check yourself.** Would changing rates before changing mix give identical components?
#
# **Reasoning.** Using East’s mix, West scores 58%. The steps become −9 and +24. Both paths reach 15. Neither isolates a causal effect.
# ## 12 · A dot plot for small gaps
#
# Position along a common axis lets people compare close values without relying on bar lengths. A connecting segment can emphasise the gap within each service. State clearly that the connection represents a comparison between branches and does not show a time trend.

# %%
print(rates.min(axis=1), rates.max(axis=1))


# %%
print(rates.mean(axis=1))


# %%
fig, ax = plt.subplots(figsize=(7, 2.7))
ax.hlines(rates.index, rates.West, rates.East, color="gray", lw=2)
for label, color in palette.items():
    ax.scatter(rates[label], rates.index, label=label, color=color, s=75)
ax.set(xlim=(40, 100), ylim=(-0.6, 1.6), xlabel="Fast orders (%)")
ax.legend(ncols=2, loc="center right")
plt.tight_layout()
plt.show()

# ### Read the code
#
# **`items`**  Each dictionary entry is exposed as a key and value pair. A loop can unpack the two parts directly. The view reflects subsequent changes to the mapping. Save a snapshot before modifying the collection during inspection.
#
# **`scatter`**  Each mark represents a paired observation when the two coordinate arrays refer to the same rows. Opacity can reveal overlap, but a darker patch cannot recover an exact count. Use a supporting summary for counts.
# The numeric axis begins at forty to inspect the gap. The marks encode position and each endpoint remains labelled by the scale. A zero-based bar chart would be better for showing absolute magnitude. Avoid using a zoomed domain to exaggerate an effect.
#
# **Check yourself.** How would you communicate the outcome without colour?
#
# **Reasoning.** Give the two series different marker shapes or directly label each endpoint. Pair the image with the numerical rate table.
# ## 13 · Audit a truncated axis
#
# A chart can use correct numbers and still distort the visual argument. Compare the same two percentages on a zero baseline and a baseline of 60. A viewer judging bar length in the second panel compares seven units with twenty-two.

# %%
print(82 / 67, (82 - 60) / (67 - 60))


# %%
print(82 - 67)


# %%
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
for ax, base in zip(axes, [0, 60]):
    ax.bar(branch.index, branch.pct, color=list(palette.values()))
    ax.set(
        ylim=(base, 100), title=f"Baseline {base}%", ylabel="Fast orders (%)"
    )
plt.show()

# ### Read the code
#
# **`zip`**  The first result contains the first element of each supplied iterable, and so on. Ordinary pairing ends at the shortest input. A strict check is useful when missing entries would silently exclude a transaction.
# The apparent length ratio changes from about 1.22 to 3.14 while the actual difference remains fifteen points. A reader should not have to undo the graphic’s geometry to understand the number.
#
# **Check yourself.** Is every axis required to start at zero?
#
# **Reasoning.** Bar lengths need a meaningful baseline. A time series of small changes or a dot plot may use a focused range when limits are explicit and the context is clear.
# ## 14 · Separate rate from volume
#
# A small group with excellent performance can contribute fewer successful outcomes than a large group with lower performance. Present the count and rate together. Colour the same entity consistently within each view and never put units and percentages on one unlabelled scale.

# %%
df["label"] = df.branch + " " + df.channel
print(df.nlargest(1, "fast").label)


# %%
print(df.nlargest(1, "pct").label)


# %%
fig, axes = plt.subplots(
    1, 2, figsize=(9, 3), sharey=True, layout="constrained"
)
for ax, col, title in zip(
    axes, ["fast", "pct"], ["Fast orders", "Fast share (%)"]
):
    ax.barh(df.label, df[col], color=df.branch.map(palette))
    ax.set_title(title)
    ax.set_xlim(0, 100)
plt.show()

# ### Read the code
#
# **`map`**  A dictionary mapping replaces each known input with its associated output and typically yields a missing value for an absent key. List the unmapped source values before using the result as a grouping variable.
# West pickup wins on the number of fast orders. East pickup wins on their share. A manager assigning recognition for throughput might reasonably value the first. A customer choosing a channel might value the second. Both rankings require context.
#
# **Check yourself.** Which measure would identify the largest service recovery opportunity?
#
# **Reasoning.** Inspect the number of slow orders and the feasible change in each group. A large count alone gives an upper bound on potential improvements.
# ## 15 · Recognise sampling noise
#
# One order changes a rate differently depending on the denominator. Compute the percentage-point impact of a single reclassification before declaring a small lead conclusive. Treat the values as observed rates for these orders and use uncertainty estimates when discussing the next period.

# %%
df["one_order"] = 100 / df.total
print(df[["label", "one_order"]])


# %%
print(100 * 18 / 20, 100 * 72 / 80)


# %%
print(
    df.assign(
        approx_se=100
        * np.sqrt((df.pct / 100) * (1 - df.pct / 100) / df.total)
    )[["label", "approx_se"]]
)

# ### Read the code
#
# **`sqrt`**  The nonnegative square root returns a squared scale to its original units. It also appears in standard error calculations. Distinguish the spread among observations from uncertainty in the sample average.
# One East pickup order changes its rate by five points, equal to its observed lead. The simple independent-order standard error is only a rough guide near a boundary such as 19 successes out of 20. Shared shifts can introduce dependence.
#
# **Check yourself.** What would improve a bonus decision?
#
# **Reasoning.** Collect multiple comparable shifts, predefine the decision rule and report the size of each group. Avoid making a large reward hinge on one borderline classification.
# ## 16 · Show uncertainty for a proportion
#
# An interval for a success probability must respect the scale from zero to one. A Wilson interval adjusts the centre and width using the sample count. It is useful when a simple symmetric interval could extend beyond a valid probability. Here we use the usual 1.96 multiplier for a nominal 95% interval under independent trials.

# %%
z = 1.96
n = df.total
r = df.fast / n
denom = 1 + z * z / n
center = (r + z * z / (2 * n)) / denom
print(center.round(3))


# %%
half = z * np.sqrt(r * (1 - r) / n + z * z / (4 * n * n)) / denom
low = 100 * (center - half)
high = 100 * (center + half)
print(pd.DataFrame({"low": low, "high": high}).round(1))


# %%
fig, ax = plt.subplots(figsize=(7, 3))
ax.errorbar(
    df.pct, df.label, xerr=[df.pct - low, high - df.pct], fmt="o", capsize=4
)
ax.set(xlim=(0, 100), xlabel="Fast share (%) with Wilson intervals")
plt.tight_layout()
plt.show()

# ### Read the code
#
# **`errorbar`**  Supply uncertainty distances from the displayed coordinate. A two-row input can specify different lower and upper distances. Show the interval definition beside the graphic to distinguish variability of observations from uncertainty about an estimate.
# The smaller groups have substantial uncertainty. The interval centre can differ from the observed dot. Passing distances from the observed dot to the lower and upper limits keeps the plot faithful to both. These are individual group intervals, without adjustment for multiple comparisons.
#
# **Check yourself.** What if these are all orders from the particular day?
#
# **Reasoning.** The day’s recorded rate is known. The interval refers to a model for a broader process of similar orders. Specify that target before presenting it.
# ## 17 · Missing records and bounds
#
# Suppose five additional East orders have unknown outcomes. Rather than assume all behaved like recorded orders, calculate the most pessimistic and optimistic possible totals. Both include the five orders in the denominator. Only the optimistic numerator counts all five as fast.

# %%
missing = 5
print(100 * 67 / (100 + missing))


# %%
print(100 * (67 + missing) / (100 + missing))


# %%
print(100 * 67 / 100)

# Even if all five were fast, the revised overall East share would remain below 82%. This is a robustness argument about a specific missing-record scenario. It gives no reassurance about unrecorded West outcomes or a larger collection failure.
#
# **Check yourself.** What other information would matter for standardisation?
#
# **Reasoning.** The missing orders’ channels determine which within-channel rates and workload weights need revision.
# ## 18 · Aggregate across time carefully
#
# Imagine a second day with half as many orders at East. A daily average gives each day equal influence. A pooled result gives each order equal influence. The right estimator depends on whether the unit of comparison is an operating day or an arriving customer.

# %%
days = pd.DataFrame({"orders": [100, 50], "fast": [67, 45]})
days["pct"] = 100 * days.fast / days.orders
print(days)


# %%
print(days.pct.mean())


# %%
print(100 * days.fast.sum() / days.orders.sum())

# The average day records 78.5% fast orders. The pooled customer rate is about 74.7% because the lower-performing day has more traffic. Showing daily percentages without volumes hides this distinction.
#
# **Check yourself.** Could a trend improve while total service worsens?
#
# **Reasoning.** Changes in the relative traffic of high and low performing groups can reverse a pooled comparison. Show both the trajectory and the exposure counts.
# ## 19 · Test a different benchmark
#
# Management sets a target of 80% within every service. A gap in percentage points describes distance from the target. Translating the gap into whole orders tells an operations team how many conversions are required under the observed workload. Round the required number of successes upwards.

# %%
target = 0.8
required = np.ceil(target * df.total).astype(int)
print(required.tolist())

# ### Read the code
#
# **`ceil`**  The ceiling is the smallest integer at least as large as the input. An exact multiple stays unchanged. Test a value just above a whole boundary when a single missing unit could make a plan infeasible.
#
# **`astype`**  This conversion asks for a representation, not a cleaning strategy. A narrow integer type may discard fractional detail or overflow. Test both the range before conversion and a small round trip afterwards.

# %%
needed = (required - df.fast).clip(lower=0)
print(pd.DataFrame({"group": df.label, "extra_fast": needed}))

# ### Read the code
#
# **`clip`**  A value outside the supplied bounds is replaced by the nearest allowed boundary. Preserve an indicator for the values that changed. Capping implausible values can otherwise hide a source error or a genuinely important case.

# %%
print(needed.groupby(df.branch).sum())

# East dine-in needs sixteen additional fast orders. West dine-in needs six. Both pickup groups already exceed the target. East needs a larger absolute improvement despite a higher within-channel rate because it serves many more dine-in guests.
#
# **Check yourself.** Would reallocating customers from dine-in to pickup satisfy this rule?
#
# **Reasoning.** It could improve a pooled rate while leaving dine-in performance unchanged. Evaluate the stated channel-specific target directly.
# ## 20 · Model a capacity trade-off
#
# A service improvement programme can convert at most ten slow orders at each branch. Calculate how the cap interacts with the number of available slow orders. Assume the programme targets dine-in and that pickup performance remains unchanged. These are scenario assumptions, not observed effects.

# %%
dine = df[df.channel == "Dine-in"].set_index("branch")
print(dine.total - dine.fast)

# ### Read the code
#
# **`set_index`**  An index gives meaning to label-based selection. Verify uniqueness if you expect one row per label. A repeated index can legitimately return a table where a scalar or single record was expected.

# %%
gains = (dine.total - dine.fast).clip(upper=10)
print(gains)


# %%
print(100 * (branch.fast + gains) / branch.total)

# Both branches can recover ten orders under the scenario. That would bring East to 77% and West to 92%. West would need to convert every slow dine-in order, a demanding assumption. The same improvement in counts represents very different operational changes.
#
# **Check yourself.** What if only half of slow orders are recoverable?
#
# **Reasoning.** Apply that limit before the cap. East has 32 slow dine-in orders and can still reach ten. West can recover only five.
# ## 21 · Transfer to advertising
#
# Two campaigns run on mobile and desktop. Mobile visitors convert less often. One campaign gets most of its traffic from desktop. Recover all four conditional rates before comparing total conversions. Treat a visit as the denominator and one conversion as the success event.

# %%
ads = pd.DataFrame(
    {
        "campaign": ["A", "A", "B", "B"],
        "device": ["Mobile", "Desktop"] * 2,
        "visits": [900, 100, 100, 900],
        "orders": [45, 20, 4, 162],
    }
)
ads["rate"] = 100 * ads.orders / ads.visits
print(ads)


# %%
campaign = ads.groupby("campaign")[["visits", "orders"]].sum()
print(100 * campaign.orders / campaign.visits)


# %%
print(ads.pivot(index="device", columns="campaign", values="rate"))

# A converts 5% on mobile and 20% on desktop. B converts 4% and 18%. B still records the higher pooled rate because of its desktop-heavy audience. These data describe a composition problem in another setting.
#
# **Check yourself.** Can we conclude campaign A caused more sales?
#
# **Reasoning.** The audiences were not randomly allocated in the example. Device adjustment addresses only a recorded difference. Intent, geography and exposure may still differ.
# ## 22 · Compare economic value
#
# A higher conversion rate can be expensive to obtain. Introduce the contribution per order and traffic cost. Keep the same visit mix and compute net value per thousand visits so both campaigns are evaluated under the same opportunity and cost assumptions.

# %%
standard = ads.groupby("campaign").rate.mean()
print(standard)


# %%
value = 80
costs = pd.Series({"A": 9000, "B": 6000})
gross = 1000 * standard / 100 * value
print(gross)

# ### Read the code
#
# **`Series`**  A Series combines a one-dimensional sequence with an index. A comparison returns a labelled Boolean Series. Use matching row labels when applying it to another object or explicitly check the alignment first.

# %%
print(gross - costs)

# At equal device mix A produces 125 expected conversions and B 110. Their expected contributions before advertising cost are ₹10,000 and ₹8,800. After the assumed costs B leads by ₹1,600. The ranking changes because the objective now includes cost.
#
# **Check yourself.** Where would the two alternatives tie?
#
# **Reasoning.** A generates fifteen additional expected orders and costs ₹3,000 more. A common contribution of ₹200 per order would just cover that difference.
# ## 23 · Explain the reversal in one figure
#
# A useful comparison should let the reader move from the original claim to its explanation. Place observed rates beside channel rates and the common-mix calculation. Keep colours and axis ranges consistent. Use the labels to distinguish measured outcomes from hypothetical standardisation.

# %%
compact = pd.concat(
    [branch.pct.rename("Observed"), balanced.rename("Equal mix")], axis=1
)
print(compact)

# ### Read the code
#
# **`concat`**  Concatenation aligns the other axis by its labels. Check column names and types before stacking rows. A source identifier can distinguish original offsets after the combined table receives a new index.

# %%
print(pd.concat([compact.T, rates]))


# %%
fig, axes = plt.subplots(
    1, 3, figsize=(10, 3.6), sharey=True, layout="constrained"
)
compact["Observed"].plot.bar(ax=axes[0], color=list(palette.values()), rot=0)
rates.plot.bar(ax=axes[1], color=list(palette.values()), rot=0, legend=False)
compact["Equal mix"].plot.bar(
    ax=axes[2], color=list(palette.values()), rot=0
)
for ax, title in zip(axes, ["Actual orders", "Each channel", "Equal mix"]):
    ax.set(title=title, ylim=(0, 100), xlabel="")
axes[0].set_ylabel("Fast orders (%)")
axes[1].legend(loc="lower center", fontsize=8)
plt.show()

# The outside panels reverse the order of the bars. The central panel explains why. A short caption must also supply the actual channel weights so a reader can reproduce the observed rates. A numerical table supports readers who cannot distinguish the colours.
#
# **Check yourself.** What would an honest headline say?
#
# **Reasoning.** West served a larger share of its actual orders quickly. East had higher recorded rates in both channels. The conclusion depends on the policy being assessed.
# ## 24 · Specify an accountable decision
#
# A bonus policy must be understandable before a team earns it. Consider combining actual customer experience and a standardised comparison. The weight is a policy choice. Examine the point at which the preferred branch changes and decide whether a ranking is stable enough to justify a reward.

# %%
weights = np.array([0, 0.25, 0.5, 0.75, 1])
scores = pd.DataFrame(
    {w: w * branch.pct + (1 - w) * balanced for w in weights}
)
print(scores)

# ### Read the code
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.

# %%
print(scores.idxmax())


# %%
print(7.5 / (15 + 7.5))

# A weight of one third on actual performance makes the two scores tie. A larger weight favours West. Choosing the weight after seeing the results would let the analyst manufacture a preferred winner. Publish the scoring rule and minimum sample requirements before the next period.
#
# **Check yourself.** What would you measure in the next cycle?
#
# **Reasoning.** Record actual times, abandoned orders, staffing and channel volumes by shift. Review uncertainty and check that a fast-service incentive does not encourage staff to avoid complex orders.
# ## 25 · Shift the common workload
#
# A new airport outlet expects many pickup orders. Estimate the fast share if both branches served the same pickup fraction. Hold their observed pickup and dine-in rates fixed. Consider the two extreme scenarios before trying a realistic mix. The endpoints recover the original conditional rates.
#
# ### How to run the six experiments
#
# Start with the question and make a prediction on paper. In the reader, drag the slider to test it. For a keyboard alternative, focus the slider and press an arrow key. The Python version gives you the full calculation and the data behind the picture.
#
# Each block defines a small calculator called compare. The number in its name identifies the experiment. The input x stands for one proposed setting. The two expressions after return give the two results for that setting, in the same order as the table headings. Try calling the function with one number before reading the diagram.
#
# The supplied plotting code repeats this calculation over a list of settings. The range ends just before its upper bound. Zip gathers the first answers into one series and the second answers into another. The vertical dotted line marks the starting choice. Use the three printed rows to check the low, starting and high settings. The table below includes nearby points so you can spot a sudden change.
#
# **Predict first.** Set common pickup (%) to 90. Estimate east fast (%) and west fast (%) before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_1(x):
    return 60 + 0.35 * x, 50 + 0.40 * x


settings = list(range(0, 101, 5))
results = [compare_1(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 90, 100]:
    amount_a, amount_b = compare_1(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="East fast (%)", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="West fast (%)",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(90, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Common pickup (%)", title="Shift the common workload")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Common pickup (%) | East fast (%) | West fast (%) |
# |---:|---:|---:|
# | 0 | 60 | 50 |
# | 50 | 77.5 | 70 |
# | 85 | 89.75 | 84 |
# | 90 | 91.5 | 86 |
# | 95 | 93.25 | 88 |
# | 100 | 95 | 90 |
#
# Between settings 85 and 95, **east fast (%)** changes by +3.500 and **west fast (%)** by +4.000.
#
# Moving ten percentage points of workload to pickup adds 3.5 points in East and four in West. The lines approach without crossing on the feasible interval. The result depends on the assumption that teams maintain their within-channel rates at the new mix.
#
# **Check yourself.** What do you expect at the airport?
#
# **Reasoning.** At ninety percent pickup East would score 91.5% and West 86%. These are standardised scenarios. A new layout and customer population could change the rates themselves.
# ## 26 · Reconstruct an overall reversal
#
# Keep East at its actual mix. Vary only the share of pickup orders at West. The challenge is to locate the first mix at which West overtakes East overall even though its conditional rates remain lower in both service channels.
#
# **Predict first.** Set west pickup (%) to 80. Estimate east actual (%) and west projected (%) before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_2(x):
    return 67, 50 + 0.4 * x


settings = list(range(0, 101, 1))
results = [compare_2(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 80, 100]:
    amount_a, amount_b = compare_2(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="East actual (%)", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="West projected (%)",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(80, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="West pickup (%)", title="Reconstruct an overall reversal")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | West pickup (%) | East actual (%) | West projected (%) |
# |---:|---:|---:|
# | 0 | 67 | 50 |
# | 50 | 67 | 70 |
# | 79 | 67 | 81.6 |
# | 80 | 67 | 82 |
# | 81 | 67 | 82.4 |
# | 100 | 67 | 90 |
#
# Between settings 79 and 81, **east actual (%)** changes by +0.000 and **west projected (%)** by +0.800.
#
# West begins at the dine-in rate of 50%. Each percentage point transferred to pickup adds 0.4 points. At 42.5% pickup the two overall rates would coincide. For whole percentages 43 is the first value above the East rate. This is how case mix creates a reversal.
#
# **Check yourself.** Which result is unchanged while you move the slider?
#
# **Reasoning.** The two within-service differences remain ten and five points. Changing composition changes the pooled rate without improving a single service process.
# ## 27 · Test the visual baseline
#
# Two bars represent observed service rates of 67% and 82%. Start them at different possible common baselines. Track the visible length in percentage points. The actual values stay fixed. Watch how much larger the West bar appears relative to the East bar.
#
# **Predict first.** Set axis baseline (%) to 60. Estimate visible east length and visible west length before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_3(x):
    return 67 - x, 82 - x


settings = list(range(0, 66, 1))
results = [compare_3(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 60, 65]:
    amount_a, amount_b = compare_3(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings,
    first_series,
    label="Visible East length",
    color="#006b62",
    lw=2.5,
)
ax.plot(
    settings,
    second_series,
    label="Visible West length",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(60, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Axis baseline (%)", title="Test the visual baseline")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Axis baseline (%) | Visible East length | Visible West length |
# |---:|---:|---:|
# | 0 | 67 | 82 |
# | 33 | 34 | 49 |
# | 59 | 8 | 23 |
# | 60 | 7 | 22 |
# | 61 | 6 | 21 |
# | 65 | 2 | 17 |
#
# Between settings 59 and 61, **visible east length** changes by -2.000 and **visible west length** by -2.000.
#
# The numeric difference remains fifteen. At baseline sixty, the ratio of visible lengths is twenty-two divided by seven. The apparent visual advantage is much larger than the underlying rate ratio. This is why length-based comparisons normally need a meaningful zero.
#
# **Check yourself.** How can you inspect a fifteen-point gap accurately without misleading lengths?
#
# **Reasoning.** Use a labelled dot plot with a clearly marked scale, or label the values directly. Give the zero-based view somewhere in the report.
# ## 28 · Ask how many orders must improve
#
# The director proposes a common dine-in target. Keep observed traffic fixed and calculate the minimum number of currently slow orders that would need to become fast. Integer arithmetic avoids rounding below the target when it falls between two feasible counts.
#
# **Predict first.** Set target fast (%) to 80. Estimate east conversions and west conversions before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_4(x):
    return max(0, (80 * x + 99) // 100 - 48), max(
        0, (20 * x + 99) // 100 - 10
    )


settings = list(range(50, 101, 1))
results = [compare_4(v) for v in settings]
first_series, second_series = zip(*results)
for v in [50, 80, 100]:
    amount_a, amount_b = compare_4(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="East conversions", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="West conversions",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(80, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Target fast (%)", title="Ask how many orders must improve")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Target fast (%) | East conversions | West conversions |
# |---:|---:|---:|
# | 50 | 0 | 0 |
# | 75 | 12 | 5 |
# | 79 | 16 | 6 |
# | 80 | 16 | 6 |
# | 81 | 17 | 7 |
# | 100 | 32 | 10 |
#
# Between settings 79 and 81, **east conversions** changes by +1.000 and **west conversions** by +1.000.
#
# East handles eighty dine-in orders. Each improvement changes the rate by 1.25 points. West handles twenty, so one order moves the rate five points. The two series have different step widths despite the common target. A manager should see both the target and the actual operational workload.
#
# **Check yourself.** What happens at 81%?
#
# **Reasoning.** East requires 65 fast orders and West 17. Subtract the current counts to obtain seventeen and seven conversions. An 80% rule would require one fewer in each branch.
# ## 29 · Value the advertising mix
#
# Use a common share of desktop traffic for campaigns A and B. Under the recorded device-specific conversion rates, one thousand visits yield expected order counts. Multiply them by ₹80 contribution and deduct advertising charges of ₹9,000 and ₹6,000. The unit is net rupees per thousand visits.
#
# **Predict first.** Set desktop share (%) to 50. Estimate campaign a and campaign b before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_5(x):
    return (50 + 1.5 * x) * 80 - 9000, (40 + 1.4 * x) * 80 - 6000


settings = list(range(0, 101, 5))
results = [compare_5(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 50, 100]:
    amount_a, amount_b = compare_5(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Campaign A", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="Campaign B",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(50, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Desktop share (%)", title="Value the advertising mix")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Desktop share (%) | Campaign A | Campaign B |
# |---:|---:|---:|
# | 0 | -5,000 | -2,800 |
# | 45 | 400 | 2,240 |
# | 50 | 1,000 | 2,800 |
# | 55 | 1,600 | 3,360 |
# | 100 | 7,000 | 8,400 |
#
# Between settings 45 and 55, **campaign a** changes by +1,200.000 and **campaign b** by +1,120.000.
#
# Campaign A gains more orders per point of desktop share. At equal mix it still earns less after the higher cost. Negative net values mean that expected contribution fails to cover the campaign fee. The comparison assumes the extra sales would not otherwise occur.
#
# **Check yourself.** Could A catch up by changing only the common traffic mix?
#
# **Reasoning.** The maximum order advantage is twenty on a completely desktop audience. That is worth ₹1,600, below the ₹3,000 fee difference. A would need a change in another assumption.
# ## 30 · Set a transparent bonus weight
#
# The chain wants to reward actual customer experience and performance under equal workload. Blend the two numbers using a policy weight on recorded experience. The remaining weight goes to the equal-mix comparison. Try assigning the weights before revealing which branch they favour.
#
# **Predict first.** Set weight on observed (%) to 50. Estimate east score and west score before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_6(x):
    return 77.5 - 0.105 * x, 70 + 0.12 * x


settings = list(range(0, 101, 1))
results = [compare_6(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 50, 100]:
    amount_a, amount_b = compare_6(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="East score", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="West score",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(50, color="#a24a11", lw=1, ls=":")
ax.set(
    xlabel="Weight on observed (%)", title="Set a transparent bonus weight"
)
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Weight on observed (%) | East score | West score |
# |---:|---:|---:|
# | 0 | 77.5 | 70 |
# | 49 | 72.355 | 75.88 |
# | 50 | 72.25 | 76 |
# | 51 | 72.145 | 76.12 |
# | 100 | 67 | 82 |
#
# Between settings 49 and 51, **east score** changes by -0.210 and **west score** by +0.240.
#
# At zero the scores are standardised. At one hundred they equal observed performance. The lines cross at a weight of one third. A score that changes the winner at this point is a value judgement about priorities. Explain that choice openly to both teams.
#
# **Check yourself.** How could a manager avoid an unstable all-or-nothing award?
#
# **Reasoning.** Publish both dimensions, establish minimum service levels and specify a decision rule for small differences. Review sampling uncertainty before attaching a financial consequence.
# ## 31 · Classroom case
#
# Which branch is really faster?
# ### Choose a chart that answers the decision
#
# A manager choosing whom to reward needs comparable rates. A staffing manager may need raw volumes instead. Label the population before choosing the visual. For category totals, aligned bars let the eye compare lengths easily. Start bars at zero because length encodes magnitude. A time series uses position and sequence, so a labelled narrower range can be useful.
#
# ### Understand the hidden weights
#
# Imagine drawing a random order from East. Its probability of being pickup is the proportion of East orders that are pickup. Its probability of being fast depends both on the channel it comes from and on how well East serves that channel. To get the overall rate, multiply each within-channel rate by the channel’s share and add.
#
# East has 20 pickup and 80 dine-in orders. The contribution from pickup is 0.20 × 0.95 = 0.19 and that from dine-in is 0.80 × 0.60 = 0.48. Together they give 0.67. Repeating with West’s own mix changes both the performance figures and the weights. That is why the overall comparison cannot isolate service quality under equal workloads.
#
# **Design test.** Draw two bars for each channel using the same vertical scale, branch colours and order throughout. Then write two titles, one for a guest choosing where to eat in and one for a manager planning next month’s actual throughput. The first can compare dine-in alone. The second requires a forecast of the future mix.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.DataFrame({"branch":["East","East","West","West"],
                   "channel":["Pickup","Dine-in"]*2,
                   "total":[20,80,80,20], "fast":[19,48,72,10]})
print(df.head().to_string(index=False))

# ### Recreate the leaderboard
# A rate needs a numerator and denominator from the same population. Add counts before dividing. The simple average of percentages gives tiny channels too much influence.

# %%
totals = df.groupby("branch")[["fast","total"]].sum()
overall = totals.fast / totals.total
print(totals, overall)

# West wins 82% to 67%. Before awarding a bonus, ask what each branch actually handled.
# ### Rebuild the common mix
#
# |Branch|Pickup per 100|Dine-in per 100|Expected fast of 200|
# |---|---|---|---|
# |East|95|60|155|
# |West|90|50|140|
#
# Both branches now receive exactly 100 orders of each type. Divide the last column by 200 to obtain comparable rates.
# ### Separate the order types
# A pivot puts branches in columns so that each row compares the same service channel. Consistent axes expose the reversal.

# %%
df["rate"] = df.fast / df.total
rates = df.pivot(index="channel",columns="branch",values="rate")
print(rates)
fig, axes = plt.subplots(1,2,figsize=(9,4),sharey=True)
overall.plot.bar(ax=axes[0],color=["#0072B2","#D55E00"],rot=0)
rates.plot.bar(ax=axes[1],color=["#0072B2","#D55E00"],rot=0)
axes[0].set(ylabel="Fraction within five minutes",ylim=(0,1),title="Observed mix")
axes[1].set_title("Compare within channel")
plt.tight_layout()
plt.show()

# East wins within both channels, yet handles mostly slower dine-in orders. This is Simpson’s paradox. The aggregate and conditional comparisons answer different questions.
# ### Give both branches the same workload
# Standardise using 50% pickup and 50% dine-in. A weighted average multiplies each channel rate by its assumed share. Shares must sum to one.

# %%
pickup = .5
adjusted = pickup*rates.loc["Pickup"] + (1-pickup)*rates.loc["Dine-in"]
print((100*adjusted).round(1))

# At equal mix, East leads 77.5% to 70%. This projection assumes channel performance would hold under the new load. More pickup orders could change the queue itself.
# ### In class · 15 minutes
# Design a fair bonus policy for an airport outlet with 90% pickup orders. Contrast observed and standardised rates in a single chart. Annotate the denominator, channel mix and one limitation.
#
# **Exit question** · How can West win overall? Choose between “West gets more fast-channel orders” and “East loses every channel”. Defend your answer before checking the interactive reader.
# ## 32 · Independent assignment
#
# An airport site expects 90% pickup. Show the projection for both branches beside observed performance. Calculate the award under each rule and identify one operational reason to doubt the projection.
#
# Include your code, a small evidence table and a two-sentence decision. State the assumption that would most change your answer.
#
# **Discussion.** Which benchmark would you specify before seeing the branch totals?
# ### Worked solution

# %%
import pandas as pd

report = pd.DataFrame(
    {
        "observed": [67, 82],
        "airport": [0.9 * 95 + 0.1 * 60, 0.9 * 90 + 0.1 * 50],
    },
    index=["East", "West"],
)
print(report)
print(report.idxmax())

# East is projected at 91.5% and West at 86%. West leads in the actual mix. A bonus tied to current customer experience and a bonus for meeting a future site specification are different policies. Pickup performance could fall when kitchen capacity becomes shared across more takeaway orders.
# ### Method index
#
# |Name|First explained in|
# |---|---|
# |`all`|02 · Choose a meaningful denominator|
# |`allclose`|08 · Display the mix|
# |`any`|04 · Compare like services|
# |`array`|24 · Specify an accountable decision|
# |`assert`|02 · Choose a meaningful denominator|
# |`astype`|19 · Test a different benchmark|
# |`bar`|06 · Draw the apparent winner|
# |`bar_label`|06 · Draw the apparent winner|
# |`barh`|08 · Display the mix|
# |`between`|02 · Choose a meaningful denominator|
# |`ceil`|19 · Test a different benchmark|
# |`clip`|19 · Test a different benchmark|
# |`concat`|23 · Explain the reversal in one figure|
# |`DataFrame`|01 · Read the claim before the chart|
# |`diff`|08 · Display the mix|
# |`duplicated`|04 · Compare like services|
# |`errorbar`|16 · Show uncertainty for a proportion|
# |`groupby`|01 · Read the claim before the chart|
# |`import`|01 · Read the claim before the chart|
# |`items`|12 · A dot plot for small gaps|
# |`legend`|07 · Use direct comparisons|
# |`linspace`|10 · Vary the scenario|
# |`list`|06 · Draw the apparent winner|
# |`map`|14 · Separate rate from volume|
# |`max`|10 · Vary the scenario|
# |`mean`|03 · Compare actual customers|
# |`min`|10 · Vary the scenario|
# |`pivot`|04 · Compare like services|
# |`plot`|10 · Vary the scenario|
# |`print`|01 · Read the claim before the chart|
# |`scatter`|12 · A dot plot for small gaps|
# |`Series`|22 · Compare economic value|
# |`set`|06 · Draw the apparent winner|
# |`set_index`|20 · Model a capacity trade-off|
# |`size`|01 · Read the claim before the chart|
# |`sqrt`|15 · Recognise sampling noise|
# |`subplots`|06 · Draw the apparent winner|
# |`sum`|01 · Read the claim before the chart|
# |`transform`|05 · Expose the weights|
# |`zip`|13 · Audit a truncated axis|
