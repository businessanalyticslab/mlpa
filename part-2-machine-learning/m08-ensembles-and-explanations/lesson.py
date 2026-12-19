# Python cell script · M08 · Forests, boosting and importance
# https://businessanalyticslab.github.io/mlpa/guides/M08.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M08.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m08-ensembles-and-explanations/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m08-ensembles-and-explanations/practice.ipynb)
# # M08 · Forests, boosting and importance
#
# A vendor offers one hundred decision trees. The existing team uses one. Your procurement brief must explain which errors the extra trees can repair and which they might repeat together.
#
# ### What you will decide
#
# Shared blind spots survive a vote. Improvements in ranking need to be compared with support cost and delay.
#
# |Question|Case definition|
# |---|---|
# |What does one observation represent?|One hotel booking|
# |What do we want to learn?|Cancellation|
# |What information must stay outside the inputs?|Outcome recorded after service|
# |What happens after scoring?|Select a scoring service|
#
# **Make a first call.** Write the action you would authorise today and one piece of evidence that could change it. Keep the note until the final briefing. If you work in a team, ask one person to represent the customer, another to defend the budget and a third to check how the evidence was collected.
#
# ### Choose a path
#
# |Session|Activity|Your output|
# |---|---|---|
# |1 · See the model|Explore the first 6 visual explanations|A sketch and a prediction in your own words|
# |2 · Change the setting|Move the method into the cinema case|A decision with a numerical comparison|
# |3 · Check the reasoning|Run the worked lab and compare with M07|A reproducible test and a limitation|
# |4 · Defend the decision|Complete the independent brief and practice file|A short recommendation for management|
#
# Start with the pictures. Move the controls in the [interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M08.html), inspect a surprising result and try the question before opening its answer. In Colab run the cells from the beginning. Each case starts a fresh analysis and can reuse names from the previous one. In Spyder use the cell markers in the [Python file](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m08-ensembles-and-explanations/lesson.py). The saved tables are a reference for checking your own run. Randomised fits, runtime measurements and small numerical details can vary across installations.
#
# [Open the classroom simulation and quiz](https://businessanalyticslab.github.io/mlpa/#M08/lab)
# ### A vote with shared notes
#
# Give three analysts the same incomplete booking record. Tell all three that a missing lead time means zero days. Collect their independent estimates. Now reveal that the booking was made three months ahead. Ask whether another hundred votes would have corrected the feed.
#
# **Check yourself.** What should we notice?
#
# **Reasoning.** A committee can reduce individual quirks and still reproduce one shared measurement error. Repeat with differently sampled histories and compare where disagreement appears. Distinguish variation across the analysts from an error built into every analyst’s input.
#
# [Watch the narrated walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M08.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m08)
# ## 01 · Open the case file
# Our working file is [bookings.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv). One row represents **one hotel booking**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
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

# **Review decision.** Reserve outcome recorded after service for the appropriate later audit. Name a field that would become unreliable if the source software changed. Who should be notified before the next prediction?
# ## 03 · Build a panel of imperfect forecasters
# Ask five analysts to draw 600 reservation cards with replacement from a box of 600. A card can appear several times while another stays in the box. Each bootstrap sample gives a tree a slightly different training history. On average a large bootstrap sample contains about 63 percent distinct observations. The probability of missing one specific card is (1−1/n) raised to n.

# %%
X = df[["lead", "prepaid", "nights"]][:600]
y = df.cancelled[:600]
V = df[X.columns][600:800]
v = df.cancelled[600:800]
rng = np.random.default_rng(8)
bags = [rng.integers(0, 600, 600) for i in range(8)]
sizes = np.array([len(set(b)) for b in bags])
view = pd.DataFrame(
    {"Distinct": sizes, "Left out": 600 - sizes}, index=range(1, 9)
)
view.index.name = "Sample"
view.columns.name = "Original cards"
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
# At **1** on the sample axis, read **Distinct** as 379 and **Left out** as 221.
#
# Out-of-bag rows can evaluate trees that did not train on them. They do not substitute for a later period when guest behaviour changes. Resampling a tiny or biased dataset cannot create new kinds of guests.
# ### Check the calculation
#
# Locate the first observation by position. Check the units before interpreting its values.

# %%
print(view.iloc[0].round(4))

# ### Method notes
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.
# **Check yourself.** How many times can a guest be drawn?
#
# **Reasoning.** Anywhere from zero to the full sample size, although extreme repetitions are very unlikely.
# ## 04 · Average noisy opinions
# Bagging fits models independently on different samples and averages predictions. If their mistakes differ, some cancel. When all trees lean the same way, averaging leaves the shared error. Compare predictions for identical validation guests across eight shallow trees. Follow one guest vertically through the panel.

# %%
from sklearn.tree import DecisionTreeClassifier

trees = [
    DecisionTreeClassifier(max_depth=4, random_state=i).fit(
        X.iloc[b], y.iloc[b]
    )
    for i, b in enumerate(bags)
]
votes = np.array([t.predict_proba(V)[:, 1] for t in trees])
view = pd.DataFrame(
    votes[:, :3],
    columns=["Guest A", "Guest B", "Guest C"],
    index=range(1, 9),
)
print(votes.mean(axis=0)[:3])
view.index.name = "Tree"
view.columns.name = "Estimated cancellation risk"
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
# At **8** on the tree axis, read **Guest A** as 0.1515 and **Guest B** as 0.7333.
#
# Averaging probabilities retains confidence information that a hard majority vote discards. Disagreement can identify records worth a second look. Agreement does not rule out a shared blind spot.
# ### Check the calculation
#
# Inspect the range of the displayed values in each column. The minimum and maximum may belong to different rows.

# %%
display(view.agg(['min','max']).round(4))

# ### Method notes
#
# **`DecisionTreeClassifier`**  At each node candidate splits compete to reduce label impurity. max_depth limits how long the longest interview may become. min_samples_leaf protects against conclusions supported by too few training examples. A leaf frequency is a coarse probability and can be unstable near a boundary. Inspect a few complete paths.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`enumerate`**  This iterator supplies a counter and an item on each pass. A chosen starting number affects the displayed counter, leaving the underlying sequence positions unchanged. Use it to attach line numbers to an exception report.
#
# **`predict_proba`**  One incoming row produces one row of class probabilities. Look up the ordering in classes_. The slice [:, 1] keeps the second column for every row. It represents the positive event here because the classes are ordered zero then one. A score needs calibration evidence before using it to provision rooms or staff.
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** Would eight identical trees help?
#
# **Reasoning.** They would return exactly the same answer as one tree.
# ## 05 · Force a different question
# A random forest combines bootstrapped rows with a random subset of candidate features at each split. If lead time dominates every tree, hiding it at some nodes encourages other patterns. Trees may become weaker individually and less correlated collectively. Compare using one candidate with allowing all three.

# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss

sizes = [1, 5, 10, 25, 50, 100]


def forest(n, f):
    return RandomForestClassifier(
        n_estimators=n,
        max_features=f,
        min_samples_leaf=8,
        random_state=17,
        n_jobs=1,
    ).fit(X, y)


view = pd.DataFrame(
    {
        str(f)
        + " candidates": [
            log_loss(v, forest(n, f).predict_proba(V)) for n in sizes
        ]
        for f in [1, 3]
    },
    index=sizes,
)
view.index.name = "Trees"
view.columns.name = "Validation log loss"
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
# At **1** on the trees axis, read **1 candidates** as 1.3946 and **3 candidates** as 1.0854.
#
# The early trees often make the largest difference. Small fluctuations do not justify hunting for a magic count. Extra trees require storage and inference time. Keep the seed fixed while studying this comparison.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# ### Method notes
#
# **`RandomForestClassifier`**  n_estimators counts decision trees. With the usual bootstrap setting, a tree sees a sample drawn with replacement. Candidate predictors are also sampled during splitting. The forest averages tree-level class probabilities. Increasing the count can stabilise this average while increasing memory and time per request.
#
# **`log_loss`**  The metric reads the probability assigned to the observed outcome. It averages negative log probabilities, so lower is preferable. A confident prediction in the wrong direction can dominate many mild errors. Supply the probability matrix in the correct class order, not hard labels.
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** Does feature sampling remove an input forever?
#
# **Reasoning.** It restricts a particular split. The feature can return at another node.
# ## 06 · Improve one correction at a time
# Boosting builds a sequence. Start with a common prediction, identify where the current model needs correction and fit a small tree to that signal. For squared error this signal is the residual. For logistic loss the direction depends on the difference between outcome and current probability. The learning rate controls how much of each update survives.

# %%
from sklearn.ensemble import GradientBoostingClassifier


def curve(rate):
    m = GradientBoostingClassifier(
        learning_rate=rate, n_estimators=100, max_depth=2, random_state=1
    ).fit(X, y)
    return [
        log_loss(v, p)
        for i, p in enumerate(m.staged_predict_proba(V), 1)
        if i % 10 == 0
    ]


view = pd.DataFrame(
    {str(r): curve(r) for r in [0.02, 0.1, 0.5]}, index=range(10, 101, 10)
)
view.index.name = "Rounds"
view.columns.name = "Validation log loss"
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
# At **100** on the rounds axis, read **0.02** as 0.5157 and **0.1** as 0.525.
#
# A fast learner can make an impressive start and then fit noise. Select the number of rounds with the learning rate. Independent forest trees can be fitted concurrently. A boosting stage needs its predecessors.
# ### Check the calculation
#
# Inspect the last two rows. These are selected by position. Check how the source table was ordered before treating them as the latest observations.

# %%
display(view.tail(2).round(3))

# **Check yourself.** Why might tiny steps lose in this chart?
#
# **Reasoning.** The budget of one hundred rounds may end before the model learns enough.
# ## 07 · Ask what the model relies on
# Permutation importance scrambles one feature among validation guests while leaving other columns alone. If performance deteriorates, the model relied on its original alignment. Repeat the shuffle to see chance variation. Correlated features may cover for one another. Shuffling can also create unlikely combinations.

# %%
from sklearn.inspection import permutation_importance

f = forest(80, 1)
imp = permutation_importance(
    f, V, v, n_repeats=10, random_state=5, scoring="neg_log_loss"
)
view = pd.DataFrame(
    {
        "Mean increase": imp.importances_mean,
        "Shuffle SD": imp.importances_std,
    },
    index=X.columns,
)
view.index.name = "Scrambled input"
view.columns.name = "Change in log loss"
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
# At **prepaid** on the scrambled input axis, read **Mean increase** as 0.0203 and **Shuffle SD** as 0.0119.
#
# The spread refers to repeated shuffles of this fixed validation file. Importance concerns this fitted forest. It cannot establish how changing a booking policy will affect behaviour.
# ### Check the calculation
#
# Read the simple column averages. Each plotted row receives equal weight regardless of how many observations it represents.

# %%
print(view.mean().round(4))

# **Check yourself.** Should a high-importance input automatically become a marketing lever?
#
# **Reasoning.** No. Advance notice can be predictive without being practically or causally controllable.
# ## 08 · Pay for complexity
# The business may score one booking at a time on a shared machine. Benchmark repeated scoring of one row after a warm-up. Separate inference time from training cost. A faster model with slightly higher loss can still meet the decision requirement if the alternative delays every customer.

# %%
from time import perf_counter


def latency(n):
    model = forest(n, 1)
    row = V.iloc[[0]]
    model.predict(row)
    times = []
    for _ in range(12):
        start = perf_counter()
        model.predict_proba(row)
        times.append(1000 * (perf_counter() - start))
    return np.median(times), np.max(times)


view = pd.DataFrame(
    [latency(n) for n in sizes],
    index=sizes,
    columns=["Median", "Slowest observed"],
)
view.index.name = "Trees"
view.columns.name = "Local milliseconds"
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
# At **1** on the trees axis, read **Median** as 0.5678 and **Slowest observed** as 0.687.
#
# These times belong to a particular computer and run. The maximum of twelve calls is a demonstration, not a production guarantee. Include network, feature retrieval and concurrent users before signing a service commitment.
# ### Check the calculation
#
# Look at the last row in isolation and reconstruct its position on the chart.

# %%
print(view.iloc[-1].round(4))

# ### Method notes
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.
#
# **`median`**  Sort the measurements first. For an odd count the middle observation determines the result. For an even count average the central pair. The median can resist an extreme value while still changing when many observations move together.
# **Check yourself.** How would a nightly campaign change this test?
#
# **Reasoning.** Measure throughput on a realistic batch rather than single-row latency.
# ## 09 · Compare the same observations
# The forest comparison fixes the minimum leaf size and candidate feature count. Compare the probability estimates for a single bootstrapped tree with the average over eighty.
#
# The unit on the report is **squared probability error**. Call the current arrangement A and the proposed alternative B. Lower cost is better. To compare them fairly, retain both outcomes on the same row. An easy case should help both methods, and a difficult case should challenge both. Comparing A on an ordinary Monday and B during a disruption would mix a change of method with a change of workload.
#
# We will subtract B from A. A positive number means the proposed change saves something. A negative number means it makes this case worse. This convention is easy to reverse by accident, so check the first observation by hand before showing the result to a manager.

# %%
d = df.iloc[600:800]
first = forest(1, 1).predict_proba(V)[:, 1]
many = forest(80, 1).predict_proba(V)[:, 1]
before_cost = np.asarray((v - first) ** 2, dtype=float)
after_cost = np.asarray((v - many) ** 2, dtype=float)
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

# The first tree is itself a random sample. Another seed could make it look better or worse. A procurement report should repeat this comparison across seeds and include serving time. Try covering the totals and reading only the three bars. What conclusion would you draw? Now recover the sizes of gains and losses. Explain why a majority vote over cases need not agree with the total saving.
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
ax.set_xlabel("Mean saving in squared probability error")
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
# Compare a single random tree and a forest for assigning backup staff. Determine whether adding trees can rescue a missing signal about changing audience preferences. The venue runs one screening of each of three film categories every day. Each auditorium has 160 seats. The manager must plan before the doors open. Advance reservations, posted ticket price, a pre-show rating and weekend status are available. Final occupancy is the answer. The busy flag is calculated from that answer at 110 seats. Both would leak the future if used as predictors.

# %%
cin = load_table("cinema")

features = pd.get_dummies(
    cin[["advance", "price", "rating", "weekend", "film"]], dtype=float
)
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
# **`get_dummies`**  A text category becomes a collection of indicator columns. The cinema programme is predeclared as Comedy, Family and Thriller throughout the simulation. In a live pipeline fit an encoder on training records and define an explicit response to a category outside the approved catalogue.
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

# ### Method notes
#
# **`map`**  A dictionary mapping replaces each known input with its associated output and typically yields a missing value for an absent key. List the unmapped source values before using the result as a grouping variable.
# **Check yourself.** Can the weekly averages agree while every individual forecast is wrong?
#
# **Reasoning.** Yes. High and low errors can offset. Rearranging predictions across shows preserves the weekly mean.
# ## 15 · Rehearse the settings
# Change one choice at a time. Here that choice is number of trees. Each candidate receives the same training examples and the same rehearsal dates. A fresh estimator prevents information from one trial spilling into the next. Square the difference between probability and the zero-or-one busy flag. This Brier score rewards honest probability estimates. A prediction of 0.8 costs 0.04 when the room is busy and 0.64 otherwise.

# %%
from sklearn.ensemble import RandomForestClassifier


def screen(v):
    model = RandomForestClassifier(
        n_estimators=v, min_samples_leaf=6, random_state=2
    )
    model.fit(features[build], truth[build])
    p = pd.Series(model.predict_proba(features)[:, 1], index=cin.index)
    cost = (truth - p) ** 2
    return model, p, cost


grid = [1, 5, 10, 20, 50, 100]
trials = []
for v in grid:
    fitted, p, errors = screen(v)
    trials.append([errors[build].mean(), errors[review].mean()])
view = pd.DataFrame(
    trials, index=list(map(str, grid)), columns=["Training", "Rehearsal"]
)
print("Lowest rehearsal value", view.Rehearsal.idxmin())
view.index.name = "Number of trees"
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
# At **100** on the number of trees axis, read **Training** as 0.063 and **Rehearsal** as 0.0815.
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
# The venue proposes number of trees of 50 as a fixed demonstration policy. It was specified before ranking the candidates and need not win the rehearsal. Keep that proposal unchanged for the audit. First read six consecutive shows. Identify the largest disagreement and explain what a manager would have seen at the time. A record number is an identifier here. It carries no legitimate information about popularity.

# %%
v = 50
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
# At **381** on the record axis, read **Chance of a crowd** as 0.0644 and **Observed** as 0.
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
# At **Comedy** on the programme axis, read **Simple** as 0.1682 and **Candidate** as 0.1077.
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
# At **6** on the shortfall multiplier axis, read **Simple** as 180 and **Candidate** as 191.4286.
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
# At **1** on the week removed axis, read **With one week removed** as 0.066 and **Full period** as 0.058.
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
# ## 20 · Worked lab · Forests, boosting and importance
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### Why combine several imperfect trees?
#
# A small change in the bookings used for training can change a tree’s first split. That redirects every later question. If several trees make different mistakes, their average may be more stable. If they all depend on the same leaked field or unrepresentative sample, averaging preserves that problem.
#
# ### Bagging and the random forest
#
# Take a training set of 600 rows. Draw 600 times with replacement. Some bookings appear repeatedly and others are absent. Fit one tree to this bootstrap sample. Draw a new sample and train another. A particular row has probability (599/600) raised to 600 of never being drawn, roughly 37%. Predictions from trees that did not see that row can form an out-of-bag check when the sampling assumptions are appropriate.
#
# Random forests introduce a second source of diversity. At each split, consider a random subset of predictors. If lead time dominates the hotel data, this gives deposit and length of stay a chance to reveal additional structure. The class probabilities of the fitted trees are averaged. Adding more trees can stabilise that average, with diminishing returns. Leaf size still matters.
#
# ### Boosting works in sequence
#
# Start with one prediction for everybody. In squared-error regression, if a model predicts 25 minutes for a trip that takes 32, the remaining error is +7. A new shallow tree learns a correction for similar trips. If it suggests +5 and the learning rate is 0.2, update the prediction to 26. Repeat using errors from the updated model.
#
# For cancellation classification the corrections operate on scores. With logistic loss, a useful direction for a row is outcome minus predicted probability. A guest who cancelled despite a predicted risk of 0.10 supplies a signal of +0.90. A guest who stayed with the same prediction supplies −0.10. A tree groups similar signals, then the algorithm adjusts leaf contributions to improve the loss. Small steps usually require more rounds. Too many can fit noise.
#
# ### Choose a model the hotel can support
#
# Compare on identical folds. Report cost at an agreed policy, variability and prediction time. The lab records cross-validation runtime, which includes fitting. That is different from how long the booking screen waits for a single score. Measure both before making a service promise.
#
# **Interpretation check.** If shuffling prepaid status barely changes performance, ask whether another input substitutes for it. A permutation score measures how a fitted model uses a column given the other columns. It cannot predict how guests would behave if the hotel changed its deposit policy.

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

# ### 01 / Choose competitors
# A random forest trains trees on resampled observations and random subsets of features, then averages predictions. Gradient boosting builds a sequence of small trees. Each new tree follows the loss gradient to repair the ensemble’s current errors. Learning rate controls the size of each correction.

# %%
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix
from time import perf_counter
X = df[["lead","prepaid","nights"]].iloc[:800]
y = df.cancelled.iloc[:800]
models = {"Tree":DecisionTreeClassifier(max_depth=3,random_state=8),
          "Forest":RandomForestClassifier(n_estimators=80,min_samples_leaf=8,random_state=8),
          "Boost":GradientBoostingClassifier(n_estimators=60,max_depth=2,random_state=8)}
folds = list(StratifiedKFold(5,shuffle=True,random_state=8).split(X,y))
print([len(test) for train,test in folds])

# ### Compare ensemble mechanisms
#
# |Step|Forest|Boosting|
# |---|---|---|
# |First|Fit a resampled tree|Start from a constant score|
# |Next|Fit another randomised tree|Reduce the current loss|
# |Predict|Average class probabilities|Add corrections then transform|
#
# Averaging the votes 0.2, 0.7, 0.9 gives 0.6. In boosting a score of 0.2 plus a correction of 0.7 at learning rate 0.1 becomes 0.27 before the probability transformation.
# ### 02 / Compare like with like
# Every row gets one prediction from a model trained without it. A missed cancellation costs ₹120 and a false alert costs ₹40 in this illustrative comparison. All candidates use their default classification threshold. Timings depend on your machine.

# %%
rows = []
for name,model in models.items():
    start = perf_counter()
    p = cross_val_predict(model,X,y,cv=folds)
    tn,fp,fn,tp = confusion_matrix(y,p).ravel()
    rows.append([name,fp,fn,40*fp+120*fn,round(perf_counter()-start,3)])
scores = pd.DataFrame(rows,columns=["name","FP","FN","INR","seconds"])
print(scores)

# ### 03 / Challenge the winning model
# Permutation importance shuffles one feature and measures how much predictive quality falls. Here we inspect average precision on the last 200 bookings. This metric summarises ranking across thresholds. It differs from the fixed-threshold cost used to choose a candidate.

# %%
from sklearn.inspection import permutation_importance
winner = models[scores.loc[scores.INR.idxmin(),"name"]].fit(X,y)
test = df.iloc[800:]
imp = permutation_importance(winner,test[X.columns],test.cancelled,
    scoring="average_precision",n_repeats=15,random_state=8)
plt.barh(X.columns,imp.importances_mean,xerr=imp.importances_std)
plt.xlabel("Drop in average precision after shuffling")
plt.title("Which signals does the selected model rely on?")
plt.tight_layout()
plt.show()
print("Final accuracy",winner.score(test[X.columns],test.cancelled))

# Correlated inputs can replace one another, shrinking their individual importance. A large bar identifies predictive reliance. It cannot tell management what would happen if a deposit policy changed.
# ### Reading the result
# Boosting has the lowest illustrative cost, ₹20,360. Its ₹1,080 advantage over the tree depends on the error prices.
# ### In class · 15 minutes
# Repeat cross-validation on the development rows for 10, 40 and 100 trees. Compare the same folds and report the extra seconds per ₹100 of cost reduction where an improvement exists. Leave the final batch alone.
#
# **Exit question** · Why reuse fold assignments? Choose between “To hold case difficulty constant” and “To make every tree identical”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`split`**  Splitting with a specified separator returns a list of fields. Adjacent separators can create empty fields. Splitting without a separator treats runs of whitespace as a single break. Inspect the length before unpacking.
#
# **`confusion_matrix`**  Rows describe observed classes and columns describe predictions. Explicit label order keeps the table stable even when a sample lacks a class. With zero followed by one, reading across both rows yields true negatives, false positives, false negatives and true positives.
#
# **`ravel`**  A flattened array can be a view. The default traversal reads across the last axis first. Keep the original shape and traversal convention with saved features so a future reader can reconstruct the image.
#
# **`score`**  The default score depends on the estimator. Classifiers commonly report fraction correct and regressors commonly report R². Always identify the metric before comparing results. A custom scoring rule can be more appropriate when the decision has a hard capacity limit or unequal costs.
# ## 21 · Compare methods · Decision trees and overfitting
# What would the first tree in the committee do by itself?
#
# Use this companion case from M07 to compare assumptions. Identify one idea that transfers to the opening decision and one that would give a misleading answer. The exercise uses its own sample and operating assumptions.
# ### How a machine writes a rule book
#
# Picture the receptionist asking one question at a time. The first question sits at the **root**. Each answer takes a branch to another question or a **leaf**. At the leaf we have a group of training reservations. The fraction cancelled supplies the risk estimate. Following one path is enough to explain a prediction.
#
# ### Where do the questions come from?
#
# Sort the observed lead times. Between adjacent distinct values consider candidate thresholds. A threshold of 60.5 sends integer lead times up to 60 left and those of 61 or more right. For a binary prepaid indicator, 0.5 separates zero from one. Repeat for each available feature. Compare how mixed the labels are before and after each proposed split.
#
# Gini impurity can be understood by randomly assigning a label according to the proportions in the leaf and comparing it with another independent draw. If the cancellation fraction is p, a disagreement happens as cancel then stay, or stay then cancel. Together their probability is 2p(1−p). A half-and-half node gives 0.5. At p = 0.9 it gives 0.18.
#
# A split producing a pure group of one can leave almost everyone else in a mixed group. Weight the child impurities by their shares of the parent before subtracting from the parent impurity. This protects against giving a tiny pure node equal influence. Entropy is another criterion that rewards reducing uncertainty. The selected criterion changes how the algorithm values a split.
#
# ### Why a rule can look convincing and still fail
#
# The standard tree makes the best immediate split it can find, then repeats separately inside each child. This greedy procedure does not search every possible final tree. It can discover an interaction by asking about lead time only among unpaid guests. It can also create a path that describes one unusual person.
#
# **Depth** limits how many questions a guest faces. **Minimum leaf size** requires a minimum evidence base at the end of each path. **Pruning** removes branches when the improvement is too small to justify their complexity. Choose these settings with validation data. A leaf with one cancellation out of one reports the same fraction as a leaf with 100 cancellations out of 100, with very different uncertainty.
#
# **Check yourself.** A leaf contains 7 cancellations and 13 stays. Its risk is 0.35. A majority vote predicts stay, but a hotel using a 0.30 action threshold would call. The policy can change while the tree stays exactly the same.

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

# ### 01 / Commit to a human rule
# If a guest booked more than 60 days ahead without paying a deposit, predict cancellation. Save that score before inspecting a tree.

# %%
X, y = df[["lead","prepaid","nights"]],df.cancelled
valid = X.iloc[600:800]
truth = y.iloc[600:800]
human = (valid.lead>60)&(valid.prepaid==0)
print("Human accuracy",(human==truth).mean())

# ### Calculate impurity reduction
#
# |Node|Cancel|Stay|Gini|
# |---|---|---|---|
# |Parent|5|5|0.50|
# |Prepaid|1|4|0.32|
# |Unpaid|4|1|0.32|
#
# For these ten illustrative bookings the weighted impurity is 0.5 × 0.32 + 0.5 × 0.32. The split reduces impurity by 0.18. Compare that gain against another possible question.
# ### 02 / Choose a split
# At each node the tree seeks a question that reduces weighted child impurity. For two classes, Gini impurity is 2p(1−p), where p is the cancellation fraction. A pure group has zero impurity and an even split gives 0.5. Weight by child size so a tiny pure leaf cannot dominate.

# %%
from sklearn.tree import DecisionTreeClassifier, export_text
tree = DecisionTreeClassifier(max_depth=2,random_state=7)
tree.fit(X.iloc[:600],y.iloc[:600])
print(export_text(tree,feature_names=list(X.columns)))
print("Root impurity",tree.tree_.impurity[0])
print("Leaf",tree.apply(valid.iloc[:1]),"Risk",tree.predict_proba(valid.iloc[:1])[0,1])

# ### 03 / Stop before memorisation
# An overly shallow tree can miss structure, a form of bias. A deep tree can move its boundaries substantially when a few observations change, a form of variance.

# %%
scores = []
for depth in range(1,16):
    t = DecisionTreeClassifier(max_depth=depth,random_state=7).fit(X.iloc[:600],y.iloc[:600])
    scores.append([depth,t.score(X.iloc[:600],y.iloc[:600]),t.score(valid,truth)])
curve = pd.DataFrame(scores,columns=["depth","train","validation"])
print(curve.loc[curve.validation.idxmax()])
curve.plot(x="depth",marker="o",ylabel="Accuracy",ylim=(0,1))
plt.axhline((human==truth).mean(),ls="--",color="grey",label="Human")
plt.legend()
plt.show()

# The first validation maximum favours the shallower tree in a tie. Repeatedly choosing a depth on the same validation rows makes that score optimistic. Save the untouched batch for the final model.
# ### Reading the result
# Depth two reaches 74.5% validation accuracy. Additional splits need evidence of improvement outside training.
# ### In class · 15 minutes
# Compare minimum leaf sizes of 1, 10 and 40 at depth eight. Trace a decision for a prepaid seven-night booking made 80 days ahead. Report the leaf size, estimated risk and a reason to distrust a tiny leaf.
#
# **Exit question** · What impurity does a pure node have? Choose between “Zero” and “One half”. Defend your answer before checking the interactive reader.
# ## 22 · Independent management brief
# Prepare a procurement comparison between a shallow tree, a small forest and a boosted model. Include a training budget, response-time limit and an explanation requirement.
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
# Benchmark the same validation guests with identical inputs. Compare service-level percentiles after a warm-up and report error costs under a fixed action rule. When a more complex model only wins under one favourable assumption, keep a simple fallback and request a monitored trial.
#
# **Return to your first call.** Shared blind spots survive a vote. Improvements in ranking need to be compared with support cost and delay. Explain whether your recommendation changed and name the specific result that influenced it.
# ## 23 · Method index
# |Method|First note|
# |---|---|
# |`agg`|Section 04|
# |`append`|Section 08|
# |`array`|Section 03|
# |`astype`|Section 18|
# |`between`|Section 13|
# |`binomial`|Section 20|
# |`confusion_matrix`|Section 20|
# |`DecisionTreeClassifier`|Section 04|
# |`default_rng`|Section 03|
# |`enumerate`|Section 04|
# |`fit`|Section 04|
# |`get_dummies`|Section 13|
# |`groupby`|Section 13|
# |`idxmax`|Section 05|
# |`idxmin`|Section 13|
# |`log_loss`|Section 05|
# |`map`|Section 14|
# |`mean`|Section 04|
# |`median`|Section 08|
# |`predict`|Section 08|
# |`predict_proba`|Section 04|
# |`RandomForestClassifier`|Section 05|
# |`ravel`|Section 20|
# |`score`|Section 20|
# |`split`|Section 20|
# |`value_counts`|Section 17|
