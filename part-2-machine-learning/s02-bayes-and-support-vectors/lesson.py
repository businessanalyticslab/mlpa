# Python cell script · S02 · Naive Bayes and support vectors
# https://businessanalyticslab.github.io/mlpa/guides/S02.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/S02.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s02-bayes-and-support-vectors/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s02-bayes-and-support-vectors/practice.ipynb)
# # S02 · Naive Bayes and support vectors
#
# The recipe app labels a family dish incorrectly. A cook asks whether the program recognised a spice combination or simply guessed the most common shelf. Make the app’s reasoning inspectable.
#
# ### What you will decide
#
# A cuisine label reflects a collection’s conventions. Cross-cultural dishes can have several legitimate descriptions.
#
# |Question|Case definition|
# |---|---|
# |What does one observation represent?|One recipe|
# |What do we want to learn?|Collection label|
# |What information must stay outside the inputs?|Cuisine embedded in a file name|
# |What happens after scoring?|Suggest a shelf with an edit option|
#
# **Make a first call.** Write the action you would authorise today and one piece of evidence that could change it. Keep the note until the final briefing. If you work in a team, ask one person to represent the customer, another to defend the budget and a third to check how the evidence was collected.
#
# ### Choose a path
#
# |Session|Activity|Your output|
# |---|---|---|
# |1 · See the model|Explore the first 6 visual explanations|A sketch and a prediction in your own words|
# |2 · Change the setting|Move the method into the cinema case|A decision with a numerical comparison|
# |3 · Check the reasoning|Run the worked lab and compare with M06|A reproducible test and a limitation|
# |4 · Defend the decision|Complete the independent brief and practice file|A short recommendation for management|
#
# Start with the pictures. Move the controls in the [interactive guide](https://businessanalyticslab.github.io/mlpa/guides/S02.html), inspect a surprising result and try the question before opening its answer. In Colab run the cells from the beginning. Each case starts a fresh analysis and can reuse names from the previous one. In Spyder use the cell markers in the [Python file](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/s02-bayes-and-support-vectors/lesson.py). The saved tables are a reference for checking your own run. Randomised fits, runtime measurements and small numerical details can vary across installations.
#
# The practice notebook contains a separate brief for your team.
# ### The spice cupboard
#
# Label two baskets A and B. In A put twelve recipes including nine with ginger. In B put eight recipes including two with ginger. Shuffle the cards. Reveal ginger on one card and ask which basket it most likely came from.
#
# **Check yourself.** What should we notice?
#
# **Reasoning.** The prior probability for A is twelve out of twenty. Nine of eleven ginger recipes come from A. Multiplying the priors by the within-basket ginger frequencies gives nine twentieths and two twentieths. Normalising those weights gives the same nine-elevenths answer.
# ## 01 · Open the case file
# Our working file is [cuisines.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/cuisines.csv). One row represents **one recipe**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
#
# `df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/cuisines.csv")`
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
df=load_table("cuisines")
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

# **Review decision.** Reserve cuisine embedded in a file name for the appropriate later audit. Name a field that would become unreliable if the source software changed. Who should be notified before the next prediction?
# ## 03 · A recipe is a row of switches
# Imagine sorting recipe cards after the cuisine labels have fallen off. Each ingredient is present or absent. A cuisine label describes the original collection, with all its sampling and cultural limitations. Use a suggestion to aid search and leave room for multiple traditions. Exact repeats in the original prepared collection have been removed before this exercise to reduce memorisation.

# %%
from sklearn.model_selection import train_test_split

X = df.drop(columns="cuisine")
y = df.cuisine
A, B, a, b = train_test_split(
    X, y, stratify=y, test_size=0.3, random_state=15
)
view = pd.DataFrame(
    {"Training": a.value_counts(), "Holdout": b.value_counts()}
)
print(A.shape)
view.index.name = "Collection"
view.columns.name = "Recipe rows"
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
# At **korean** on the collection axis, read **Training** as 544 and **Holdout** as 234.
#
# A large feature count does not imply much evidence per recipe. Most switches are off. Read the number of rows in each class after deduplication before choosing a reference guess.
# ### Check the calculation
#
# Locate the first observation by position. Check the units before interpreting its values.

# %%
print(view.iloc[0].round(4))

# ### Method notes
#
# **`train_test_split`**  Pass predictors and labels together so the random selection preserves alignment. test_size controls how much to reserve. stratify asks the split to preserve approximate class proportions. It does not protect against repeated people or later dates entering both partitions. Choose the split design before training.
#
# **`value_counts`**  A frequency table counts observed occurrences, normally in descending frequency order. Pass dropna=False to expose missing entries. With normalize=True the denominator depends on which records survived the selection.
# **Check yourself.** What is a reasonable first comparison?
#
# **Reasoning.** Always suggest the most frequent training label and record its performance separately for every class.
# ## 04 · Reason backwards from clues
# Bayes’ rule combines how common each cuisine is before seeing a recipe, the prior, with how likely that ingredient pattern is in each cuisine, the likelihood. Multiply them and divide by the total across cuisines to obtain posterior shares. For example, if two shelves have 60 and 40 cards and half versus a quarter use rice, a rice card gives odds of 30 to 10.

# %%
clue = "rice" if "rice" in A else A.mean().idxmax()
rates = A.groupby(a)[clue].mean()
prior = a.value_counts(normalize=True)
weight = prior * rates
print(clue)
view = pd.DataFrame(
    {"Before clue": prior, "After clue": weight / weight.sum()}
)
view.index.name = "Cuisine"
view.columns.name = "Share"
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
# At **thai** on the cuisine axis, read **Before clue** as 0.1749 and **After clue** as 0.1242.
#
# A commonly used ingredient may provide little discrimination. Compare the change from each prior to its posterior. One distinctive spice can shift the ranking more than a staple.
# ### Check the calculation
#
# Inspect the range of the displayed values in each column. The minimum and maximum may belong to different rows.

# %%
display(view.agg(['min','max']).round(4))

# ### Method notes
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
#
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** Why normalise the weights?
#
# **Reasoning.** Their total represents the chance of seeing that clue. Dividing turns compatible weights into probabilities conditional on the clue.
# ## 05 · The naive assumption
# Bernoulli Naive Bayes treats ingredients as independent once cuisine is known. It multiplies probabilities for present ingredients and complementary probabilities for absent ones. Logs turn long products into sums. Ingredients often come in pairs, so the model can count related evidence twice. Additive smoothing puts a small allowance in both present and absent counts to avoid a zero wiping out the entire score.

# %%
from sklearn.naive_bayes import BernoulliNB

V, H, v, h = train_test_split(
    A, a, test_size=0.25, random_state=11, stratify=a
)
grid = [0.01, 0.1, 0.5, 1, 5, 20]
view = pd.DataFrame(
    {
        "Validation accuracy": [
            BernoulliNB(alpha=t).fit(V, v).score(H, h) for t in grid
        ]
    },
    index=list(map(str, grid)),
)
view.index.name = "Smoothing"
view.columns.name = "Accuracy"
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
# Compare **Validation accuracy** at smoothing settings **0.01** and **0.1**. The displayed values are 0.7603 and 0.7657.
#
# With one extra count per possible state a clue seen zero times in ten recipes receives 1/12. Heavy smoothing pulls all ingredient probabilities toward half and can erase useful distinctions.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# ### Method notes
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`score`**  The default score depends on the estimator. Classifiers commonly report fraction correct and regressors commonly report R². Always identify the metric before comparing results. A custom scoring rule can be more appropriate when the decision has a hard capacity limit or unequal costs.
#
# **`map`**  A dictionary mapping replaces each known input with its associated output and typically yields a missing value for an absent key. List the unmapped source values before using the result as a grouping variable.
# **Check yourself.** Why worry about two strongly paired spices?
#
# **Reasoning.** Seeing the second after the first may add little information. Independence can make the prediction excessively confident.
# ## 06 · Stretch a boundary between cuisines
# A linear support vector machine separates groups with a weighted score. A boundary occurs where competing scores meet. Think of a road between two queues of points. A wider clear strip is a larger margin. Cases close to the road or breaking the rule influence its placement. Larger C makes violations more expensive. It may insist on fitting unusual recipes.

# %%
from sklearn.svm import LinearSVC


def svc(c):
    model = LinearSVC(C=c, max_iter=20000, random_state=8).fit(V, v)
    return [model.score(V, v), model.score(H, h)]


view = pd.DataFrame(
    [svc(c) for c in [0.001, 0.01, 0.1, 1, 10]],
    index=[".001", ".01", ".1", "1", "10"],
    columns=["Training", "Validation"],
)
view.index.name = "C"
view.columns.name = "Accuracy"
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
# At **.001** on the c axis, read **Training** as 0.7327 and **Validation** as 0.7138.
#
# LinearSVC learns a score for each class against the rest. The strongest score wins. The gap between leading scores is useful for inspecting ambiguity, but a margin of 0.8 does not mean 80 percent confidence.
# ### Check the calculation
#
# Inspect the last two rows. These are selected by position. Check how the source table was ordered before treating them as the latest observations.

# %%
display(view.tail(2).round(3))

# **Check yourself.** Should the largest C always win?
#
# **Reasoning.** No. It can spend flexibility on idiosyncratic training labels.
# ## 07 · When a straight boundary fails
# A kernel measures similarity between cases. The radial basis kernel gives high similarity to nearby ingredient patterns and less to distant ones. Gamma controls how quickly that influence decays. Very high gamma can make a recipe recognise only itself. The SVC implementation trains pairwise comparisons for multiple classes. More classes mean more pairs.

# %%
from sklearn.svm import SVC

small = V.iloc[:650]
labels = v.iloc[:650]


def kernel(g):
    model = SVC(kernel="rbf", gamma=g, C=2).fit(small, labels)
    return [model.score(small, labels), model.score(H, h)]


view = pd.DataFrame(
    [kernel(g) for g in [0.001, 0.01, 0.1, 1]],
    index=[".001", ".01", ".1", "1"],
    columns=["Training", "Validation"],
)
view.index.name = "Gamma"
view.columns.name = "Accuracy"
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
# At **.1** on the gamma axis, read **Training** as 0.9292 and **Validation** as 0.7478.
#
# The smaller sample keeps this demonstration quick. Compare gamma settings within the chart. A fair contest with the earlier estimators requires retraining them on the same rows and giving each a comparable tuning budget.
# ### Check the calculation
#
# Read the simple column averages. Each plotted row receives equal weight regardless of how many observations it represents.

# %%
print(view.mean().round(4))

# ### Method notes
#
# **`SVC`**  The classifier can combine a curved similarity rule with support vectors. C governs the cost of margin violations. With an RBF kernel gamma determines how local a case’s influence is. A raw decision score is a signed margin-style quantity. Probability estimates require an additional calibration procedure.
# **Check yourself.** How many pairwise contests arise for five cuisines?
#
# **Reasoning.** Ten. Each pair appears once.
# ## 08 · Audit who loses visibility
# Freeze two simple benchmarks and report recall for each cuisine on held-out recipes. For a true Thai card the relevant question is whether Thai was suggested. Overall accuracy can improve while a smaller collection loses visibility. A search product may prefer offering three plausible shelves or allowing the cook to edit the label.

# %%
from sklearn.metrics import recall_score

models = {
    "Bayes": BernoulliNB(),
    "Margin": LinearSVC(C=0.1, max_iter=20000, random_state=3),
}
names = sorted(y.unique())
view = pd.DataFrame(
    {
        name: recall_score(
            b, model.fit(A, a).predict(B), labels=names, average=None
        )
        for name, model in models.items()
    },
    index=names,
)
view.index.name = "Collection"
view.columns.name = "Recall"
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
# At **chinese** on the collection axis, read **Bayes** as 0.8359 and **Margin** as 0.8256.
#
# Investigate errors using ingredient lists and feedback from cooks. Source labels are simplified and the recipes have already been cleaned and balanced upstream. These test results describe this file alone.
# ### Check the calculation
#
# Look at the last row in isolation and reconstruct its position on the chart.

# %%
print(view.iloc[-1].round(4))

# ### Method notes
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
# **Check yourself.** What should the app do for a mixed recipe?
#
# **Reasoning.** Allow several suggestions or manual entry. Keep the user in control of the description.
# ## 09 · Compare the same observations
# Compare the two frozen recipe classifiers. Every original shelf receives a separate report. A zero means the recipe returned to the supplied collection. A one means the suggestion differed.
#
# The unit on the report is **incorrect suggestions per recipe**. Call the current arrangement A and the proposed alternative B. Lower cost is better. To compare them fairly, retain both outcomes on the same row. An easy case should help both methods, and a difficult case should challenge both. Comparing A on an ordinary Monday and B during a disruption would mix a change of method with a change of workload.
#
# We will subtract B from A. A positive number means the proposed change saves something. A negative number means it makes this case worse. This convention is easy to reverse by accident, so check the first observation by hand before showing the result to a manager.

# %%
d = B.copy()
truth_case = b.to_numpy()
p0 = models["Bayes"].predict(B)
p1 = models["Margin"].predict(B)
before_cost = np.asarray((truth_case != p0).astype(int), dtype=float)
after_cost = np.asarray((truth_case != p1).astype(int), dtype=float)
print(len(before_cost), len(after_cost))


# %%
paired = pd.DataFrame(
    {"A": before_cost, "B": after_cost, "group": np.asarray(truth_case)}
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

# When recall improves for a large cuisine and drops in another collection the overall number can be misleading. Inspect the smaller collection separately and ask cooks about ambiguous labels. Try covering the totals and reading only the three bars. What conclusion would you draw? Now recover the sizes of gains and losses. Explain why a majority vote over cases need not agree with the total saving.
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
ax.set_xlabel("Mean saving in incorrect suggestions per recipe")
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
# Move from ingredient switches to continuous measurements. Test whether a curved boundary can flag a difficult combination of ticket price, buzz and advance sales. The venue runs one screening of each of three film categories every day. Each auditorium has 160 seats. The manager must plan before the doors open. Advance reservations, posted ticket price, a pre-show rating and weekend status are available. Final occupancy is the answer. The busy flag is calculated from that answer at 110 seats. Both would leak the future if used as predictors.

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
# Change one choice at a time. Here that choice is c. Each candidate receives the same training examples and the same rehearsal dates. A fresh estimator prevents information from one trial spilling into the next. Square the difference between probability and the zero-or-one busy flag. This Brier score rewards honest probability estimates. A prediction of 0.8 costs 0.04 when the room is busy and 0.64 otherwise.

# %%
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.calibration import CalibratedClassifierCV


def screen(v):
    model = make_pipeline(
        StandardScaler(),
        CalibratedClassifierCV(SVC(C=v, kernel="rbf"), ensemble=False),
    )
    model.fit(features[build], truth[build])
    p = pd.Series(model.predict_proba(features)[:, 1], index=cin.index)
    cost = (truth - p) ** 2
    return model, p, cost


grid = [0.01, 0.1, 0.5, 1, 5, 10]
trials = []
for v in grid:
    fitted, p, errors = screen(v)
    trials.append([errors[build].mean(), errors[review].mean()])
view = pd.DataFrame(
    trials, index=list(map(str, grid)), columns=["Training", "Rehearsal"]
)
print("Lowest rehearsal value", view.Rehearsal.idxmin())
view.index.name = "C"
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
# At **10** on the c axis, read **Training** as 0.0424 and **Rehearsal** as 0.0727.
#
# A low training value is useful for diagnosing fit. It is a poor reason to prefer a model in isolation. Compare the size of any rehearsal improvement with the cost of another feature, a slower process or an extra staffing commitment. The final block is still sealed.
# ### Check the calculation
#
# Place the first and last observations side by side. Check whether looking only at these two would hide a reversal in the middle.

# %%
display(view.iloc[[0,-1]].round(3))

# ### Method notes
#
# **`make_pipeline`**  Follow the arguments from left to right like stations at an airport. Each intermediate station must know how to transform a table. The final station makes the decision or estimate. A validation routine can copy and fit this entire chain in each round, protecting the validation rows from the learning steps.
#
# **`StandardScaler`**  Each column gets its own training mean and scale. A transformed value of two means two fitted standard deviations above that column’s mean. It does not mean twice the original amount. Save these values for later inference. Large outliers can pull both the mean and the scale, so inspect distributions first.
#
# **`predict_proba`**  One incoming row produces one row of class probabilities. Look up the ordering in classes_. The slice [:, 1] keeps the second column for every row. It represents the positive event here because the classes are ordered zero then one. A score needs calibration evidence before using it to provision rooms or staff.
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.
# **Check yourself.** Why might the top two settings change places next month?
#
# **Reasoning.** Each is being judged on a limited number of programme weeks. A holiday or a surprise success can change their ranking.
# ## 16 · Put one forecast on the desk
# The venue proposes c of 1 as a fixed demonstration policy. It was specified before ranking the candidates and need not win the rehearsal. Keep that proposal unchanged for the audit. First read six consecutive shows. Identify the largest disagreement and explain what a manager would have seen at the time. A record number is an identifier here. It carries no legitimate information about popularity.

# %%
v = 1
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
# At **381** on the record axis, read **Chance of a crowd** as 0.0054 and **Observed** as 0.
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
# At **Comedy** on the programme axis, read **Simple** as 0.1682 and **Candidate** as 0.0919.
#
# A lower bar is preferable under the stated measure. Check the count before giving a subgroup veto power. A film festival or unusual run of weather could dominate a short test. Ask for operational records from the same dates to investigate causes.
# ### Check the calculation
#
# Identify the tick labels used in this comparison. They describe the groups or settings, not necessarily a continuous timeline.

# %%
print(view.index.tolist())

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
# At **6** on the shortfall multiplier axis, read **Simple** as 180 and **Candidate** as 161.4286.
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
# At **1** on the week removed axis, read **With one week removed** as 0.0658 and **Full period** as 0.0522.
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
# ## 20 · Worked lab · Text classification and TF-IDF
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### How a model reads a guest review
#
# A manager cares whether an employee should follow up. That differs from asking whether the guest sounded happy. A guest can praise the staff and still report a broken lock. Write the label definition before collecting examples. Give two reviewers the same ambiguous messages and investigate disagreements. Even a very powerful classifier cannot reliably learn an inconsistently defined request.
#
# ### From words to coordinates
#
# A document is one review. The corpus is the collection. Tokenisation splits text into units such as words. A vocabulary gives each recognised token a column. A bag of words stores counts and discards order. Imagine columns clean, room and dirty. “clean room” becomes (1,1,0). “dirty room” becomes (0,1,1). The shared column helps establish topic but cannot distinguish the two labels.
#
# Most rows contain zeros because a short comment uses very few words from the full vocabulary. Sparse storage remembers only the nonzero entries and their positions. This is why a linear classifier can work with thousands of possible word features even on a modest laptop.
#
# ### Weighting and classification solve different problems
#
# TF-IDF boosts terms that recur within a document but occur in relatively few documents. In the training set, clean occurs in one of 20 reviews and room in two. Before normalisation their weights in “clean room” are about 3.35 and 2.95. Divide by the length of that two-number vector, about 4.46, to get approximately 0.75 and 0.66. Normalisation reduces the advantage a long comment might get simply from containing more words.
#
# Logistic regression then learns one signed coefficient per token. The score adds the intercept and the products of the document weights and the learned coefficients. A rare guest name might receive a high TF-IDF value without being useful for follow-up. Remove personal details before modelling.
#
# ### What gets lost?
#
# “Not clean” and “clean” can look identical if the first word never appeared in the training vocabulary. Removing common words carelessly can also erase negation. A bigram preserves two neighbouring words as one feature. This can separate “not clean” from “very clean”, but requires examples and creates more columns. Contextual models can represent word meaning in a sentence, yet still require independent checks on local languages, sarcasm and mixed opinions.
#
# **Manager’s test.** If a guest writes only unfamiliar words, a linear model sees a zero vector and falls back to its intercept. Route such cases to review. Track false negatives separately for serious service failures. Six hand-picked probes demonstrate failure modes. They cannot justify an accuracy claim about all hotel reviews.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
praise = ["clean room","great service","friendly staff","very quiet","food arrived hot",
          "helpful desk","fresh towels","loved the pool","perfect stay","quick check in"]
issues = ["dirty room","slow service","rude staff","very noisy","food arrived cold",
          "unhelpful desk","missing towels","pool closed","bad stay","long check in"]
probe = ["not clean","not very quiet","great lobby but dirty room",
         "staff were not rude","pool closed again","loved the friendly staff"]
df = pd.DataFrame({"text":praise+issues+probe,"complaint":[0]*10+[1]*10+[1,1,1,0,1,0]})
print(df.head().to_string(index=False))

# ### 01 / Define the label
# We want follow-up requests, even when part of a comment is positive. The first twenty hand-labelled comments teach a toy classifier. Six deliberately difficult probes test its behaviour. They cannot estimate production accuracy.

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
train, probe = df.iloc[:20], df.iloc[20:].copy()
print(probe)

# ### Inspect a tiny vocabulary
#
# |Term|Documents containing term out of 20|Smoothed IDF|
# |---|---|---|
# |room|2|2.95|
# |clean|1|3.35|
# |not|0|Excluded|
#
# These are the raw inverse-frequency factors before row normalisation. Inspect the signs of the fitted coefficients separately. A high IDF indicates rarity, not sentiment.
# ### 02 / Turn words into features
# Term frequency counts occurrences. Inverse document frequency reduces the weight of terms found in many documents. The default smoothed IDF is 1 + log((1 + documents)/(1 + documents containing the word)). Rows are then normalised. Fit the vocabulary on training text alone.

# %%
model = make_pipeline(TfidfVectorizer(),LogisticRegression())
model.fit(train.text,train.complaint)
words = model[0].get_feature_names_out()
weights = pd.Series(model[1].coef_[0],index=words).sort_values()
print("Is not in vocabulary?", "not" in words)
pd.concat([weights.head(5),weights.tail(5)]).plot.barh(color="#39499B")
plt.xlabel("Coefficient towards complaint")
plt.title("Signals learned from twenty messages")
plt.tight_layout()
plt.show()

# A word with a positive coefficient pushes the score towards complaint. A coefficient near zero may indicate that both categories use the same word.
# ### 03 / Read every error

# %%
probe["risk"] = model.predict_proba(probe.text)[:,1]
probe["predicted"] = model.predict(probe.text)
print(probe.round(3).to_string(index=False))
print("Identical vectors", (model[0].transform(["clean"])!=model[0].transform(["not clean"])).nnz==0)

# The training examples never contain “not”. A clean room and a room that is not clean have identical vectors. Bigrams such as “not clean” can capture context only when examples of those phrases appear during fitting. Route uncertain messages for human review and exclude personal identifiers before collecting new training material.
# ### In class · 15 minutes
# Write eight new training messages in matched positive and negative pairs. Keep six fresh probes separate. Compare unigrams and bigrams. Present one error involving negation and one involving mixed sentiment.
#
# **Exit question** · Why does the model miss “not clean”? Choose between “The vocabulary excludes not” and “TF-IDF always reverses negation”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`LogisticRegression`**  The word regression refers to fitting the underlying score. The estimator produces class probabilities and class decisions. Its default regularisation discourages very large coefficients. C controls the inverse strength of that penalty. max_iter is a limit for the numerical solver. Increasing it can help convergence but does not add new evidence.
#
# **`sort_values`**  Supply the ordering columns in priority order, with a direction for each. Choose a deterministic tie-breaker when selecting a top group. Retain original identifiers while rearranging rows for display.
#
# **`concat`**  Concatenation aligns the other axis by its labels. Check column names and types before stacking rows. A source identifier can distinguish original offsets after the combined table receives a new index.
#
# **`transform`**  Read this as applying a stored rule. A scaler returns rescaled measurements. A text vectorizer returns known-token columns. For a fitted K-means object the columns are distances to the learned centres. Consult the transformation being used before interpreting a number as an original business measurement.
# ## 21 · Compare methods · Nearest neighbours
# How would a nearest-recipe approach justify the same suggestion?
#
# Use this companion case from M06 to compare assumptions. Identify one idea that transfers to the opening decision and one that would give a misleading answer. The exercise uses its own sample and operating assumptions.
# ### Classification by resemblance
#
# A reservation arrives with 30 days of advance notice and four nights booked. Ask the team to find similar past guests. Each similar guest supplies an observed result. K-nearest neighbours turns this intuition into a procedure. Store the training rows, measure the distance from the new row to each one, rank the distances, select the first k and take a vote. Most work happens at prediction time, so storing many guests can make live predictions slow.
#
# ### Construct the neighbourhood
#
# Imagine plotting advance notice horizontally and nights vertically. To reach a booking at (33, 8) from (30, 4), walk three units across and four up. The straight-line distance is the square root of 3² + 4², or five. Manhattan distance adds the absolute moves, giving seven. Both depend on units. Treating one day as equivalent to one night is a decision about what similarity means.
#
# Standardisation subtracts each training mean and divides by its training standard deviation. When calculating a difference, the means cancel. If the training spread is 30 days and two nights, a change of ten days contributes a third of a standard deviation and a change of four nights contributes two. That can reverse the nearest neighbour. Reuse the same scale for future guests.
#
# ### Why the map has boundaries
#
# Imagine sliding a new booking across the map. As long as its nearest neighbours remain the same, its vote stays unchanged. When a different point enters the neighbourhood, the vote can jump. With k = 1 every training point owns a region. This flexibility can follow noise. With k equal to all bookings, every guest receives the same majority prediction. Between these extremes, select k on validation data.
#
# A vote of four cancellations among five neighbours gives 0.8 for that neighbourhood. The result can be unstable when there are few examples. An alternative gives closer guests more weight. If several identical records carry different labels, distance alone cannot separate them. Investigate omitted drivers such as prepaid status.
#
# **Test your intuition.** Add a random customer ID as a numerical input. Large ID differences can overwhelm the legitimate distance. Scaling the ID still adds meaningless variation. Choose useful features before standardising. In many dimensions it also becomes harder to find genuinely close examples. M10 explores feature compression.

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

# ### 01 / Vote by distance
# For two features, Euclidean distance is the square root of the sum of squared differences. Each of the k closest labelled examples votes. The largest vote wins. Compare a query at 30 days and four nights with two alternatives.

# %%
query = np.array([30,4])
others = np.array([[31,8],[40,4]])
print("Raw distances",np.linalg.norm(others-query,axis=1))
print("In months",np.linalg.norm((others-query)/[30,1],axis=1))

# A change of units flips the nearest booking. Dividing differences by the training standard deviations makes both dimensions comparable. Equal scale still leaves a modelling choice about relevance.
# ### Count a neighbourhood vote
#
# |Neighbour rank|Class|Votes for cancellation so far|
# |---|---|---|
# |1|Stay|0 of 1|
# |2|Cancel|1 of 2|
# |3|Cancel|2 of 3|
#
# This illustrative guest changes from Stay at k = 1 to Cancel at k = 3. For an even k, ties need a rule. Larger k can also blend dissimilar guests.
# ### 02 / Plot the regions
# Fit to 600 bookings. The background approximates the predicted probability of cancellation over a grid. Horizontal position represents lead time. Small k can follow individual labels too closely.

# %%
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
X = df[["lead","nights"]].to_numpy()
y = df.cancelled.to_numpy()
a,b = np.meshgrid(np.arange(1,121),np.arange(1,9))
grid = np.c_[a.ravel(),b.ravel()]
fig,axes = plt.subplots(1,3,figsize=(11,3))
for ax,label,clf in zip(axes,["Raw 9","Scaled 9","Scaled 51"],
    [KNeighborsClassifier(9),make_pipeline(StandardScaler(),KNeighborsClassifier(9)),
     make_pipeline(StandardScaler(),KNeighborsClassifier(51))]):
    clf.fit(X[:600],y[:600])
    p = clf.predict_proba(grid)[:,1].reshape(a.shape)
    im = ax.pcolormesh(a,b,p,cmap="Blues",vmin=0,vmax=1,shading="nearest")
    ax.set(title=label,xlabel="Lead days")
    print(label,round(clf.score(X[600:800],y[600:800]),3))
axes[0].set_ylabel("Nights")
fig.colorbar(im,ax=axes,label="Cancellation vote share")
plt.show()

# ### 03 / Inspect an individual vote

# %%
dist,indices = clf[-1].kneighbors(clf[0].transform([query]))
print(df.iloc[indices[0][:5]][["lead","nights","cancelled"]])
print("Full vote",y[indices[0]].mean())

# The last model uses 51 votes, even though the preview displays five. Smoother regions can hide local patterns. Compare against the majority baseline before arguing for extra complexity.
# ### In class · 15 minutes
# Act as five bookings. Hold a vote using k = 1, 3 and 5. Then test these values on the validation set with and without scaling. Identify a prediction that switches.
#
# **Exit question** · What changes when days become months? Choose between “Raw distance weights” and “The observed outcome”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`ravel`**  A flattened array can be a view. The default traversal reads across the last axis first. Keep the original shape and traversal convention with saved features so a future reader can reconstruct the image.
#
# **`KNeighborsClassifier`**  Fitting stores the reference examples. Scoring looks up n_neighbors nearby rows and combines their votes. Scaling, distance and weighting determine who gets a say. The prediction service needs access to the reference set, so response time and storage often grow with the training collection.
#
# **`reshape`**  The new dimensions must multiply to the original number of entries. The single inferred dimension is written as −1. A successful reshape proves a size constraint, but only the source order can establish the meaning of the new coordinates.
# ## 22 · Independent management brief
# Choose two overlapping cuisines. Identify a common ingredient and a rare one. Show how one ingredient changes the prior and compare Bayes with a support vector boundary on the same remaining rows.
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
# Compute training frequencies with smoothing and report both priors before adding evidence. Inspect discordant cases with the ingredient list visible. If either label is plausible, count the edit burden and test a short list of suggestions alongside top-one recall.
#
# **Return to your first call.** A cuisine label reflects a collection’s conventions. Cross-cultural dishes can have several legitimate descriptions. Explain whether your recommendation changed and name the specific result that influenced it.
# ## 23 · Method index
# |Method|First note|
# |---|---|
# |`agg`|Section 04|
# |`append`|Section 15|
# |`arange`|Section 21|
# |`array`|Section 21|
# |`astype`|Section 18|
# |`between`|Section 13|
# |`binomial`|Section 21|
# |`concat`|Section 20|
# |`default_rng`|Section 21|
# |`fit`|Section 05|
# |`get_dummies`|Section 13|
# |`groupby`|Section 04|
# |`idxmax`|Section 04|
# |`idxmin`|Section 13|
# |`KNeighborsClassifier`|Section 21|
# |`LogisticRegression`|Section 20|
# |`make_pipeline`|Section 15|
# |`map`|Section 05|
# |`mean`|Section 04|
# |`predict`|Section 08|
# |`predict_proba`|Section 15|
# |`ravel`|Section 21|
# |`reshape`|Section 21|
# |`score`|Section 05|
# |`sort_values`|Section 20|
# |`StandardScaler`|Section 15|
# |`SVC`|Section 07|
# |`train_test_split`|Section 03|
# |`transform`|Section 20|
# |`value_counts`|Section 03|
