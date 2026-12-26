# Python cell script · S02 · Naive Bayes and support vectors
# https://businessanalyticslab.github.io/mlpa/guides/S02.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/S02.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s02-bayes-and-support-vectors/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s02-bayes-and-support-vectors/practice.ipynb)
# # S02 · Naive Bayes and support vectors
#
# ### Where would you shelve a recipe?
#
# A food delivery app has twelve recipes on shelf A and eight on shelf B. Nine from A and two from B contain ginger. A new search filters for ginger.

# %%
print("Before", 12 / 20)
print("Among ginger recipes", round(9 / (9 + 2), 3))

# Shelf A supplied 60% of all cards but about 82% of ginger cards. This is conditional probability. A recipe can still be a legitimate match for more than one culinary tradition.
#
# **Check yourself.** What if ginger appeared in half the recipes on each shelf?
#
# **Reasoning.** Six A and four B would remain. The share stays at 60%, so that clue adds no evidence.
# ![What evidence do we use? Bayes — Combine ingredient clues. SVM — Separate recipe profiles.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/S02.png)
# ### The business decision
#
# The recipe app labels a family dish incorrectly. A cook asks whether the program recognised a spice combination or simply guessed the most common shelf. Make the app’s reasoning inspectable.
#
# |Question|What matters in this case|
# |---|---|
# |What is one observation?|One recipe|
# |What are we trying to learn?|Collection label|
# |Which evidence is unavailable at decision time?|Cuisine embedded in a file name|
# |What can the team do?|Suggest a shelf with an edit option|
#
# A cuisine label reflects a collection’s conventions. Cross-cultural dishes can have several legitimate descriptions.
#
# Predict an outcome before running the case. Compare it with the evidence and give one reason you might change your mind. The final brief asks you to defend your choice.
# ### Try this in class
#
# Label two baskets A and B. In A put twelve recipes including nine with ginger. In B put eight recipes including two with ginger. Shuffle the cards. Reveal ginger on one card and ask which basket it most likely came from.
#
# **Check yourself.** What did the group discover?
#
# **Reasoning.** The prior probability for A is twelve out of twenty. Nine of eleven ginger recipes come from A. Multiplying the priors by the within-basket ginger frequencies gives nine twentieths and two twentieths. Normalising those weights gives the same nine-elevenths answer.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 09–15 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s02-bayes-and-support-vectors/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/s02-bayes-and-support-vectors/lesson.py)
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
# Check for incomplete rows and apparent duplicates. Before changing anything, ask what makes two observations distinct. A repeated feature pattern may describe two different customers. A missing value may be a measurement problem. Inspect a few examples and document why you keep or exclude them.

# %%
print("Incomplete rows", df.isna().any(axis=1).sum())
print("Exact repeats", df.duplicated().sum())
display(df.iloc[:, :7].describe(include="all").T.round(2))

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
# ### Method notes
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
# **Check yourself.** What should the app do for a mixed recipe?
#
# **Reasoning.** Allow several suggestions or manual entry. Keep the user in control of the description.
# ## 09 · Extension · The cinema commission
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
# ## 10 · Extension · Agree on a fair comparison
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
# ## 11 · Extension · Rehearse the settings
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
# ## 12 · Extension · Put one forecast on the desk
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
# ## 13 · Extension · Open the final six weeks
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
# ## 14 · Extension · Stress the business case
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
# ## 15 · Extension · Cross-examine the result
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
# ## 16 · Independent management brief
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
# **Compare with another method.** How would a nearest-recipe approach justify the same suggestion? Explore [Nearest neighbours](https://businessanalyticslab.github.io/mlpa/guides/M06.html).
# ## 17 · Method index
#
# |Method|First use|
# |---|---|
# |`append`|Section 11|
# |`astype`|Section 14|
# |`bar`|Section 03|
# |`between`|Section 09|
# |`DataFrame`|Section 03|
# |`describe`|Section 02|
# |`duplicated`|Section 02|
# |`fit`|Section 05|
# |`get_dummies`|Section 09|
# |`groupby`|Section 04|
# |`idxmax`|Section 04|
# |`idxmin`|Section 09|
# |`isna`|Section 02|
# |`items`|Section 08|
# |`legend`|Section 03|
# |`make_pipeline`|Section 11|
# |`mean`|Section 04|
# |`plot`|Section 06|
# |`predict`|Section 08|
# |`predict_proba`|Section 11|
# |`read_csv`|Section 01|
# |`score`|Section 05|
# |`Series`|Section 11|
# |`StandardScaler`|Section 11|
# |`subplots`|Section 03|
# |`SVC`|Section 07|
# |`train_test_split`|Section 03|
# |`value_counts`|Section 03|
