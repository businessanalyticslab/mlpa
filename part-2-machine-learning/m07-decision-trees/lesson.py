# Python cell script · M07 · Decision trees and overfitting
# https://businessanalyticslab.github.io/mlpa/guides/M07.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M07.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m07-decision-trees/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m07-decision-trees/practice.ipynb)
# # M07 · Decision trees and overfitting
#
# ### Should we ask about payment?
#
# Four of eight bookings cancel. In the prepaid group one of four cancels. Among flexible bookings three of four cancel. How useful is this one question?

# %%
def impurity(p):
    return 2 * p * (1 - p)


print("Before", impurity(0.5))
print("After", 0.5 * impurity(0.25) + 0.5 * impurity(0.75))

# Gini impurity is the chance that two independent draws from a group disagree. The payment question lowers it from 0.5 to 0.375. Each branch still contains both outcomes.
#
# **Check yourself.** What if each group had two cancellations?
#
# **Reasoning.** Both branches would be just as mixed as the parent. The question would earn zero gain.
# ![Was the reservation prepaid? Yes — 1 of 4 cancels. No — 3 of 4 cancel.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/M07.png)
# ### The business decision
#
# The night shift asks for a cancellation policy that fits on a single sheet. Every extra question slows the desk. How much would you pay for the third question?
#
# |Question|What matters in this case|
# |---|---|
# |What is one observation?|One reservation|
# |What are we trying to learn?|Cancellation|
# |Which evidence is unavailable at decision time?|Whether the room was eventually empty|
# |What can the team do?|Ask a sequence of questions|
#
# A short tree can be audited on paper. Its leaves are claims about groups and need adequate counts.
#
# Predict an outcome before running the case. Compare it with the evidence and give one reason you might change your mind. The final brief asks you to defend your choice.
# ### Try this in class
#
# Line up eight volunteers. Give half a prepaid card and half a flexible one. Hide one cancellation in the first group and three in the second. Before looking at the cards, ask how often two independent draws from the whole room would disagree. Then let the receptionist ask about payment.
#
# **Check yourself.** What did the group discover?
#
# **Reasoning.** The parent Gini is one half. In each child the split is three to one, so impurity is twice three quarters times one quarter, or 0.375. With equal child sizes the weighted value is also 0.375. The question earns a reduction of 0.125. A payment flag does not determine any individual outcome.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M07.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m07)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Try the final task before opening the worked answers or comparing your approach with a partner.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m07-decision-trees/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m07-decision-trees/lesson.py)
# ## 01 · Open the case file
# Our working file is [bookings.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv). One row represents **one reservation**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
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
# Check for incomplete rows and apparent duplicates. Before changing anything, ask what makes two observations distinct. A repeated feature pattern may describe two different customers. A missing value may be a measurement problem. Inspect a few examples and document why you keep or exclude them.

# %%
print("Incomplete rows", df.isna().any(axis=1).sum())
print("Exact repeats", df.duplicated().sum())
display(df.iloc[:, :7].describe(include="all").T.round(2))

# ## 03 · Ask one useful question
# A receptionist has time for one question. Split bookings according to advance notice. A useful split makes the child groups less mixed than the parent. For a yes/no outcome Gini impurity is 2p(1−p). Imagine drawing two labels independently from that group. Gini is the probability they disagree. A pure group scores zero and a fifty-fifty group scores one half.

# %%
X = df[["lead", "prepaid", "nights"]].iloc[:600]
y = df.cancelled[:600]
V = df[X.columns].iloc[600:800]
v = df.cancelled[600:800]


def gini(p):
    return 2 * p * (1 - p)


p = np.arange(0, 1.01, 0.1)
view = pd.DataFrame({"Gini": gini(p)}, index=p.round(1))
view.index.name = "Cancellation share"
view.columns.name = "Impurity"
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
# Compare **Gini** at cancellation share settings **1.0** and **0.0**. The displayed values are 0 and 0.
#
# Pure groups can contain all cancellations or all stays. A group of one always appears pure. That is why a tree needs a rule about how much evidence belongs in each terminal group.
# **Check yourself.** Is a pure training group necessarily reliable?
#
# **Reasoning.** A single cancellation produces perfect purity and very little information about tomorrow.
# ## 04 · Compare weighted improvements
# Give each child a weight equal to its share of all bookings. A perfectly pure group of two cannot dominate the other 598. Subtract the weighted child impurity from the parent impurity to measure gain. A tree searches candidate thresholds across features and selects a good immediate improvement, then repeats within each child.

# %%
def gain(cut):
    left = X.lead <= cut
    return (
        gini(y.mean())
        - left.mean() * gini(y[left].mean())
        - (1 - left.mean()) * gini(y[left].mean())
    )


cuts = range(10, 111, 10)
view = pd.DataFrame(
    {"Impurity reduction": [gain(t) for t in cuts]}, index=cuts
)
print(view.idxmax())
view.index.name = "Lead time cutoff"
view.columns.name = "Weighted gain"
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
# Compare **Impurity reduction** at lead time cutoff settings **10** and **110**. The displayed values are 0.2643 and 0.018.
#
# The best of ten trial questions can differ from a fitted root because software checks many more boundaries and other inputs. A greedy search chooses locally. It need not find the best possible whole tree.
# ### Method notes
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** What alternative criterion could be used?
#
# **Reasoning.** Entropy measures uncertainty using negative log probabilities. Its reduction is called information gain.
# ## 05 · Follow one reservation
# Begin at the root. A true condition leads left in this diagram. A false condition leads right. A leaf contains the training observations that survived every preceding test. Its class proportions supply estimated probabilities. Try tracing the displayed guest before reading the machine answer.

# %%
from sklearn.tree import DecisionTreeClassifier, plot_tree

tree = DecisionTreeClassifier(max_depth=2, random_state=6).fit(X, y)
display(V.iloc[[0]])
fig, ax = plt.subplots(figsize=(10, 5))
plot_tree(
    tree,
    feature_names=list(X),
    class_names=["Stay", "Cancel"],
    filled=True,
    rounded=True,
    proportion=True,
    ax=ax,
    fontsize=9,
)
plt.show()
print(tree.predict_proba(V.iloc[[0]]))

# Depth counts decisions along a path. Two decisions can create up to four leaves. A high-risk leaf still contains guests who stay. Its colour represents the fitted class composition, not the effect of taking a deposit.
# ### Method notes
#
# **`DecisionTreeClassifier`**  At each node candidate splits compete to reduce label impurity. max_depth limits how long the longest interview may become. min_samples_leaf protects against conclusions supported by too few training examples. A leaf frequency is a coarse probability and can be unstable near a boundary. Inspect a few complete paths.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`predict_proba`**  One incoming row produces one row of class probabilities. Look up the ordering in classes_. The slice [:, 1] keeps the second column for every row. It represents the positive event here because the classes are ordered zero then one. A score needs calibration evidence before using it to provision rooms or staff.
# **Check yourself.** Why do some thresholds end in .5?
#
# **Reasoning.** A midpoint separates consecutive integer observations without ambiguity about a whole day.
# ## 06 · Stop the interview
# A deep tree can capture interactions, including patterns relevant only to prepaid guests. It can also carve out tiny groups based on coincidences. Maximum depth limits questions. Minimum leaf size refuses results based on too few examples. Compare both training and validation as depth grows.

# %%
def quality(d):
    t = DecisionTreeClassifier(max_depth=d, random_state=4).fit(X, y)
    return t.score(X, y), t.score(V, v)


view = pd.DataFrame(
    [quality(i) for i in range(1, 13)],
    index=range(1, 13),
    columns=["Training", "Validation"],
)
view.index.name = "Depth"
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
# At **1** on the depth axis, read **Training** as 0.7283 and **Validation** as 0.735.
#
# A growing gap is a warning about fitting noise. If two models have similar validation results, the smaller interview may be easier to explain and maintain. Check recall when cancellation is relatively rare.
# **Check yourself.** Why could two trees of equal depth cost different amounts?
#
# **Reasoning.** They may use different data sources or stop early for different shares of guests.
# ## 07 · Cut back an existing tree
# Cost-complexity pruning starts with a grown tree. Each extra leaf must earn enough reduction in weighted impurity to justify a penalty called alpha. As the price rises, whole branches disappear. This differs from forbidding a split in advance because a weak first split might unlock a useful second question.

# %%
alphas = [0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]
pruned = [
    DecisionTreeClassifier(ccp_alpha=t, random_state=3).fit(X, y)
    for t in alphas
]
print([m.get_n_leaves() for m in pruned])
view = pd.DataFrame(
    {"Validation": [m.score(V, v) for m in pruned]},
    index=list(map(str, alphas)),
)
view.index.name = "Penalty per leaf"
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
# Compare **Validation** at penalty per leaf settings **0** and **0.002**. The displayed values are 0.695 and 0.705.
#
# Track leaf count alongside score. A reduction from dozens of rules to a handful with little validation cost may be commercially valuable. Compare against the service policy before automating any adverse action.
# **Check yourself.** Does a larger penalty guarantee a more accurate tree?
#
# **Reasoning.** It favours smaller trees. Generalisation can improve or deteriorate.
# ## 08 · From classes to minutes
# A regression tree splits to reduce variation in a number. With squared error, every observation in a leaf receives its mean. A distance-only tree therefore looks like a staircase. Just across a threshold two almost identical journeys can receive different promises. Beyond its largest observed distance the tree keeps returning an outer leaf value.

# %%
from sklearn.tree import DecisionTreeRegressor

d = load_table("delivery")[:450]
km = np.arange(1, 19)
view = pd.DataFrame(
    {
        str(i)
        + " levels": DecisionTreeRegressor(max_depth=i, random_state=3)
        .fit(d[["km"]], d.minutes)
        .predict(pd.DataFrame({"km": km}))
        for i in [2, 5]
    },
    index=km,
)
print(d.km.max())
view.index.name = "Distance in km"
view.columns.name = "Predicted minutes"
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
# At **1** on the distance in km axis, read **2 levels** as 17.5159 and **5 levels** as 13.8571.
#
# The connected points sample the staircase at whole kilometres. The final flat region reflects a modelling limitation. It is dangerous to read it as proof that extra kilometres are free.
# ### Method notes
#
# **`DecisionTreeRegressor`**  Each terminal region predicts a number. Under the default squared-error criterion the fitted value is the mean target among its training records. Within a terminal region, changing an input may initially do nothing. Crossing a boundary can change the prediction discontinuously.
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
# **Check yourself.** What would you do for an unfamiliar long route?
#
# **Reasoning.** Flag it as outside support and use a route estimate or manual quote.
# ## 09 · Compare the same observations
# Compare a two-level interview with up to eight questions. Both trees have the same training rows and input fields. Count classification errors before considering the cost of additional data collection.
#
# Use the same rows for both methods. Subtract the new cost from the original cost. A positive saving favours the new method. A negative value means that case became worse.

# %%
d = df.iloc[600:800]
a1 = tree.predict(V)
a2 = DecisionTreeClassifier(max_depth=8, random_state=6).fit(X, y).predict(V)
before_cost = np.asarray((a1 != v).astype(int), dtype=float)
after_cost = np.asarray((a2 != v).astype(int), dtype=float)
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

# A deeper tree can change a label for a very narrow population. Trace one win and one loss to the leaf and inspect how many historical bookings support it.
# ## 10 · Worked lab · Decision trees and overfitting
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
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

# ### Commit to a human rule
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
# ### Choose a split
# At each node the tree seeks a question that reduces weighted child impurity. For two classes, Gini impurity is 2p(1−p), where p is the cancellation fraction. A pure group has zero impurity and an even split gives 0.5. Weight by child size so a tiny pure leaf cannot dominate.

# %%
from sklearn.tree import DecisionTreeClassifier, export_text
tree = DecisionTreeClassifier(max_depth=2,random_state=7)
tree.fit(X.iloc[:600],y.iloc[:600])
print(export_text(tree,feature_names=list(X.columns)))
print("Root impurity",tree.tree_.impurity[0])
print("Leaf",tree.apply(valid.iloc[:1]),"Risk",tree.predict_proba(valid.iloc[:1])[0,1])

# ### Stop before memorisation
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
# ### Method notes
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
# ## 11 · Independent management brief
# Print one shallow tree and exchange five anonymous bookings with another team. Follow each path by hand. Include an observation equal to a threshold and one just above.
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
# Document the comparison operator at every node. For a split at a fractional day use adjacent feasible integer values. Confirm the leaf proportions against the predicted probability. If an exact threshold is impossible, explain that fact instead of inventing a fractional booking.
#
# **Return to your first call.** A short tree can be audited on paper. Its leaves are claims about groups and need adequate counts. Explain whether your recommendation changed and name the specific result that influenced it.
# **Compare with another method.** Would a panel of different trees earn enough improvement to justify giving up one simple explanation? Explore [Forests, boosting and importance](https://businessanalyticslab.github.io/mlpa/guides/M08.html).
# ## 12 · Method index
#
# |Method|First use|
# |---|---|
# |`append`|Section 10|
# |`arange`|Section 03|
# |`astype`|Section 09|
# |`axhline`|Section 10|
# |`bar`|Section 07|
# |`bar_label`|Section 09|
# |`barh`|Section 09|
# |`binomial`|Section 10|
# |`DataFrame`|Section 03|
# |`DecisionTreeClassifier`|Section 05|
# |`DecisionTreeRegressor`|Section 08|
# |`default_rng`|Section 10|
# |`describe`|Section 02|
# |`duplicated`|Section 02|
# |`fit`|Section 05|
# |`idxmax`|Section 04|
# |`isna`|Section 02|
# |`legend`|Section 03|
# |`mean`|Section 04|
# |`plot`|Section 03|
# |`predict`|Section 08|
# |`predict_proba`|Section 05|
# |`read_csv`|Section 01|
# |`reindex`|Section 09|
# |`score`|Section 06|
# |`subplots`|Section 03|
# |`value_counts`|Section 09|
