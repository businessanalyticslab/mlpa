# Python cell script · M01 · ML workflow and leakage
# https://businessanalyticslab.github.io/mlpa/guides/M01.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M01.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m01-prediction-and-leakage/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m01-prediction-and-leakage/practice.ipynb)
# # M01 · ML workflow and leakage
#
# ### Freeze the checkout clock
#
# A courier is assigned six minutes after checkout. The parcel arrives after 38 minutes. Which information could the checkout screen have used?

# %%
event_minute = {"address": 0, "rider": 6, "support call": 27, "arrival": 38}
print([field for field, minute in event_minute.items() if minute <= 0])

# Only the address is available at checkout. A later service might update the estimate when a rider accepts. The team needs a separate information rule for that moment.
#
# **Check yourself.** Can a random train-test split make later support calls acceptable?
#
# **Reasoning.** No. Splitting records cannot make future evidence available earlier.
# ![Was it known at checkout? Yes — Eligible input. No — Keep it out of the fit.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/M01.png)
# ### The business decision
#
# The customer has one finger on the checkout button. You have five seconds to make a promise. A data scientist offers an almost perfect warning system built on yesterday’s support calls. Would you put it live?
#
# |Question|What matters in this case|
# |---|---|
# |What is one observation?|Order at checkout|
# |What are we trying to learn?|Minutes from order to arrival|
# |Which evidence is unavailable at decision time?|Support request logged later|
# |What can the team do?|Display a longer promise or escalate|
#
# A category error in the forecast changes what customers see. A category error in the data clock makes the whole service impossible.
#
# Predict an outcome before running the case. Compare it with the evidence and give one reason you might change your mind. The final brief asks you to defend your choice.
# ### Try this in class
#
# Write distance, rain, later support and actual time on four slips. Ask a classmate to hide everything that has not happened at checkout. Let the other team build its most accurate rule with all four slips. Score both teams, then ask each to operate before departure.
#
# **Check yourself.** What did the group discover?
#
# **Reasoning.** The team with future information can win the retrospective competition while failing the live demonstration. Check rain too. An actual observation from halfway through the trip cannot substitute for the forecast available to the customer. A valid comparison needs a timestamp for the value, not merely the day of the order.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M01.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m01)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Try the final task before opening the worked answers or comparing your approach with a partner.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m01-prediction-and-leakage/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m01-prediction-and-leakage/lesson.py)
# ## 01 · Open the case file
# Our working file is [delivery.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/delivery.csv). One row represents **order at checkout**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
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

# ## 03 · What counts as learning?
# Suppose a courier writes “add five minutes for rain” into a handbook. That is a rule. A second dispatcher compares historical trips and estimates the allowance from observed delays. That is learning from examples. AI includes both approaches. Early expert systems relied heavily on written rules. Statistical learning made it practical to estimate patterns from records. Modern neural systems can learn representations directly from images and language. The business question still comes first. A cancellation forecast is useless if nobody can act before the driver leaves.

# %%
old = df.iloc[:450].copy()
future = df.iloc[450:].copy()
old["late"] = old.minutes > 40
view = (
    old.groupby(["zone", "rain"])
    .minutes.mean()
    .unstack()
    .rename(columns={0: "Dry", 1: "Rain"})
)
view.index.name = "Service zone"
view.columns.name = "Mean minutes"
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
# At **Central** on the service zone axis, read **Dry** as 30.4314 and **Rain** as 34.8214.
#
# Read across each pair first. A larger wet-weather mean is descriptive evidence. A forecast uses this pattern for an unseen trip. A prescription would decide whether to send another courier and needs evidence about what that action changes.
# **Check yourself.** Can these records tell us what an extra rider would save?
#
# **Reasoning.** No. We have observed journeys and weather, without a controlled comparison of staffing choices.
# ## 04 · Three ways to learn
# Supervised learning gets examples with answers. Predict minutes for regression or a late flag for classification. Unsupervised learning looks for structure without that answer, such as routes with similar characteristics. Reinforcement learning studies repeated actions with feedback. A routing agent might trade immediate speed against leaving another zone short of riders. Historical labels alone cannot tell us rewards for routes we never tried. Decide what kind of feedback the business actually has.

# %%
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

coords = StandardScaler().fit_transform(old[["km", "rain"]])
groups = KMeans(3, n_init=10, random_state=12).fit_predict(coords)
view = old.groupby(groups).late.mean().mul(100).to_frame("Late")
view.index.name = "Route group"
view.columns.name = "Percent late"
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
# Compare **Late** at route group settings **0** and **2**. The displayed values are 0 and 38.961.
#
# The grouping algorithm saw only distance and weather. We attached late outcomes afterwards to interpret the groups. Group 2 has no intrinsic rank. A different seed could rename groups while preserving their members.
# ### Method notes
#
# **`StandardScaler`**  Each column gets its own training mean and scale. A transformed value of two means two fitted standard deviations above that column’s mean. It does not mean twice the original amount. Save these values for later inference. Large outliers can pull both the mean and the scale, so inspect distributions first.
#
# **`fit_transform`**  This convenience method learns a representation and returns transformed training rows. The vocabulary, medians or scaling factors become part of the recipe. To process later examples reuse the same object with transform. Asking for a fresh fit on later rows would move the reference points against which the model was trained.
#
# **`KMeans`**  n_clusters fixes how many centres must be located. n_init asks the algorithm to try several starting arrangements and keep the lowest final inertia. random_state makes those starts repeatable. The reported cluster_centers_ live on the input scale supplied to fit, including any logarithms or standardisation.
#
# **`fit_predict`**  This learns a grouping and returns assignments for the very rows used to create it. The result has one group identifier per row. A label is an arbitrary name. Whether new observations can be assigned later without refitting depends on the clustering algorithm.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** What turns this into a supervised task?
#
# **Reasoning.** Ask for a prediction of late arrival and score it against known outcomes on new trips.
# ## 05 · The information clock
# A support call often arrives after a delay has already begun. The eventual call is an excellent clue when rebuilding yesterday and impossible knowledge at checkout. This is target leakage. Draw a vertical line at the moment of prediction. For every candidate feature ask when it was first recorded, when it reached the system and whether it was later revised. A rain forecast and observed rain are different features. For this simulation assume rain is known at departure.

# %%
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score


def test(cols):
    m = DecisionTreeClassifier(max_depth=3, random_state=7).fit(
        old[cols], old.late
    )
    return [
        100 * balanced_accuracy_score(t.minutes > 40, m.predict(t[cols]))
        for t in [old, future]
    ]


view = pd.DataFrame(
    {
        "Available": test(["km", "rain"]),
        "With future call": test(["km", "rain", "support"]),
    },
    index=["Earlier", "Later"],
)
view.index.name = "Orders"
view.columns.name = "Balanced accuracy (%)"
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
# At **Earlier** on the orders axis, read **Available** as 88.4294 and **With future call** as 100.
#
# Balanced accuracy gives equal weight to identifying late and on-time journeys. Even a chronological split cannot rescue a feature created after the decision. The better-looking column may simply be answering a much easier retrospective question.
# ### Method notes
#
# **`DecisionTreeClassifier`**  At each node candidate splits compete to reduce label impurity. max_depth limits how long the longest interview may become. min_samples_leaf protects against conclusions supported by too few training examples. A leaf frequency is a coarse probability and can be unstable near a boundary. Inspect a few complete paths.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** When could a support call become valid?
#
# **Reasoning.** At a later intervention time if the call has already arrived and the outcome still lies ahead. Build a new dataset for that decision.
# ## 06 · Earn the right to complicate
# A baseline is a policy someone could actually use tomorrow. Predicting the training mean needs no route information. A group mean uses one lookup per zone. A fitted line shares evidence across distances. Compare all three on exactly the same trips. An absolute error is a miss in either direction measured in minutes. Averaging it prices an early and a late prediction equally, which may be inappropriate for a guarantee.

# %%
from sklearn.linear_model import LinearRegression

line = LinearRegression().fit(old[["km"]], old.minutes)
pred = pd.DataFrame(
    {
        "One mean": old.minutes.mean(),
        "Zone mean": future.zone.map(old.groupby("zone").minutes.mean()),
        "Distance": line.predict(future[["km"]]),
    },
    index=future.index,
)
view = pred.sub(future.minutes, axis=0).abs().groupby(future.zone).mean()
view.index.name = "Future zone"
view.columns.name = "Mean absolute error in minutes"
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
# At **Central** on the future zone axis, read **One mean** as 9.7545 and **Zone mean** as 9.7929.
#
# A manager can judge whether the improvement pays for a live distance feed. Compare errors within both zones. When the volume mix changes, a single overall average gives more influence to the busier zone.
# ### Method notes
#
# **`LinearRegression`**  Fitting minimises the sum of squared residuals. The default intercept allows a vertical offset. After training, coef_ follows the columns of the design table and intercept_ holds the starting level. Check both against a hand calculation on one row before interpreting individual coefficients.
#
# **`map`**  A dictionary mapping replaces each known input with its associated output and typically yields a missing value for an absent key. List the unmapped source values before using the result as a grouping variable.
# **Check yourself.** What would make the simple lookup attractive?
#
# **Reasoning.** If errors are comparable and the distance feed is expensive or unreliable, the lookup may be easier to maintain.
# ## 07 · A rehearsal for launch
# Random splitting assumes records can reasonably substitute for one another. Repeated customers may need to travel together into one partition. A future launch needs a later test period. Here a road change separates the earlier and later orders. Keep an internal validation window for choices. The later data in this demonstration have already been inspected, so a genuinely independent launch estimate requires fresh records.

# %%
from sklearn.metrics import mean_absolute_error

r = []
for end in [150, 225, 300, 375, 450, 525]:
    train = df.iloc[:end]
    check = df.iloc[end : end + 75]
    model = LinearRegression().fit(train[["km", "rain"]], train.minutes)
    err = check.minutes - model.predict(check[["km", "rain"]])
    r.append([end, err.abs().mean(), err.mean()])
view = pd.DataFrame(
    r, columns=["End", "Absolute miss", "Signed miss"]
).set_index("End")
view.index.name = "Training orders"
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
# At **375** on the training orders axis, read **Absolute miss** as 2.1059 and **Signed miss** as 0.3723.
#
# Each point answers a different historical launch question. A positive signed error means deliveries took longer than promised. Positive and negative misses can cancel even when passengers notice substantial errors. Keep the absolute line visible.
# **Check yourself.** Why might a later model improve again?
#
# **Reasoning.** Its growing training set begins to contain examples of the new operating conditions.
# ## 08 · Turn a prediction into a promise
# The output of a regression can be a planning estimate or the starting point for a customer promise. Adding a buffer buys reliability by advertising a longer wait. A very generous promise could lose sales even if it prevents every breach. Here we count late trips and unusually conservative promises separately. There is no recorded conversion response. Treat loss of orders as an unanswered commercial question.

# %%
estimate = line.predict(future[["km"]])
gap = future.minutes - estimate
view = pd.DataFrame(
    [
        [b, 100 * (gap > b).mean(), 100 * (gap < b - 10).mean()]
        for b in range(0, 19, 3)
    ],
    columns=["Buffer", "Miss promise", "Overstate by >10 min"],
).set_index("Buffer")
view.index.name = "Extra minutes"
view.columns.name = "Share of later trips (%)"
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
# At **0** on the extra minutes axis, read **Miss promise** as 80 and **Overstate by >10 min** as 0.
#
# The two curves capture different harms and need not sum to 100. A trip that arrives five minutes early creates neither harm. The crossing does not imply an optimal policy unless someone specifies the cost of both mistakes.
# **Check yourself.** What should the pilot measure?
#
# **Reasoning.** Randomise feasible promises within service constraints and track checkout completion, complaints and repeat use alongside lateness.
# ## 09 · Worked lab · ML workflow and leakage
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### What does a machine actually learn?
#
# A dispatcher can write a rule such as “warn the customer when the route exceeds nine kilometres.” A learning algorithm takes historical examples, compares candidate rules and chooses one according to a numerical criterion. The **algorithm** is the procedure for finding the rule. The **model** is what remains after fitting, ready to accept a new order. The **policy** decides how to act on its output. You can change the warning threshold without teaching the model anything new.
#
# ### Turn the business question into rows
#
# Picture one order placed at 12:10. The route is eight kilometres and it is raining. It arrives at 12:54. The input row is a set of features available at 12:10. Its later label is 44 minutes. If the service promise is 40 minutes, we could instead label this order 1 for late. The same order supports two different models.
#
# | Question | Target or feedback | Form of learning |
# |---|---|---|
# | When will lunch arrive? | Observed minutes | Supervised regression |
# | Will it exceed 40 minutes? | Late or on time | Supervised classification |
# | Which customers behave similarly? | No assigned group | Unsupervised clustering |
# | Which offer should we try next? | Response to the offer actually shown | Sequential learning from rewards |
#
# **Features** are commonly written as X, with one row per order and one column per attribute. The letter y denotes the target values in the same row order. A single order can have multiple inputs and just one target. Shuffling X separately from y destroys that connection.
#
# ### Learning, choosing and examining
#
# Consider three rules predicting a duration of 30, 40 and 50 minutes for our 44-minute trip. Their absolute errors are 14, 4 and 6. If every error minute costs the same, the middle rule does best here. Across a fleet we need a summary over many trips. The quantity used to penalise an error is called a **loss**. Fitting searches for parameters that make training loss small. Even perfect recall of yesterday’s orders would be useless if tomorrow’s orders are different.
#
# Use **training** data to learn, **validation** data to choose settings and **test** data to estimate performance after your choices are frozen. Think of exercises, a mock exam and an unseen exam. Repeatedly revising the model in response to the final score turns the exam into another practice set. Here the most recent period also lets us ask whether the operating environment changed.
#
# ### Read the lab without knowing decision trees yet
#
# The tree asks questions such as “Is the trip longer than nine kilometres?” It uses historical labels to decide which questions help most. A depth limit restricts how many successive questions it can ask. In the lab, `fit` learns from old orders and `predict` applies the learned questions to unseen inputs. M07 opens the tree and explains how it selects questions.
#
# **Pause.** The platform records its final refund amount perfectly. Can you use it to forecast late orders at checkout? No. Availability at the moment of action matters more than its correlation with the outcome.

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

# ### Write the prediction contract
# A feature is an input available at decision time. The label is the outcome learned later. Predicting minutes is regression. Predicting whether a deadline is missed is classification. Both are supervised because past labels guide learning. Grouping customers without such a label is unsupervised.

# %%
old = df.iloc[:450].copy()
old["late"] = (old.minutes > 40).astype(int)
print(old.head())
print(old.late.value_counts())

# At checkout the system knows distance, zone and rain. Minutes and the simulated support flag arrive later. Training on information from the future is target leakage.
# ### Draw the feature timeline
#
# |Moment|Available field|Use at checkout?|
# |---|---|---|
# |Before payment|Delivery distance|Yes|
# |Checkout|Current rain flag|Yes|
# |After arrival|Duration|Target only|
# |After complaint|Support flag|No|
#
# A feature is admissible only if the same value would exist when the live decision is made. A later database export can obscure this timing.
# ### Challenge a baseline
# Train on the first 300 orders and validate on the next 150. Keep the validation rows out of fitting. A constant majority decision provides a baseline. Accuracy gives each order one vote, even when missing a late delivery is expensive.

# %%
from sklearn.tree import DecisionTreeClassifier
train, valid = old.iloc[:300],old.iloc[300:]
def predict(cols):
    tree = DecisionTreeClassifier(max_depth=3,random_state=4)
    tree.fit(train[cols],train.late)
    return tree.predict(valid[cols])
pred = {"Majority":np.repeat(train.late.mode()[0],len(valid)),
        "Checkout":predict(["km","rain"]),"Leaked":predict(["km","rain","support"])}
scores = {}
for name,p in pred.items():
    scores[name] = (p==valid.late).mean()
    print(name,round(scores[name],3),"missed late",((p==0)&(valid.late==1)).sum())

# ### Find the shortcut

# %%
print(pd.crosstab(old.support,old.late))
plt.bar(scores.keys(), scores.values(),color=["grey","#0072B2","#D55E00"])
plt.ylim(0,1)
plt.ylabel("Validation accuracy")
plt.title("A perfect score from a future field")
plt.show()

# In this simulation every late order generates a support flag. Even a correct chronological split cannot rescue an unavailable feature. Reserve a final test batch for one evaluation after the workflow is fixed.
# ### Reading the result
# The majority rule misses 34 late orders. The checkout tree misses 12. The perfect model relies on a later field.
# ### In class · 15 minutes
# Draw a checkout → arrival → complaint timeline. Create a 35-minute target, compare distance alone with distance plus rain, and count missed late orders. Explain why support is still invalid even if it no longer perfectly matches.
#
# **Exit question** · Which field leaks the future? Choose between “Complaint after delivery” and “Rain at checkout”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`choice`**  Random draws come from a sequence or an integer range. A size tuple specifies the output shape. Replacement permits repeated positions, an essential feature in ordinary bootstrap resampling.
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`where`**  With a condition and two alternatives, the result uses the first alternative at true positions and the second elsewhere. Both argument expressions can be evaluated before selection. Use a guarded numerical operation when an invalid division is possible.
#
# **`crosstab`**  With two categorical inputs the default cells contain counts. Normalising across rows changes each row into a conditional distribution. Confirm which axis supplies the population before interpreting a percentage.
# ## 10 · Independent management brief
# Draw three clocks for checkout, dispatch and arrival. Place every column on the earliest clock that can supply it. Prepare a second warning at dispatch with one extra field that could genuinely be collected by then.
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
# A dispatch-only variable might be a rider assignment timestamp. Label elapsed time already spent separately from remaining travel. Rebuild historical rows at that moment and replay the dispatch rule on later dates. Keep support calls recorded after dispatch outside the feature list.
#
# **Return to your first call.** A category error in the forecast changes what customers see. A category error in the data clock makes the whole service impossible. Explain whether your recommendation changed and name the specific result that influenced it.
# **Compare with another method.** Delivery time can shift after roadworks. Is a model with perfectly legal inputs still safe to use? Explore [Monitoring and drift](https://businessanalyticslab.github.io/mlpa/guides/M14.html).
# ## 11 · Method index
#
# |Method|First use|
# |---|---|
# |`append`|Section 07|
# |`arange`|Section 09|
# |`astype`|Section 09|
# |`bar`|Section 03|
# |`binomial`|Section 09|
# |`choice`|Section 09|
# |`copy`|Section 03|
# |`crosstab`|Section 09|
# |`DataFrame`|Section 05|
# |`DecisionTreeClassifier`|Section 05|
# |`default_rng`|Section 09|
# |`describe`|Section 02|
# |`duplicated`|Section 02|
# |`fit`|Section 05|
# |`fit_predict`|Section 04|
# |`fit_transform`|Section 04|
# |`groupby`|Section 03|
# |`isna`|Section 02|
# |`items`|Section 09|
# |`KMeans`|Section 04|
# |`legend`|Section 03|
# |`LinearRegression`|Section 06|
# |`mean`|Section 03|
# |`plot`|Section 07|
# |`predict`|Section 05|
# |`read_csv`|Section 01|
# |`set_index`|Section 07|
# |`StandardScaler`|Section 04|
# |`subplots`|Section 03|
# |`value_counts`|Section 09|
# |`where`|Section 09|
