# Python cell script · S01 · The scikit-learn workflow
# https://businessanalyticslab.github.io/mlpa/guides/S01.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/S01.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s01-scikit-learn-workflow/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s01-scikit-learn-workflow/practice.ipynb)
# # S01 · The scikit-learn workflow
#
# Your analyst goes on leave on Friday. On Saturday a new reservation plan appears and one booking arrives without lead time. Can the duty manager score it safely without rebuilding the model?
#
# ### What you will decide
#
# A preparation mistake can affect every future guest at once. Reproducing the exact transformations is a management control.
#
# |Question|Case definition|
# |---|---|
# |What does one observation represent?|One reservation|
# |What do we want to learn?|Cancellation indicator|
# |What information must stay outside the inputs?|Final booking status|
# |What happens after scoring?|Return a probability with a manual fallback|
#
# **Make a first call.** Write the action you would authorise today and one piece of evidence that could change it. Keep the note until the final briefing. If you work in a team, ask one person to represent the customer, another to defend the budget and a third to check how the evidence was collected.
#
# ### Choose a path
#
# |Session|Activity|Your output|
# |---|---|---|
# |1 · See the model|Explore the first 6 visual explanations|A sketch and a prediction in your own words|
# |2 · Change the setting|Move the method into the cinema case|A decision with a numerical comparison|
# |3 · Check the reasoning|Run the worked lab and compare with M04|A reproducible test and a limitation|
# |4 · Defend the decision|Complete the independent brief and practice file|A short recommendation for management|
#
# Start with the pictures. Move the controls in the [interactive guide](https://businessanalyticslab.github.io/mlpa/guides/S01.html), inspect a surprising result and try the question before opening its answer. In Colab run the cells from the beginning. Each case starts a fresh analysis and can reuse names from the previous one. In Spyder use the cell markers in the [Python file](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/s01-scikit-learn-workflow/lesson.py). The saved tables are a reference for checking your own run. Randomised fits, runtime measurements and small numerical details can vary across installations.
#
# The practice notebook contains a separate brief for your team.
# ### Pass a booking down the desk
#
# Assign four students the jobs of receiving a row, filling missing values, encoding the plan and making a prediction. Give the second student a card with the training median and the third a list of known plans. Introduce an unfamiliar plan halfway through.
#
# **Check yourself.** What should we notice?
#
# **Reasoning.** No person should recompute a training statistic from the arriving guest. Capture the unknown plan as an exception. The model could return a plausible probability anyway. A reproducible handover records what was learned and what should happen outside the supported cases.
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

# **Review decision.** Reserve final booking status for the appropriate later audit. Name a field that would become unreliable if the source software changed. Who should be notified before the next prediction?
# ## 03 · Build a contract for one booking
# Think of the model as a station on the reservation desk. Each arriving row must have the same fields, units and meanings. X is a rectangular table of inputs. The target y is a separate sequence with one answer per row. A double pair of brackets keeps one feature two-dimensional. A single pair selects a Series. Passing an outcome into X would let the desk read the answer during training.

# %%
X = df[["lead", "nights"]].copy()
X["plan"] = df.prepaid.map({0: "Flexible", 1: "Prepaid"})
y = df.cancelled
X.loc[X.index % 17 == 0, "lead"] = np.nan
print(X.shape, y.shape)
display(X.iloc[[0]])
view = pd.DataFrame({"Missing": X.isna().sum(), "Distinct": X.nunique()})
view.index.name = "Input"
view.columns.name = "Count"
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
# At **lead** on the input axis, read **Missing** as 59 and **Distinct** as 120.
#
# Every seventeenth lead time is deliberately hidden to test the workflow. Missing is different from zero days. The plan is text because future reservation software may supply labels instead of numeric codes.
# ### Check the calculation
#
# Locate the first observation by position. Check the units before interpreting its values.

# %%
print(view.iloc[0].round(4))

# ### Method notes
#
# **`map`**  A dictionary mapping replaces each known input with its associated output and typically yields a missing value for an absent key. List the unmapped source values before using the result as a grouping variable.
#
# **`isna`**  This test produces a Boolean marker for each missing value. Ordinary equality against a missing value is unreliable. Combine the markers by row to count people affected and by column to locate the source of the problem.
#
# **`nunique`**  Distinct counts ignore missing observations by default. To detect duplicate keys, compare the count with the number of present records and check missingness separately. A unique value in one extract may be reused across days.
# **Check yourself.** Why keep a row as X.iloc[[0]]?
#
# **Reasoning.** The outer list selects rows while retaining the table shape and names required by the transformer.
# ## 04 · Fit a reusable preparation recipe
# An estimator is an object with a fit method. A transformer learns a rule during fit and applies it during transform. Median imputation learns a typical value to supply when lead time is absent. Standardisation subtracts a training average and divides by a training standard deviation. A one-hot encoder makes an indicator column for each observed category. ColumnTransformer applies different recipes to different fields, then joins the outputs horizontally.

# %%
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
prep = ColumnTransformer(
    [
        ("num", numbers, ["lead", "nights"]),
        (
            "plan",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ["plan"],
        ),
    ],
    verbose_feature_names_out=False,
)
Z = prep.fit_transform(X.iloc[:600])
view = pd.DataFrame(Z[:3], columns=prep.get_feature_names_out()).T
view.columns = ["First", "Second", "Third"]
view.index.name = "Transformed feature"
view.columns.name = "Value supplied to model"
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
# At **plan_Prepaid** on the transformed feature axis, read **First** as 0 and **Second** as 1.
#
# The first lead value used the training median before scaling. A negative number now means below the fitted average. The two plan columns are lights that turn on for particular categories. Their values remain zero or one.
# ### Check the calculation
#
# Inspect the range of the displayed values in each column. The minimum and maximum may belong to different rows.

# %%
display(view.agg(['min','max']).round(4))

# ### Method notes
#
# **`make_pipeline`**  Follow the arguments from left to right like stations at an airport. Each intermediate station must know how to transform a table. The final station makes the decision or estimate. A validation routine can copy and fit this entire chain in each round, protecting the validation rows from the learning steps.
#
# **`SimpleImputer`**  The fitted object stores a fill value per column. A median is robust to a few extreme readings, but replacing many missing observations with the same value can artificially narrow a distribution. Investigate why the field is absent and whether the same process will operate after launch.
#
# **`StandardScaler`**  Each column gets its own training mean and scale. A transformed value of two means two fitted standard deviations above that column’s mean. It does not mean twice the original amount. Save these values for later inference. Large outliers can pull both the mean and the scale, so inspect distributions first.
#
# **`ColumnTransformer`**  Each tuple contains a name, a preparation object and a column selection. The branches run on their assigned columns before their results are combined. Columns left out of the specification are dropped by default. Check output names against the list approved for live use.
#
# **`OneHotEncoder`**  A fitted encoder remembers which categories existed in training. Each indicator is a separate input. Ignoring an unknown level allows processing to continue with an all-zero block. Capture an operational warning for that case because a new product can behave differently from the familiar ones.
#
# **`fit_transform`**  This convenience method learns a representation and returns transformed training rows. The vocabulary, medians or scaling factors become part of the recipe. To process later examples reuse the same object with transform. Asking for a fresh fit on later rows would move the reference points against which the model was trained.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** Why avoid fitting on all rows?
#
# **Reasoning.** Even an imputer learns about the distribution. Future records must have no influence on preparation.
# ## 05 · Connect the steps
# A Pipeline carries a row through preparation and a final estimator. Calling fit learns both from the supplied training rows. Calling predict_proba applies the stored preparation and returns one probability column per class. Read classes_ before assuming which column is cancellation. Predict converts evidence to a class under the estimator’s decision rule. It has no access to the number of people working the phones.

# %%
from sklearn.linear_model import LogisticRegression

pipe = make_pipeline(prep, LogisticRegression(max_iter=1000))
pipe.fit(X[:600], y[:600])
print(pipe.classes_)
p = pipe.predict_proba(X[600:606])
print(pipe.predict(X[600:606]))
view = pd.DataFrame(p, columns=["Stay", "Cancel"], index=range(601, 607))
view.index.name = "Booking"
view.columns.name = "Estimated probability"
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
# At **601** on the booking axis, read **Stay** as 0.8905 and **Cancel** as 0.1095.
#
# The paired bars sum to one for each row. The model can prefer stay while still assigning a meaningful risk of cancellation. A separate policy might review any probability above 0.3 if intervention is inexpensive.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# ### Method notes
#
# **`LogisticRegression`**  The word regression refers to fitting the underlying score. The estimator produces class probabilities and class decisions. Its default regularisation discourages very large coefficients. C controls the inverse strength of that penalty. max_iter is a limit for the numerical solver. Increasing it can help convergence but does not add new evidence.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`predict_proba`**  One incoming row produces one row of class probabilities. Look up the ordering in classes_. The slice [:, 1] keeps the second column for every row. It represents the positive event here because the classes are ordered zero then one. A score needs calibration evidence before using it to provision rooms or staff.
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** Which method should a ranking team request?
#
# **Reasoning.** Use predict_proba and select the relevant class column. Hard labels discard the ordering inside a class.
# ## 06 · Make validation independent
# Imagine four exam rooms. In each round three rooms provide examples and the remaining room grades a freshly fitted recipe. Stratification keeps the cancellation share similar across rooms. A shuffled design is defensible here because bookings are simulated as independent observations. With repeat guests we would split by guest instead. Pass the entire pipeline into cross-validation to refit every learned preparation step inside each training fold.

# %%
from sklearn.model_selection import StratifiedKFold, cross_validate

folds = StratifiedKFold(4, shuffle=True, random_state=9)
scores = cross_validate(
    pipe,
    X[:800],
    y[:800],
    cv=folds,
    scoring="neg_log_loss",
    return_train_score=True,
)
view = pd.DataFrame(
    {
        "Training": -scores["train_score"],
        "Validation": -scores["test_score"],
    },
    index=range(1, 5),
)
view.index.name = "Fold"
view.columns.name = "Log loss"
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
# At **3** on the fold axis, read **Training** as 0.5018 and **Validation** as 0.553.
#
# Log loss punishes confident errors strongly. Scikit-learn uses a higher-is-better score for selection, so we undo the negative sign before reporting loss. The fold spread shows sensitivity to this partition. It is not a confidence interval.
# ### Check the calculation
#
# Inspect the last two rows. These are selected by position. Check how the source table was ordered before treating them as the latest observations.

# %%
display(view.tail(2).round(3))

# **Check yourself.** Why store the random seed?
#
# **Reasoning.** It lets another analyst reconstruct these rooms. One reproducible partition alone cannot establish stability.
# ## 07 · Choose settings before the final test
# A coefficient is learned during fitting. A hyperparameter is a choice made outside that fitting step. In logistic regression C controls how freely coefficients can grow. A smaller C applies stronger shrinkage. GridSearchCV tries each candidate on the same validation folds, averages its scores and refits the selected recipe. The double underscore separates the pipeline step from its parameter.

# %%
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    pipe,
    {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10, 100]},
    scoring="neg_log_loss",
    cv=folds,
)
search.fit(X[:800], y[:800])
print(search.best_params_)
view = pd.DataFrame(
    {"Mean loss": -search.cv_results_["mean_test_score"]},
    index=[".001", ".01", ".1", "1", "10", "100"],
)
view.index.name = "C"
view.columns.name = "Validation log loss"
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
# Compare **Mean loss** at c settings **.001** and **1**. The displayed values are 0.603 and 0.5196.
#
# Small changes at the bottom of the curve may be inconsequential. If several recipes are close, specify a simplicity rule in advance. Repeatedly changing the grid after seeing the last 200 outcomes would make them part of model selection.
# ### Check the calculation
#
# Read the simple column averages. Each plotted row receives equal weight regardless of how many observations it represents.

# %%
print(view.mean().round(4))

# ### Method notes
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
# **Check yourself.** Can the best validation score be optimistic?
#
# **Reasoning.** Yes. We selected the most flattering result among several noisy estimates. A separate test is useful.
# ## 08 · Hand the model to another shift
# Inference is the act of applying a fitted recipe to a new row. The future booking has no cancellation label. An unseen plan can be encoded as zeros by the configured encoder, which prevents a crash but supplies no evidence that the model understands a new product. Flag this situation for manual review. A successful function call establishes technical compatibility only.

# %%
from sklearn.metrics import log_loss

best = search.best_estimator_
print(log_loss(y[800:], best.predict_proba(X[800:])))
requests = pd.DataFrame(
    {
        "lead": [20, 20, np.nan, 20],
        "nights": [2] * 4,
        "plan": ["Flexible", "Prepaid", "Flexible", "Corporate"],
    }
)
print(requests.plan.isin(X.plan.unique()))
view = pd.DataFrame(
    {"Cancellation": best.predict_proba(requests)[:, 1]},
    index=["Flexible", "Prepaid", "No lead", "New plan"],
)
view.index.name = "Request"
view.columns.name = "Probability"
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
# Compare **Cancellation** at request settings **New plan** and **Flexible**. The displayed values are 0.0696 and 0.1059.
#
# The first two rows differ only in plan. Their gap is a model comparison. It cannot establish what would happen if the hotel persuaded the same guest to prepay. The last row should go to a person even if its probability seems ordinary.
# ### Check the calculation
#
# Look at the last row in isolation and reconstruct its position on the chart.

# %%
print(view.iloc[-1].round(4))

# ### Method notes
#
# **`log_loss`**  The metric reads the probability assigned to the observed outcome. It averages negative log probabilities, so lower is preferable. A confident prediction in the wrong direction can dominate many mild errors. Supply the probability matrix in the correct class order, not hard labels.
# **Check yourself.** What should an acceptance test contain?
#
# **Reasoning.** A familiar row, a missing field, a new category and an invalid value such as negative nights. Reject impossible inputs before scoring.
# ## 09 · Compare the same observations
# Use the fitted pipeline from the first case. Compare it with issuing the historical average cancellation rate to every booking. Grade probabilities directly against the binary outcome.
#
# The unit on the report is **squared probability error**. Call the current arrangement A and the proposed alternative B. Lower cost is better. To compare them fairly, retain both outcomes on the same row. An easy case should help both methods, and a difficult case should challenge both. Comparing A on an ordinary Monday and B during a disruption would mix a change of method with a change of workload.
#
# We will subtract B from A. A positive number means the proposed change saves something. A negative number means it makes this case worse. This convention is easy to reverse by accident, so check the first observation by hand before showing the result to a manager.

# %%
d = df.iloc[800:]
hist = df[:800]
rate = hist.cancelled.mean()
p = best.predict_proba(X[800:])[:, 1]
before_cost = np.asarray((d.cancelled - rate) ** 2, dtype=float)
after_cost = np.asarray((d.cancelled - p) ** 2, dtype=float)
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

# The challenger uses lead time, nights and plan. A better score among prepaid guests could be hidden by a larger flexible group. The exercise reuses the demonstration holdout for explanation. Try covering the totals and reading only the three bars. What conclusion would you draw? Now recover the sizes of gains and losses. Explain why a majority vote over cases need not agree with the total saving.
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
# Hand off a pipeline to a new theatre. Make every input numeric and verify that an incoming record with fields in the wrong order is detected. The venue runs one screening of each of three film categories every day. Each auditorium has 160 seats. The manager must plan before the doors open. Advance reservations, posted ticket price, a pre-show rating and weekend status are available. Final occupancy is the answer. The busy flag is calculated from that answer at 110 seats. Both would leak the future if used as predictors.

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

# **Check yourself.** Can the weekly averages agree while every individual forecast is wrong?
#
# **Reasoning.** Yes. High and low errors can offset. Rearranging predictions across shows preserves the weekly mean.
# ## 15 · Rehearse the settings
# Change one choice at a time. Here that choice is c. Each candidate receives the same training examples and the same rehearsal dates. A fresh estimator prevents information from one trial spilling into the next. Square the difference between probability and the zero-or-one busy flag. This Brier score rewards honest probability estimates. A prediction of 0.8 costs 0.04 when the room is busy and 0.64 otherwise.

# %%
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def screen(v):
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=v, max_iter=1200)
    )
    model.fit(features[build], truth[build])
    p = pd.Series(model.predict_proba(features)[:, 1], index=cin.index)
    cost = (truth - p) ** 2
    return model, p, cost


grid = [0.001, 0.01, 0.1, 1, 10, 100]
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
# At **10** on the c axis, read **Training** as 0.0573 and **Rehearsal** as 0.0783.
#
# A low training value is useful for diagnosing fit. It is a poor reason to prefer a model in isolation. Compare the size of any rehearsal improvement with the cost of another feature, a slower process or an extra staffing commitment. The final block is still sealed.
# ### Check the calculation
#
# Place the first and last observations side by side. Check whether looking only at these two would hide a reversal in the middle.

# %%
display(view.iloc[[0,-1]].round(3))

# ### Method notes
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
# At **381** on the record axis, read **Chance of a crowd** as 0.0017 and **Observed** as 0.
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
# At **Comedy** on the programme axis, read **Simple** as 0.1682 and **Candidate** as 0.0875.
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
# At **6** on the shortfall multiplier axis, read **Simple** as 180 and **Candidate** as 211.4286.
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
# At **1** on the week removed axis, read **With one week removed** as 0.069 and **Full period** as 0.0625.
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
# ## 20 · Worked lab · Classification metrics and cost
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### A score is only useful after you choose an action
#
# Stand at the hotel desk with 200 reservations and 50 calls. The model supplies one continuous score per booking. The manager needs a yes or no decision. A threshold says “call if the score reaches this level”. A capacity rule says “take the highest scores until we run out of time”. A fixed threshold may produce far more calls on a busy day. A fixed count can force low-value calls on a quiet one.
#
# ### Read a confusion matrix in two directions
#
# Assign “positive” to cancellation. A positive prediction places the guest on the call list. The true outcome comes from historical reservations, before a new policy changes behaviour. In our worked case the 50 selected include 28 cancellations and 22 stays. Among the 150 others, 31 cancelled and 119 stayed.
#
# Read down the selected column to answer the caller’s question. Of the people I call, how many were at risk? Precision is 28/50. Read along the cancelled row to answer the manager’s question. How many of the cancellations did we cover? Recall, also called sensitivity, is 28/59. Specificity is 119/141 among guests who stayed. Accuracy counts correct decisions of either kind, 147/200. Always predicting stay gets 141/200 right and catches no cancellations.
#
# The F1 score is 2 × TP divided by 2 × TP + FP + FN. This gives 56/109, about 0.514. It balances precision and recall without assigning a rupee value to either error. A hotel with real costs should examine those costs directly.
#
# ### Move the threshold one guest at a time
#
# Lowering a threshold adds guests. Recall cannot decrease. Precision can move either way. A precision–recall curve traces these pairs. A ROC curve instead plots recall against the false positive rate, FP divided by all actual stays. ROC AUC describes how often a randomly chosen canceller outranks a randomly chosen guest who stayed, giving ties half credit. Neither area tells us the exact gain at capacity 50.
#
# ### Derive a call rule
#
# Suppose a successful rescue is worth ₹200 and a call prevents half of otherwise certain cancellations. Expected recovery is risk × 0.5 × ₹200. Pay ₹40 only if this exceeds the cost. Break-even risk is 0.40. At 0.60 the expected net is ₹20. If only one in five can be persuaded, even risk 1 barely covers cost.
#
# **Pause.** Would you treat a fall in measured cancellations after calling as proof the old predictions were poor? The action can change the outcome. Keep a randomised comparison group to estimate that effect. The historical confusion matrix evaluates identification, while an experiment evaluates intervention.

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

# ### 01 / Turn scores into decisions
# Recreate M04. A threshold of 0.5 is one policy. Sorting risk from high to low enforces capacity directly. Stable sorting uses booking order to break ties.

# %%
from sklearn.linear_model import LogisticRegression
features = ["lead","prepaid","nights"]
X, y = df[features], df.cancelled
model = LogisticRegression().fit(X.iloc[:600], y.iloc[:600])
risk = model.predict_proba(X.iloc[600:800])[:,1]
actual = y.iloc[600:800].to_numpy()
order = np.argsort(-risk,kind="stable")
print("Calls at 0.5",(risk>=.5).sum())
print("First 5 booking rows",600+order[:5])

# ### Audit the 50-call policy
#
# |Actual outcome|Selected|Unselected|
# |---|---|---|
# |Cancelled|28 true positives|31 false negatives|
# |Stayed|22 false positives|119 true negatives|
#
# Total guests = 200. Precision = 28/50. Recall = 28/59. The 22 unnecessary calls and the 31 missed opportunities have different costs.
# ### 02 / Count four outcomes
# A true positive is a selected booking that subsequently cancels in our historical data. Precision is the fraction of calls reaching would-be cancellers. Recall is the fraction of all cancellations covered. They have different denominators.

# %%
from sklearn.metrics import confusion_matrix
def evaluate(n):
    selected = np.zeros(len(risk),dtype=int)
    selected[order[:n]] = 1
    tn,fp,fn,tp = confusion_matrix(actual,selected,labels=[0,1]).ravel()
    return [n,tn,fp,fn,tp,tp/n if n else np.nan,tp/(tp+fn)]
result = pd.DataFrame([evaluate(n) for n in [0,10,20,30,40,50]],
                      columns=["calls","TN","FP","FN","TP","precision","recall"])
print(result.round(3))

# The zero-call policy has undefined precision. For any row, TP + FN equals all cancellations. Precision need not fall with every extra call.
# ### 03 / Price the mistakes
# Charge ₹40 per call and an assumed avoidable loss per missed cancellation. This proxy assumes contacting a future canceller avoids that loss. Test the assumption before using it to forecast savings.

# %%
for loss in [50,100,300]:
    cost = 40*result.calls + loss*result.FN
    print(loss,"best tested capacity",result.calls.loc[cost.idxmin()])
    plt.plot(result.calls,cost,marker="o",label=f"Miss INR {loss}")
plt.xlabel("Calls")
plt.ylabel("Policy cost (INR)")
plt.title("The preferred call volume depends on avoidable loss")
plt.legend()
plt.show()

# A guest at high risk might ignore reminders. Randomly withhold some calls among equally eligible guests and compare net contribution. Risk and responsiveness answer different questions.
# ### Reading the result
# With 50 calls, 28 cancellations are reached and 31 missed. That gives 56% precision and about 47.5% recall.
# ### In class · 15 minutes
# Set the call cost to ₹65 and the missed loss to ₹120. Evaluate every capacity from 0 to 50, plot cost and propose a tie-break. Explain how the best policy changes if only half the missed loss can be avoided.
#
# **Exit question** · Which denominator belongs to recall? Choose between “All actual cancellations” and “All calls”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`argsort`**  The result contains the original positions in sorted order. Use it as a shared ordering for measurements, labels and other aligned fields. This avoids losing the link between a high numerical value and its owner.
#
# **`zeros`**  A zero-initialised buffer is appropriate for accumulated counts. Keep a separate observation mask if unobserved cells must be distinguished from real zeros. Pass dtype explicitly when integer storage matters.
#
# **`confusion_matrix`**  Rows describe observed classes and columns describe predictions. Explicit label order keeps the table stable even when a sample lacks a class. With zero followed by one, reading across both rows yields true negatives, false positives, false negatives and true positives.
#
# **`ravel`**  A flattened array can be a view. The default traversal reads across the last axis first. Keep the original shape and traversal convention with saved features so a future reader can reconstruct the image.
# ## 21 · Compare methods · Logistic regression
# A technically valid pipeline can generate more alerts than anyone can answer. How many would you authorise?
#
# Use this companion case from M04 to compare assumptions. Identify one idea that transfers to the opening decision and one that would give a misleading answer. The exercise uses its own sample and operating assumptions.
# ### From a booking to a probability
#
# A guest either cancels or stays. Until arrival, the hotel faces uncertainty. We want a number that can be added across guests to estimate expected cancellations and ranked to prioritise calls. Fitting an ordinary straight line to zeros and ones can produce values below zero or above one. Logistic regression uses a straight-line score inside a curved transformation.
#
# ### Three ways to describe one risk
#
# A cancellation probability of 0.25 means 25 cancellations per 100 comparable bookings on average. **Odds** compare the two outcomes, 25 to 75 or 1 to 3. The natural logarithm of those odds is about −1.10. Log odds can range across the real line, which makes them convenient for adding feature contributions.
#
# Take the hypothetical score z = −2 + 0.03 × days ahead − 1 × prepaid. With 80 days ahead and no deposit, z = 0.4. The sigmoid turns this into about 0.599. With a deposit the score is −0.6 and the probability is about 0.354. Both predictions concern guests with the same lead time. They describe an association, because people who choose to prepay may differ in other ways.
#
# ### Learn the weights from outcomes
#
# Suppose a guest cancels. A model assigning 0.90 cancellation probability gave that outcome strong support. One assigning 0.10 was surprised. Log loss turns surprise into a number. For a cancellation it is −log(p). For a stay it is −log(1−p). These are the same rule applied to the probability of what actually happened.
#
# | Predicted cancellation risk | Loss if cancelled | Loss if stayed |
# |---:|---:|---:|
# | 0.10 | 2.303 | 0.105 |
# | 0.50 | 0.693 | 0.693 |
# | 0.90 | 0.105 | 2.303 |
#
# Training starts with provisional weights, calculates how the loss would change if each weight moved slightly and updates them. A model that repeatedly underpredicts cancellations for long lead times has evidence to raise their score. Regularisation discourages extreme weights from a few unusual bookings.
#
# ### Probability, ranking and action
#
# A model can put guests in the right order while doubling almost every risk estimate. The call list might remain useful but the hotel could overbook. Test calibration by comparing mean risk and observed fraction in similar bands. A band with only two bookings is weak evidence even when both cancel.
#
# **Check yourself.** Adding a constant to every score keeps the order unchanged. Would the number exceeding 0.5 remain unchanged? It can move because the sigmoid crosses 0.5 at score zero. The next lesson separates the ranking decision from the threshold decision.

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

# ### 01 / Convert evidence into probability
# A linear score z can be any number. The logistic curve 1 / (1 + exp(−z)) maps it to a probability between zero and one. At z = 0 the probability is 0.5. A coefficient adds to log odds, so a one-unit change multiplies the odds by exp(coefficient), holding the other predictors fixed.

# %%
z = np.array([-3,-1,0,1,3])
print(pd.DataFrame({"score":z,"probability":1/(1+np.exp(-z))}))
print(df.iloc[:600].groupby("prepaid").cancelled.mean())

# ### Separate odds and probability
#
# |Probability|Odds for cancellation|Log odds|
# |---|---|---|
# |0.20|1 to 4|−1.386|
# |0.50|1 to 1|0|
# |0.80|4 to 1|1.386|
#
# For p = 0.20 the odds are p/(1−p) = 0.25. Doubling odds gives 0.5, which translates to probability 0.5/1.5 = 0.333. Doubling odds does not double probability.
# ### 02 / Fit on information available at booking
# The model minimises penalised log loss. Assigning extremely small probability to the observed outcome is costly. Column 1 contains the estimated probability of class 1, cancellation.

# %%
from sklearn.linear_model import LogisticRegression
features = ["lead","prepaid","nights"]
X, y = df[features], df.cancelled
model = LogisticRegression().fit(X.iloc[:600], y.iloc[:600])
risk = model.predict_proba(X.iloc[600:800])[:,1]
actual = y.iloc[600:800].to_numpy()
print(model.classes_)
print(pd.Series(model.coef_[0],index=features))
print("Odds multiplier for 10 more days",np.exp(10*model.coef_[0,0]))
print("Expected vs actual cancellations",round(risk.sum()),actual.sum())

# ### 03 / Check calibration
# If 100 bookings receive probability 0.3, approximately 30 cancellations would be consistent with good calibration. Compare predicted and observed fractions within bands and inspect their sample sizes.

# %%
bands = pd.DataFrame({"p":risk,"outcome":actual})
bands["band"] = pd.cut(risk,np.linspace(0,1,6),include_lowest=True)
report = bands.groupby("band",observed=True).agg(n=("p","size"),forecast=("p","mean"),observed=("outcome","mean"))
print(report.round(3))
plt.plot([0,1],[0,1],"--",color="grey")
plt.scatter(report.forecast,report.observed,s=report.n*3)
plt.xlabel("Mean predicted probability")
plt.ylabel("Observed cancellation rate")
plt.title("Larger circles represent more bookings")
plt.show()

# Points above the diagonal indicate underprediction in that band. A tiny band is noisy. A model can rank bookings correctly and still misstate total demand. Deposit status is associated with risk here. Estimating the effect of a new deposit rule requires a different design.
# ### In class · 15 minutes
# Compare predicted and observed cancellations for prepaid and unpaid reservations in the validation batch. Test four versus eight bands and identify one conclusion sensitive to sample size.
#
# **Exit question** · What does a calibrated 0.30 mean? Choose between “About 30 cancellations per 100 similar bookings” and “Every third guest cancels”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.
#
# **`cut`**  Supply ordered boundary values and define which endpoint belongs to each interval. Values outside the supplied limits become missing. Verify the first and final groups, especially when the lower boundary equals a real observation.
#
# **`linspace`**  The third argument counts samples. With both ends included, n samples make n−1 intervals. Use endpoint=False when adjoining grids must share a boundary without sampling that point twice.
# ## 22 · Independent management brief
# Design an acceptance sheet with four bookings. Include a routine prepaid guest, a missing lead time, a novel plan and an impossible length of stay. Specify which rows may proceed and who signs off.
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
# Apply the fitted recipe to the routine guest. The missing lead time may proceed under the approved imputation policy with a flag. Route the new plan to product operations. Reject impossible nights before invoking the estimator. Repeat these examples after every update.
#
# **Return to your first call.** A preparation mistake can affect every future guest at once. Reproducing the exact transformations is a management control. Explain whether your recommendation changed and name the specific result that influenced it.
# ## 23 · Method index
# |Method|First note|
# |---|---|
# |`agg`|Section 04|
# |`append`|Section 15|
# |`argsort`|Section 20|
# |`array`|Section 21|
# |`astype`|Section 18|
# |`between`|Section 13|
# |`binomial`|Section 20|
# |`ColumnTransformer`|Section 04|
# |`confusion_matrix`|Section 20|
# |`cut`|Section 21|
# |`default_rng`|Section 20|
# |`fit`|Section 05|
# |`fit_transform`|Section 04|
# |`get_dummies`|Section 13|
# |`groupby`|Section 13|
# |`idxmax`|Section 05|
# |`idxmin`|Section 13|
# |`isna`|Section 03|
# |`linspace`|Section 21|
# |`log_loss`|Section 08|
# |`LogisticRegression`|Section 05|
# |`make_pipeline`|Section 04|
# |`map`|Section 03|
# |`mean`|Section 07|
# |`nunique`|Section 03|
# |`OneHotEncoder`|Section 04|
# |`predict`|Section 05|
# |`predict_proba`|Section 05|
# |`ravel`|Section 20|
# |`SimpleImputer`|Section 04|
# |`StandardScaler`|Section 04|
# |`value_counts`|Section 17|
# |`zeros`|Section 20|
