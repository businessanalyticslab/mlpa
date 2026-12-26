# Python cell script · S01 · The scikit-learn workflow
# https://businessanalyticslab.github.io/mlpa/guides/S01.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/S01.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s01-scikit-learn-workflow/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s01-scikit-learn-workflow/practice.ipynb)
# # S01 · The scikit-learn workflow
#
# ### Score one new booking
#
# A new guest leaves lead time blank. The desk has three earlier observations of 5, 20 and 80 days. Which value should travel with the model?

# %%
from sklearn.impute import SimpleImputer
import numpy as np

desk = SimpleImputer(strategy="median").fit([[5], [20], [80]])
print(desk.transform([[np.nan], [12]]))

# The learned median is 20. A missing value receives 20, while an observed value of 12 survives. Fit learns a rule. Transform applies it to incoming rows.
#
# **Check yourself.** Should the next guest change the stored median automatically?
#
# **Reasoning.** No. Changing the transformation silently changes the inputs that the fitted model receives.
# ![Which rows are entering the recipe? Training — Fit and transform. New rows — Transform and predict.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/S01.png)
# ### The business decision
#
# Your analyst goes on leave on Friday. On Saturday a new reservation plan appears and one booking arrives without lead time. Can the duty manager score it safely without rebuilding the model?
#
# |Question|What matters in this case|
# |---|---|
# |What is one observation?|One reservation|
# |What are we trying to learn?|Cancellation indicator|
# |Which evidence is unavailable at decision time?|Final booking status|
# |What can the team do?|Return a probability with a manual fallback|
#
# A preparation mistake can affect every future guest at once. Reproducing the exact transformations is a management control.
#
# Predict an outcome before running the case. Compare it with the evidence and give one reason you might change your mind. The final brief asks you to defend your choice.
# ### Try this in class
#
# Assign four students the jobs of receiving a row, filling missing values, encoding the plan and making a prediction. Give the second student a card with the training median and the third a list of known plans. Introduce an unfamiliar plan halfway through.
#
# **Check yourself.** What did the group discover?
#
# **Reasoning.** No person should recompute a training statistic from the arriving guest. Capture the unknown plan as an exception. The model could return a plausible probability anyway. A reproducible handover records what was learned and what should happen outside the supported cases.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 09–15 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s01-scikit-learn-workflow/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/s01-scikit-learn-workflow/lesson.py)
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
# ### Method notes
#
# **`log_loss`**  The metric reads the probability assigned to the observed outcome. It averages negative log probabilities, so lower is preferable. A confident prediction in the wrong direction can dominate many mild errors. Supply the probability matrix in the correct class order, not hard labels.
# **Check yourself.** What should an acceptance test contain?
#
# **Reasoning.** A familiar row, a missing field, a new category and an invalid value such as negative nights. Reject impossible inputs before scoring.
# ## 09 · Extension · The cinema commission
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
# ## 16 · Independent management brief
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
# **Compare with another method.** A technically valid pipeline can generate more alerts than anyone can answer. How many would you authorise? Explore [Logistic regression](https://businessanalyticslab.github.io/mlpa/guides/M04.html).
# ## 17 · Method index
#
# |Method|First use|
# |---|---|
# |`append`|Section 11|
# |`astype`|Section 14|
# |`bar`|Section 03|
# |`between`|Section 09|
# |`ColumnTransformer`|Section 04|
# |`copy`|Section 03|
# |`DataFrame`|Section 03|
# |`describe`|Section 02|
# |`duplicated`|Section 02|
# |`fit`|Section 05|
# |`fit_transform`|Section 04|
# |`get_dummies`|Section 09|
# |`groupby`|Section 09|
# |`idxmin`|Section 09|
# |`isna`|Section 02|
# |`legend`|Section 03|
# |`log_loss`|Section 08|
# |`LogisticRegression`|Section 05|
# |`make_pipeline`|Section 04|
# |`mean`|Section 09|
# |`nunique`|Section 03|
# |`OneHotEncoder`|Section 04|
# |`plot`|Section 10|
# |`predict`|Section 05|
# |`predict_proba`|Section 05|
# |`read_csv`|Section 01|
# |`Series`|Section 11|
# |`SimpleImputer`|Section 04|
# |`StandardScaler`|Section 04|
# |`subplots`|Section 03|
# |`value_counts`|Section 13|
