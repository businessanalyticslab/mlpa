# Python cell script · M03 · Multiple regression and validation
# https://businessanalyticslab.github.io/mlpa/guides/M03.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M03.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m03-multiple-regression-and-validation/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m03-multiple-regression-and-validation/practice.ipynb)
# # M03 · Multiple regression and validation
#
# ### What is a fair comparison?
#
# A City bike lists for ₹15,000. A Road frame adds ₹4,000 and a year of age removes ₹1,000 in a proposed rule. Compare a three-year-old Road bike with a three-year-old City bike.

# %%
city = 15000 - 3 * 1000
road = city + 4000
print(city, road, road - city)

# The two quotes differ by ₹4,000 because age was held constant. These are teaching prices. The listing file will let us estimate actual differences conditional on other measurements.
#
# **Check yourself.** What if the City bike were two years younger?
#
# **Reasoning.** The observed price gap would fall to ₹2,000. It would mix the effect of age with the frame difference.
# ![Were age and distance held fixed? Yes — Read the type premium. No — Separate the effects.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/M03.png)
# ### The business decision
#
# Two identical bicycles reach the resale desk. One has a missing odometer reading. A colleague proposes entering zero kilometres. How much confidence would you place in the resulting valuation?
#
# |Question|What matters in this case|
# |---|---|
# |What is one observation?|One listed bicycle|
# |What are we trying to learn?|Asking price in rupees|
# |Which evidence is unavailable at decision time?|The listing price being estimated|
# |What can the team do?|Suggest a price range|
#
# A plausible number can be wrong because the comparison bike does not exist in the inventory.
#
# Predict an outcome before running the case. Compare it with the evidence and give one reason you might change your mind. The final brief asks you to defend your choice.
# ### Try this in class
#
# Give each team a price sheet for the same City bicycle. Change its type on one copy, its age on another and both on the third. Have teams predict whether the two separate differences add up to the combined difference before revealing the interaction model.
#
# **Check yourself.** What did the group discover?
#
# **Reasoning.** In an additive model the two differences add exactly. An interaction changes the effect of one variable according to the other. Check whether the hypothetical combinations are actually present. A clean algebraic comparison may describe a bicycle the dealer has never seen.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M03.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m03)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 10–16 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m03-multiple-regression-and-validation/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m03-multiple-regression-and-validation/lesson.py)
# ## 01 · Open the case file
# Our working file is [bikes.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bikes.csv). One row represents **one listed bicycle**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
#
# `df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bikes.csv")`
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
df=load_table("bikes")
print(df.shape)
display(df.iloc[:4,:8])

# ## 02 · Audit before you fit
# Check for incomplete rows and apparent duplicates. Before changing anything, ask what makes two observations distinct. A repeated feature pattern may describe two different customers. A missing value may be a measurement problem. Inspect a few examples and document why you keep or exclude them.

# %%
print("Incomplete rows", df.isna().any(axis=1).sum())
print("Exact repeats", df.duplicated().sum())
display(df.iloc[:, :7].describe(include="all").T.round(2))

# ## 03 · Which bike is the comparison cutting against?
# A newer bicycle may also have lower mileage and a more expensive frame. One average price by age mixes those differences. Multiple regression describes a price surface. Each coefficient is a slope along one direction while the remaining recorded inputs stay fixed. If no older road bikes have low mileage, holding both constant may be an imaginary comparison.

# %%
train = df[:160].copy()
valid = df[160:200]
test = df[200:]
view = (
    train.groupby(["age", "type"])
    .price.mean()
    .unstack()
    .interpolate(limit_direction="both")
)
display(train.groupby(["age", "type"]).size().unstack())
view.index.name = "Years"
view.columns.name = "Mean asking price (INR), gaps interpolated"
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
# At **1** on the years axis, read **City** as 15,513.3333 and **Road** as 19,624.6.
#
# Read the counts beside the means. A line connecting sparse or missing cells makes the comparison look more certain. A listing price also differs from a completed sale. The model inherits the target definition.
# **Check yourself.** Would buyers necessarily accept these amounts?
#
# **Reasoning.** No. A listing is an offer. Accepted prices require transaction outcomes.
# ## 04 · Build a reference bicycle
# Choose City as the reference model. A Road switch adds one premium and a Trail switch adds another. Both switches are off for City. With an intercept, including a separate dummy for all three creates an exact linear relationship. A missing odometer is filled using the training median and flagged so its absence can carry information.

# %%
from sklearn.linear_model import LinearRegression, Ridge, Lasso

fill = train.km.median()


def design(d):
    return pd.DataFrame(
        {
            "Age": d.age,
            "1000 km": d.km.fillna(fill) / 1000,
            "No reading": d.km.isna().astype(int),
            "Road": (d.type == "Road").astype(int),
            "Trail": (d.type == "Trail").astype(int),
        }
    )


X = design(train)
m = LinearRegression().fit(X, train.price)
print("Reference", m.intercept_)
view = pd.DataFrame({"Change in price": m.coef_}, index=X.columns)
view.index.name = "One additional unit"
view.columns.name = "INR"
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
# Compare **Change in price** at one additional unit settings **Age** and **Trail**. The displayed values are -855.0033 and 1,963.347.
#
# A negative age coefficient is a conditional discount per year. The Road premium compares two bikes at the same age and mileage. The intercept describes a zero-age City bike at zero kilometres with a reported odometer. Verify whether that point occurs.
# ### Method notes
#
# **`median`**  Sort the measurements first. For an odd count the middle observation determines the result. For an even count average the central pair. The median can resist an extreme value while still changing when many observations move together.
#
# **`isna`**  This test produces a Boolean marker for each missing value. Ordinary equality against a missing value is unreliable. Combine the markers by row to count people affected and by column to locate the source of the problem.
#
# **`astype`**  This conversion asks for a representation, not a cleaning strategy. A narrow integer type may discard fractional detail or overflow. Test both the range before conversion and a small round trip afterwards.
#
# **`LinearRegression`**  Fitting minimises the sum of squared residuals. The default intercept allows a vertical offset. After training, coef_ follows the columns of the design table and intercept_ holds the starting level. Check both against a hand calculation on one row before interpreting individual coefficients.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** How should a new cargo category be handled?
#
# **Reasoning.** Detect it before encoding. Otherwise both switches are off and the model silently treats it as City.
# ## 05 · Allow the slope to change
# Additive effects give parallel price lines. A dealer suspects Road bicycles depreciate differently. Multiply the Road switch by age. This interaction is zero for other types and equals age for Road. Its coefficient adds to the common age slope. A main Road coefficient now measures a premium at age zero, which may be an inconvenient reference.

# %%
def interact(d):
    z = design(d)
    return z.assign(road_age=z.Road * z.Age)


mi = LinearRegression().fit(interact(train), train.price)
ages = np.arange(1, 9)
view = pd.DataFrame(
    {
        t: mi.predict(
            interact(pd.DataFrame({"age": ages, "km": 3000, "type": t}))
        )
        for t in ["Road", "Trail", "City"]
    },
    index=ages,
)
view.index.name = "Age with 3000 km"
view.columns.name = "Estimated INR"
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
# At **1** on the age with 3000 km axis, read **Road** as 18,058.4831 and **Trail** as 16,103.6973.
#
# Look for the gap between Road and City to change with age. A visual difference in fitted slopes may be a response to a few records. Compare validation error before adding the complication to a quoting tool.
# ### Method notes
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** How could the premium be defined at age three?
#
# **Reasoning.** Replace age in the interaction with age minus three and retain the original main effects.
# ## 06 · When two measures compete
# Adding the same reading in miles and kilometres gives redundant evidence. Highly correlated predictors create many nearly equivalent allocations of credit. A small change in the data can move individual coefficients even if prices barely move. This is multicollinearity. Here we introduce a near-copy of distance and compare two fitted coefficient lists.

# %%
rng = np.random.default_rng(4)
dual = X.assign(copy=X["1000 km"] + rng.normal(0, 0.01, len(X)))
view = pd.DataFrame(
    {
        str(n)
        + " rows": LinearRegression()
        .fit(dual.iloc[:n], train.price[:n])
        .coef_
        for n in [130, 160]
    },
    index=dual.columns,
)
view.index.name = "Predictor"
view.columns.name = "INR per unit"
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
# At **copy** on the predictor axis, read **130 rows** as -11,794.2443 and **160 rows** as -11,496.0154.
#
# The two mileage effects can compensate for each other. Avoid paying sales staff based on the larger coefficient. Choose one reliable measure or regularise. Causal claims require much more than a stable sign.
# **Check yourself.** Would deleting age always solve it?
#
# **Reasoning.** The deliberately redundant measures are mileage columns. Diagnose the source before discarding a meaningful variable.
# ## 07 · Shrink the estimate
# Ridge adds a penalty based on squared coefficients. Lasso charges the sum of absolute coefficient sizes and may set some exactly to zero. Larger alpha increases the charge. Standardise inputs first so the penalty does not favour a column merely because its units are tiny. Fit the scaler inside the training process. The error plotted here is in original rupees.

# %%
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error


def fit(model):
    return make_pipeline(StandardScaler(), model).fit(X, train.price)


grid = [0.01, 0.1, 1, 10, 100, 1000]
view = pd.DataFrame(
    {
        c.__name__: [
            mean_absolute_error(
                valid.price, fit(c(alpha=v)).predict(design(valid))
            )
            for v in grid
        ]
        for c in [Ridge, Lasso]
    },
    index=list(map(str, grid)),
)
view.index.name = "Alpha"
view.columns.name = "Validation MAE (INR)"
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
# At **10** on the alpha axis, read **Ridge** as 882.9039 and **Lasso** as 792.6508.
#
# The same numeric alpha has different implications in these two objectives. Compare validation performance, then freeze the selected settings. A tiny win on forty bikes may be too small to justify operational change.
# ### Method notes
#
# **`make_pipeline`**  Follow the arguments from left to right like stations at an airport. Each intermediate station must know how to transform a table. The final station makes the decision or estimate. A validation routine can copy and fit this entire chain in each round, protecting the validation rows from the learning steps.
#
# **`StandardScaler`**  Each column gets its own training mean and scale. A transformed value of two means two fitted standard deviations above that column’s mean. It does not mean twice the original amount. Save these values for later inference. Large outliers can pull both the mean and the scale, so inspect distributions first.
#
# **`mean_absolute_error`**  The first argument contains actual outcomes and the second contains predictions for those same rows. Absolute values prevent positive and negative misses cancelling. A value of three means three units away on average. It makes no claim that every error is smaller than three.
#
# **`map`**  A dictionary mapping replaces each known input with its associated output and typically yields a missing value for an absent key. List the unmapped source values before using the result as a grouping variable.
# **Check yourself.** Which metric would reveal systematic underpricing?
#
# **Reasoning.** Inspect the mean signed error by type as well as absolute error.
# ## 08 · From bikes to media budgets
# A marketing team buys radio and social placements together. To learn separate effects it needs variation in the mix. Here two plans produce the same combined spend. Assume both channels add sales and joint exposure creates an extra benefit. Explore whether the estimated optimum survives a world without that interaction. These illustrative response functions are assumptions.

# %%
radio = np.arange(0, 11)
social = 10 - radio
view = pd.DataFrame(
    {
        "Separate": 4 * radio + 5 * social,
        "With overlap": 4 * radio + 5 * social + 0.6 * radio * social,
    },
    index=radio,
)
print(view.idxmax())
view.index.name = "Radio share of ten units"
view.columns.name = "Assumed incremental sales"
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
# At **0** on the radio share of ten units axis, read **Separate** as 50 and **With overlap** as 50.
#
# An interior optimum can emerge entirely from the interaction assumption. With a fixed total, one channel is determined by the other. Include more than one total budget level in a real experiment to identify both effects and an intercept.
# **Check yourself.** Why avoid approving a precise split immediately?
#
# **Reasoning.** The interaction was stipulated. Compare geographic test cells with different mixes before treating it as evidence.
# ## 09 · Worked lab · Multiple regression and validation
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### How several inputs become one price
#
# A road bicycle and a city bicycle may have the same age and different asking prices. A single line through age averages over those differences. Multiple regression assigns a weight to each input and adds the contributions. With two numerical inputs, picture a tilted plane above a floor whose axes are age and mileage. More predictors extend the same calculation into dimensions we cannot draw.
#
# Consider an illustrative rule in raw units. Start at ₹17,000. Deduct ₹900 per year and ₹0.60 per kilometre. Add ₹3,800 for a Road frame or ₹2,000 for a Trail frame, using City as the reference. A three-year-old Road bicycle with 1,500 km gives 17,000 − 2,700 − 900 + 3,800 = ₹17,200. This is a worked example. The fitted pipeline below estimates its own coefficients.
#
# ### What does holding other inputs fixed mean?
#
# A weight describes a comparison at the same values of the other features. Holding mileage and type fixed, an extra year reduces the example estimate by ₹900. Comparing an old, heavily used City bike with a newer Road bike changes three inputs together. The price gap between them cannot be assigned to age alone.
#
# The additive rule also assumes the same depreciation for every frame. If Road frames lose value more slowly, multiply age by a Road indicator and include that product as an **interaction**. Its coefficient changes the age slope only for Road bikes. Validate this extra flexibility on held-out examples.
#
# ### Why shrink coefficients?
#
# Age and mileage often rise together. A model can assign a large negative weight to age and compensate with a mileage weight while barely changing predictions for typical listings. In another sample the weights may swing. This is multicollinearity. Ridge asks how well a model fits **and** how large its weights are. Its objective is the sum of squared misses plus alpha times the sum of squared weights, excluding the intercept.
#
# For two standardised candidate models, suppose the first has error 100 and squared-weight sum 20. The second has error 106 and squared-weight sum 4. At alpha = 1 the scores are 120 and 110. The smaller score wins. At alpha = 0 the first wins. Standardisation prevents the choice of kilometres versus metres from silently changing that penalty. Lasso instead penalises absolute weights and can set some exactly to zero.
#
# ### Follow one fold
#
# Split the 200 development rows into five groups of 40. For each turn, 160 rows determine the median, scale, categories and regression weights. Transform the other 40 using those learned quantities. Repeat for each alpha. After selecting alpha, the search refits on all 200. The final 40 test listings have never voted on that choice.
#
# **Check yourself.** What if a new frame type arrives? The encoder can return zeros for its indicators. That avoids a software error but supplies no evidence about the new category’s premium. Route it for manual pricing.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(36)
age = rng.integers(1,9,240)
km = np.maximum(100,age*550+rng.normal(0,550,240)).round()
kind = rng.choice(["Road","City","Trail"],240)
price = 17000-900*age-.6*km+3800*(kind=="Road")+2000*(kind=="Trail")+rng.normal(0,850,240)
km[::11] = np.nan
df = pd.DataFrame(dict(age=age,km=km,type=kind,price=price.round()))
print(df.head().to_string(index=False))

# ### Inspect before fitting
# Use the first 200 listings for development. Reserve 40 for a final check. Missing distance is unknown, so filling it with zero would imply a brand-new bicycle.

# %%
X = df[["age","km","type"]]
y = df.price
print(X.iloc[:200].isna().sum())
print(df.iloc[:200].groupby("type").price.median())

# ### Encode a frame type
#
# |Frame|City|Road|Trail|
# |---|---|---|---|
# |City|1|0|0|
# |Road|0|1|0|
# |Trail|0|0|1|
#
# Giving City, Road and Trail scalar IDs of 1, 2 and 3 imposes an arbitrary order. Indicators let the model learn a separate contribution. With an intercept and all indicators, ridge regularisation stabilises the redundant representation.
# ### Build a pipeline
# Multiple regression adds weighted terms for several features. One-hot encoding gives each type its own indicator. Standardisation puts numeric predictors on comparable scales. Ridge adds a penalty proportional to the sum of squared coefficients. Large alpha shrinks coefficients more strongly.
#
# A pipeline refits the median, scale and category vocabulary inside each training fold. Otherwise the validation data could influence preparation.

# %%
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
numbers = make_pipeline(SimpleImputer(strategy="median"),StandardScaler())
prep = ColumnTransformer([("num",numbers,["age","km"]),
                          ("cat",OneHotEncoder(handle_unknown="ignore"),["type"])])
search = GridSearchCV(make_pipeline(prep,Ridge()),{"ridge__alpha":[.1,1,10,100]},
                      scoring="neg_mean_absolute_error",cv=5)
search.fit(X.iloc[:200],y.iloc[:200])
print(search.best_params_)
print("CV MAE INR",(-search.cv_results_["mean_test_score"]).round())

# Five-fold validation trains on four fifths and scores the remainder, rotating through every fold. Scikit-learn maximises scores, so we reverse the sign to read errors in rupees.
# ### Quote with limits

# %%
actual = y.iloc[200:]
pred = search.predict(X.iloc[200:])
print("Holdout MAE",round((actual-pred).abs().mean()))
print("Median baseline",round((actual-y.iloc[:200].median()).abs().mean()))
query = pd.DataFrame({"age":[3,14],"km":[1500,9000],"type":["Road","Road"]})
print(query.assign(estimate=search.predict(query).round()))
print(X.iloc[:200][["age","km"]].agg(["min","max"]))
plt.scatter(actual,pred)
limits = [actual.min(),actual.max()]
plt.plot(limits,limits,"--",color="grey")
plt.xlabel("Listed INR")
plt.ylabel("Predicted INR")
plt.title("Above the diagonal means a higher suggested price")
plt.show()

# Reject the 14-year estimate because it extrapolates well beyond the observed age range. Even the supported quote estimates asking prices. A completed-sale price would need a different target.
# ### Reading the result
# The holdout MAE drops from ₹2,634 to ₹617. The 14-year query exceeds both training limits, eight years and 5,627 km.
# ### In class · 15 minutes
# Use only the 200 development rows. Compare age alone with age plus type using the same five folds. Quote a City and a Road bicycle of equal age. Explain why the estimated difference cannot establish a causal premium.
#
# **Exit question** · Where should the imputer learn the median? Choose between “Within each training fold” and “On the entire dataset”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`choice`**  Random draws come from a sequence or an integer range. A size tuple specifies the output shape. Replacement permits repeated positions, an essential feature in ordinary bootstrap resampling.
#
# **`SimpleImputer`**  The fitted object stores a fill value per column. A median is robust to a few extreme readings, but replacing many missing observations with the same value can artificially narrow a distribution. Investigate why the field is absent and whether the same process will operate after launch.
#
# **`ColumnTransformer`**  Each tuple contains a name, a preparation object and a column selection. The branches run on their assigned columns before their results are combined. Columns left out of the specification are dropped by default. Check output names against the list approved for live use.
#
# **`OneHotEncoder`**  A fitted encoder remembers which categories existed in training. Each indicator is a separate input. Ignoring an unknown level allows processing to continue with an all-zero block. Capture an operational warning for that case because a new product can behave differently from the familiar ones.
# ## 10 · Extension · The cinema commission
# Quote likely attendance conditional on the programme. Should the booking team read the fitted price coefficient as a licence to change ticket prices? The venue runs one screening of each of three film categories every day. Each auditorium has 160 seats. The manager must plan before the doors open. Advance reservations, posted ticket price, a pre-show rating and weekend status are available. Final occupancy is the answer. The busy flag is calculated from that answer at 110 seats. Both would leak the future if used as predictors.

# %%
cin = load_table("cinema")

features = pd.get_dummies(
    cin[["advance", "price", "rating", "weekend", "film"]], dtype=float
)
truth = cin.seats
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
# ## 11 · Extension · Agree on a fair comparison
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
view.columns.name = "Seats"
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
# At **1** on the rehearsal week axis, read **Typical day** as 87.4497 and **Observed** as 68.9048.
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
# ## 12 · Extension · Rehearse the settings
# Change one choice at a time. Here that choice is ridge penalty. Each candidate receives the same training examples and the same rehearsal dates. A fresh estimator prevents information from one trial spilling into the next. Absolute error treats a shortfall and a surplus of the same size equally. Inspect this symmetric benchmark first.

# %%
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def screen(v):
    model = make_pipeline(StandardScaler(), Ridge(alpha=v))
    model.fit(features[build], truth[build])
    p = pd.Series(model.predict(features), index=cin.index)
    cost = np.abs(truth - p)
    return model, p, cost


grid = [0.01, 0.1, 1, 10, 100, 1000]
trials = []
for v in grid:
    fitted, p, errors = screen(v)
    trials.append([errors[build].mean(), errors[review].mean()])
view = pd.DataFrame(
    trials, index=list(map(str, grid)), columns=["Training", "Rehearsal"]
)
print("Lowest rehearsal value", view.Rehearsal.idxmin())
view.index.name = "Ridge penalty"
view.columns.name = "MAE in seats"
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
# At **0.01** on the ridge penalty axis, read **Training** as 10.7566 and **Rehearsal** as 11.0611.
#
# A low training value is useful for diagnosing fit. It is a poor reason to prefer a model in isolation. Compare the size of any rehearsal improvement with the cost of another feature, a slower process or an extra staffing commitment. The final block is still sealed.
# ### Check the calculation
#
# Place the first and last observations side by side. Check whether looking only at these two would hide a reversal in the middle.

# %%
display(view.iloc[[0,-1]].round(3))

# ### Method notes
#
# **`Ridge`**  The estimator balances squared prediction error and a penalty on squared coefficients. A larger alpha demands a stronger improvement in fit before allowing a large slope. Shrinkage can trade a little systematic error for less sensitivity to the particular records sampled. Compare under a consistent scaling convention.
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.
# **Check yourself.** Why might the top two settings change places next month?
#
# **Reasoning.** Each is being judged on a limited number of programme weeks. A holiday or a surprise success can change their ranking.
# ## 13 · Extension · Put one forecast on the desk
# The venue proposes ridge penalty of 10 as a fixed demonstration policy. It was specified before ranking the candidates and need not win the rehearsal. Keep that proposal unchanged for the audit. First read six consecutive shows. Identify the largest disagreement and explain what a manager would have seen at the time. A record number is an identifier here. It carries no legitimate information about popularity.

# %%
v = 10
candidate, p, errors = screen(v)
display(
    cin.loc[review, ["day", "film", "advance", "rating", "price"]].head(6)
)
view = pd.DataFrame(
    {
        "Projected seats": p[review],
        "Observed": truth[review],
        "Simple rule": reference[review],
    }
).iloc[:6]
view.index.name = "Record"
view.columns.name = "Seats"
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
# At **381** on the record axis, read **Projected seats** as 62.8679 and **Observed** as 52.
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
# ## 14 · Extension · Open the final six weeks
# Keep the previous model and the simple rule frozen. Group their losses by programme. An attractive venue-wide result might conceal an unworkable service for families. Conversely, an expensive intervention across all auditoriums might be unnecessary if the problem is confined to one audience. Use the same loss rule for the reference and challenger.

# %%
baseline_loss = np.abs(truth - reference)
audit_loss = pd.DataFrame(
    {"Simple": baseline_loss[hold], "Candidate": errors[hold]}
)
display(audit_loss.mean())
view = audit_loss.groupby(cin.film[hold]).mean()
print("Counts", cin.film[hold].value_counts())
view.index.name = "Programme"
view.columns.name = "MAE in seats"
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
# At **Comedy** on the programme axis, read **Simple** as 21.1296 and **Candidate** as 11.2072.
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
# ## 15 · Extension · Stress the business case
# Imagine a manager who can absorb idle capacity but faces escalating complaints when too few resources are available. Keep the forecasts fixed. Increase the charge for underestimating demand. The comparison is about the consequences of the policy. Changing a price in this calculation does not change the history of the screenings.

# %%
def penalty(est, mult):
    diff = truth[hold] - est[hold]
    return ((-diff).clip(lower=0) + mult * diff.clip(lower=0)).mean()


rates = [1, 2, 3, 4, 5, 6]
view = pd.DataFrame(
    {
        name: [penalty(est, c) for c in rates]
        for name, est in [("Simple", reference), ("Candidate", p)]
    },
    index=rates,
)
view.index.name = "Shortfall multiplier"
view.columns.name = "Weighted seats per show"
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
# At **6** on the shortfall multiplier axis, read **Simple** as 69.6095 and **Candidate** as 41.3191.
#
# One excess seat costs one unit. A shortage costs the multiplier for each missing seat. Both curves reflect identical dates and different forecast errors. The slope reveals exposure to shortages. Parallel lines suggest similar exposure under these assumptions.
# ### Check the calculation
#
# Switch the rows and columns. The same observations can be easier to inspect across a row than down a long table.

# %%
display(view.round(2).T)

# ### Method notes
#
# **`clip`**  A value outside the supplied bounds is replaced by the nearest allowed boundary. Preserve an indicator for the values that changed. Capping implausible values can otherwise hide a source error or a genuinely important case.
# **Check yourself.** What could make these straight lines inappropriate?
#
# **Reasoning.** Overtime bands, fixed shift lengths and penalties that jump after the first serious incident all create nonlinear costs.
# ## 16 · Extension · Cross-examine the result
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
# At **5** on the week removed axis, read **With one week removed** as 11.8591 and **Full period** as 11.1766.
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
# ## 17 · Independent management brief
# Prepare a quote sheet for a three-year-old road bike at 3,000 kilometres. Repeat with mileage absent and with an unfamiliar type. Explain which comparisons require manual review.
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
# Use the fitted reference category and the Road premium for the first quote. Keep the missing flag and training imputation rule together for the second. Treat an unseen type as outside the published pricing code. Show similar listings before giving a precise number.
#
# **Return to your first call.** A plausible number can be wrong because the comparison bike does not exist in the inventory. Explain whether your recommendation changed and name the specific result that influenced it.
# **Compare with another method.** When is a one-variable model easier to defend than a better fitting multi-input estimate? Explore [Simple linear regression](https://businessanalyticslab.github.io/mlpa/guides/M02.html).
# ## 18 · Method index
#
# |Method|First use|
# |---|---|
# |`agg`|Section 09|
# |`append`|Section 12|
# |`arange`|Section 05|
# |`astype`|Section 04|
# |`bar`|Section 04|
# |`between`|Section 10|
# |`choice`|Section 09|
# |`clip`|Section 15|
# |`ColumnTransformer`|Section 09|
# |`copy`|Section 03|
# |`DataFrame`|Section 04|
# |`default_rng`|Section 06|
# |`describe`|Section 02|
# |`duplicated`|Section 02|
# |`fit`|Section 04|
# |`get_dummies`|Section 10|
# |`groupby`|Section 03|
# |`idxmax`|Section 08|
# |`idxmin`|Section 10|
# |`isna`|Section 02|
# |`legend`|Section 03|
# |`LinearRegression`|Section 04|
# |`make_pipeline`|Section 07|
# |`mean`|Section 03|
# |`mean_absolute_error`|Section 07|
# |`median`|Section 04|
# |`OneHotEncoder`|Section 09|
# |`plot`|Section 03|
# |`predict`|Section 05|
# |`read_csv`|Section 01|
# |`Ridge`|Section 09|
# |`scatter`|Section 09|
# |`Series`|Section 12|
# |`SimpleImputer`|Section 09|
# |`size`|Section 03|
# |`StandardScaler`|Section 07|
# |`subplots`|Section 03|
# |`value_counts`|Section 14|
