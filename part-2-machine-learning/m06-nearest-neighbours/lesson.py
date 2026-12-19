# Python cell script · M06 · Nearest neighbours
# https://businessanalyticslab.github.io/mlpa/guides/M06.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M06.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m06-nearest-neighbours/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m06-nearest-neighbours/practice.ipynb)
# # M06 · Nearest neighbours
#
# A guest says that another traveller with a similar booking received a different reminder. Pull the comparison records and explain the result before offering a defence of the algorithm.
#
# ### What you will decide
#
# The definition of similar is part of the policy. Changing the unit can change the neighbours.
#
# |Question|Case definition|
# |---|---|
# |What does one observation represent?|One hotel reservation|
# |What do we want to learn?|Cancellation|
# |What information must stay outside the inputs?|Future changes to the stay|
# |What happens after scoring?|Find comparable guests|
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
# Start with the pictures. Move the controls in the [interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M06.html), inspect a surprising result and try the question before opening its answer. In Colab run the cells from the beginning. Each case starts a fresh analysis and can reuse names from the previous one. In Spyder use the cell markers in the [Python file](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m06-nearest-neighbours/lesson.py). The saved tables are a reference for checking your own run. Randomised fits, runtime measurements and small numerical details can vary across installations.
#
# [Open the classroom simulation and quiz](https://businessanalyticslab.github.io/mlpa/#M06/lab)
# ### Change the floor markings
#
# Let classmates stand on a grid of advance days and nights. Give each a folded historical outcome. Place a new request among them and ask the nearest three people to vote. Stretch only the nights axis and repeat without changing any booking.
#
# **Check yourself.** What should we notice?
#
# **Reasoning.** A new result can come entirely from the ruler. When two people are equally distant, decide whether both should speak or whether the team needs a tie breaker. Describe what each square is meant to represent before declaring either map fairer.
#
# [Watch the narrated walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M06.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m06)
# ## 01 · Open the case file
# Our working file is [bookings.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv). One row represents **one hotel reservation**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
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

# **Review decision.** Reserve future changes to the stay for the appropriate later audit. Name a field that would become unreliable if the source software changed. Who should be notified before the next prediction?
# ## 03 · Turn the hotel into a map
# Put days of advance notice on the horizontal axis and nights booked on the vertical. Each old booking is a point coloured by its outcome. A new guest lands on the same map. Nearest neighbours stores examples and consults nearby ones at prediction time. The promise behind this method is local similarity. Often a manager can challenge that promise by naming an important missing attribute.

# %%
X = df[["lead", "nights"]].iloc[:600].to_numpy()
y = df.cancelled.iloc[:600].to_numpy()
guest = np.array([45, 4])
dist = np.linalg.norm(X - guest, axis=1)
near = np.argsort(dist, kind="stable")[:9]
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(*X.T, c=y, cmap="coolwarm", alpha=0.35)
ax.scatter(
    *X[near].T,
    facecolors="none",
    edgecolors="black",
    s=120,
    label="Nine nearby records"
)
ax.scatter(
    *guest,
    marker="*",
    s=180,
    c="gold",
    edgecolors="black",
    label="New request"
)
ax.set(xlabel="Days ahead", ylabel="Nights")
ax.legend()
plt.show()

# Several bookings occupy exactly the same position. They may have different outcomes. Even a perfect geometric match cannot guarantee the guest’s decision. The star marks a query and carries no known label.
# ### Method notes
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.
#
# **`argsort`**  The result contains the original positions in sorted order. Use it as a shared ordering for measurements, labels and other aligned fields. This avoids losing the link between a high numerical value and its owner.
# **Check yourself.** Which missing attribute is available here?
#
# **Reasoning.** Prepayment. Its omission is deliberate so the comparison fits on a page.
# ## 04 · Measure closeness by hand
# Subtract the guest’s coordinates from each record. Squaring removes signs and gives large differences extra weight. Add and take the square root to obtain Euclidean distance. Manhattan distance instead sums absolute differences, as if walking along a city grid. A difference of three days and four nights gives distances five and seven respectively.

# %%
delta = np.abs(X[:8] - guest)
view = pd.DataFrame(
    {
        "Euclidean": np.sqrt((delta**2).sum(axis=1)),
        "Manhattan": delta.sum(axis=1),
    },
    index=range(1, 9),
)
display(pd.DataFrame(X[:8], columns=["Lead", "Nights"]))
view.index.name = "Record"
view.columns.name = "Distance in raw coordinates"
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
# At **8** on the record axis, read **Euclidean** as 13.0384 and **Manhattan** as 14.
#
# Distance is a business assumption expressed numerically. Both rules treat one day as equivalent to one night here. A customer service manager may disagree. Examine which neighbours change before arguing about a percentage score.
# ### Check the calculation
#
# Inspect the range of the displayed values in each column. The minimum and maximum may belong to different rows.

# %%
display(view.agg(['min','max']).round(4))

# ### Method notes
#
# **`sqrt`**  The nonnegative square root returns a squared scale to its original units. It also appears in standard error calculations. Distinguish the spread among observations from uncertainty in the sample average.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** Will Manhattan always pick the same guest?
#
# **Reasoning.** No. Compare differences of three and four with six and zero. The ordering reverses.
# ## 05 · Change the ruler
# Lead time covers a wider range than nights. It can dominate distance by accident. Fit a scaler to historical data, subtract each training mean and divide by its standard deviation. Now a difference of one standard deviation carries the same geometric weight in each direction. This convention does not prove equal business relevance.

# %%
from sklearn.preprocessing import StandardScaler

sc = StandardScaler().fit(X)
Z = sc.transform(X)
q = sc.transform([guest])[0]
d = np.linalg.norm(Z - q, axis=1)
ids = np.argsort(d, kind="stable")[:9]
view = pd.DataFrame(
    {"Raw lead": X[near, 0], "Scaled lead": X[ids, 0]}, index=range(1, 10)
)
print("Common IDs", set(near) & set(ids))
view.index.name = "Neighbour rank"
view.columns.name = "Lead time in original days"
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
# At **4** on the neighbour rank axis, read **Raw lead** as 46 and **Scaled lead** as 46.
#
# Both sets are displayed back in days. The second list can accept a wider range of lead times to secure similar stay lengths. Comparing raw and scaled numerical distances directly would mix units.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# ### Method notes
#
# **`StandardScaler`**  Each column gets its own training mean and scale. A transformed value of two means two fitted standard deviations above that column’s mean. It does not mean twice the original amount. Save these values for later inference. Large outliers can pull both the mean and the scale, so inspect distributions first.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`transform`**  Read this as applying a stored rule. A scaler returns rescaled measurements. A text vectorizer returns known-token columns. For a fitted K-means object the columns are distances to the learned centres. Consult the transformation being used before interpreting a number as an original business measurement.
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** Why scale the query with historical statistics?
#
# **Reasoning.** Fitting a separate scaler to a single guest would centre that guest at zero and destroy the common map.
# ## 06 · Take a vote
# Select k nearby examples and count the fraction that cancelled. For five examples with three cancellations, uniform voting gives 0.6. Distance weighting lets close records speak more loudly. Exact matches need special handling because dividing by zero is undefined. An odd k prevents a binary count tie but cannot prevent equal distances at the boundary.

# %%
from sklearn.neighbors import KNeighborsClassifier

ks = [1, 3, 5, 9, 15, 31, 61, 121]


def vote(k, w):
    return (
        KNeighborsClassifier(k, weights=w).fit(Z, y).predict_proba([q])[0, 1]
    )


view = pd.DataFrame(
    {w: [vote(k, w) for k in ks] for w in ["uniform", "distance"]}, index=ks
)
view.index.name = "Neighbour count"
view.columns.name = "Cancellation vote"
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
# At **31** on the neighbour count axis, read **uniform** as 0.1935 and **distance** as 0.5.
#
# The first neighbour creates an extreme prediction. Larger groups average away some noise but eventually include customers who share almost nothing with this guest. A vote fraction needs calibration checks before it becomes a financial probability.
# ### Check the calculation
#
# Inspect the last two rows. These are selected by position. Check how the source table was ordered before treating them as the latest observations.

# %%
display(view.tail(2).round(3))

# ### Method notes
#
# **`KNeighborsClassifier`**  Fitting stores the reference examples. Scoring looks up n_neighbors nearby rows and combines their votes. Scaling, distance and weighting determine who gets a say. The prediction service needs access to the reference set, so response time and storage often grow with the training collection.
#
# **`predict_proba`**  One incoming row produces one row of class probabilities. Look up the ordering in classes_. The slice [:, 1] keeps the second column for every row. It represents the positive event here because the classes are ordered zero then one. A score needs calibration evidence before using it to provision rooms or staff.
# **Check yourself.** What happens if k equals all training rows?
#
# **Reasoning.** Uniform voting returns the same cancellation share everywhere.
# ## 07 · Choose the neighbourhood
# Choose k on examples hidden during fitting. The training score can reward memorisation because a record may be its own closest neighbour. Validation tests the more realistic task of finding evidence for a new arrival. Look for a broad region of acceptable performance. A single lucky value may lose on the next shift.

# %%
V = sc.transform(df[["lead", "nights"]].iloc[600:800].values)
actual = df.cancelled.iloc[600:800].values


def scores(k):
    model = KNeighborsClassifier(k).fit(Z, y)
    return [model.score(Z, y), model.score(V, actual)]


view = pd.DataFrame(
    [scores(k) for k in ks], index=ks, columns=["Training", "Validation"]
)
view.index.name = "Neighbours"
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
# At **15** on the neighbours axis, read **Training** as 0.745 and **Validation** as 0.735.
#
# Compare validation with the accuracy of always predicting the majority. An imbalanced target can hide weak cancellation detection. The desk should also inspect the busiest part of the queue before approving this choice.
# ### Check the calculation
#
# Read the simple column averages. Each plotted row receives equal weight regardless of how many observations it represents.

# %%
print(view.mean().round(4))

# ### Method notes
#
# **`score`**  The default score depends on the estimator. Classifiers commonly report fraction correct and regressors commonly report R². Always identify the metric before comparing results. A custom scoring rule can be more appropriate when the decision has a hard capacity limit or unequal costs.
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
# **Check yourself.** Can validation still improve after training accuracy falls?
#
# **Reasoning.** Yes. A smoother neighbourhood may generalise better.
# ## 08 · Predict a number and test extra dimensions
# For regression, average nearby numeric outcomes instead of voting. A hotel might estimate spend from comparable stays. Additional irrelevant fields can make almost every pair of customers seem similarly distant. Add unrelated measurements to the hotel map and compare typical neighbour distances. The same problem can make average spending less local.

# %%
from sklearn.neighbors import KNeighborsRegressor

spend = 500 * X[:, 1] + np.arange(len(X)) % 100
print(KNeighborsRegressor(9).fit(Z, spend).predict([q]))
rng = np.random.default_rng(5)
values = []
for n in [0, 2, 5, 10, 20, 50, 100]:
    noise = rng.normal(size=(601, n))
    length = np.sqrt(d**2 + ((noise[:-1] - noise[-1]) ** 2).sum(axis=1))
    values.append([np.sort(length)[8], np.median(length)])
view = pd.DataFrame(
    values,
    index=[0, 2, 5, 10, 20, 50, 100],
    columns=["Ninth closest", "Median"],
)
view.index.name = "Noise features"
view.columns.name = "Distance"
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
# At **0** on the noise features axis, read **Ninth closest** as 0.1442 and **Median** as 1.3946.
#
# Watch the ninth distance as a proportion of the median. When that ratio approaches one, a neighbour is less exceptional. The invented spend example demonstrates an interface and carries no evidence about actual hotel revenue.
# ### Check the calculation
#
# Look at the last row in isolation and reconstruct its position on the chart.

# %%
print(view.iloc[-1].round(4))

# ### Method notes
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.
#
# **`sort`**  A Python list’s sort method changes the list in place. The NumPy function np.sort returns a sorted copy. Check the form of the call before expecting an unchanged source or a returned sequence.
#
# **`median`**  Sort the measurements first. For an odd count the middle observation determines the result. For an even count average the central pair. The median can resist an extreme value while still changing when many observations move together.
# **Check yourself.** What should an analyst try before adding more fields?
#
# **Reasoning.** Choose plausible features, standardise and compare validation under the same split.
# ## 09 · Compare the same observations
# Keep the neighbourhood at nine. Change only the ruler. Both models use days in advance and length of stay. Ask whether a different neighbour list improves actual decisions.
#
# The unit on the report is **incorrect labels per guest**. Call the current arrangement A and the proposed alternative B. Lower cost is better. To compare them fairly, retain both outcomes on the same row. An easy case should help both methods, and a difficult case should challenge both. Comparing A on an ordinary Monday and B during a disruption would mix a change of method with a change of workload.
#
# We will subtract B from A. A positive number means the proposed change saves something. A negative number means it makes this case worse. This convention is easy to reverse by accident, so check the first observation by hand before showing the result to a manager.

# %%
d = df.iloc[600:800]
raw = KNeighborsClassifier(9).fit(X, y).predict(d[["lead", "nights"]].values)
norm = KNeighborsClassifier(9).fit(Z, y).predict(V)
before_cost = np.asarray((raw != actual).astype(int), dtype=float)
after_cost = np.asarray((norm != actual).astype(int), dtype=float)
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

# An unchanged accuracy can conceal different guests receiving the wrong label. Investigate examples where a new neighbour changes the vote, especially if errors are concentrated in one payment group. Try covering the totals and reading only the three bars. What conclusion would you draw? Now recover the sizes of gains and losses. Explain why a majority vote over cases need not agree with the total saving.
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
ax.set_xlabel("Mean saving in incorrect labels per guest")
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
# The manager points to a similar showing last month. Find several comparable screenings and decide how broad the comparison set should be. The venue runs one screening of each of three film categories every day. Each auditorium has 160 seats. The manager must plan before the doors open. Advance reservations, posted ticket price, a pre-show rating and weekend status are available. Final occupancy is the answer. The busy flag is calculated from that answer at 110 seats. Both would leak the future if used as predictors.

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
# Change one choice at a time. Here that choice is neighbours. Each candidate receives the same training examples and the same rehearsal dates. A fresh estimator prevents information from one trial spilling into the next. Square the difference between probability and the zero-or-one busy flag. This Brier score rewards honest probability estimates. A prediction of 0.8 costs 0.04 when the room is busy and 0.64 otherwise.

# %%
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier


def screen(v):
    model = make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=v)
    )
    model.fit(features[build], truth[build])
    p = pd.Series(model.predict_proba(features)[:, 1], index=cin.index)
    cost = (truth - p) ** 2
    return model, p, cost


grid = [1, 3, 5, 9, 15, 31, 61]
trials = []
for v in grid:
    fitted, p, errors = screen(v)
    trials.append([errors[build].mean(), errors[review].mean()])
view = pd.DataFrame(
    trials, index=list(map(str, grid)), columns=["Training", "Rehearsal"]
)
print("Lowest rehearsal value", view.Rehearsal.idxmin())
view.index.name = "Neighbours"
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
# At **1** on the neighbours axis, read **Training** as 0 and **Rehearsal** as 0.1429.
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
# **Check yourself.** Why might the top two settings change places next month?
#
# **Reasoning.** Each is being judged on a limited number of programme weeks. A holiday or a surprise success can change their ranking.
# ## 16 · Put one forecast on the desk
# The venue proposes neighbours of 15 as a fixed demonstration policy. It was specified before ranking the candidates and need not win the rehearsal. Keep that proposal unchanged for the audit. First read six consecutive shows. Identify the largest disagreement and explain what a manager would have seen at the time. A record number is an identifier here. It carries no legitimate information about popularity.

# %%
v = 15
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
# At **381** on the record axis, read **Chance of a crowd** as 0 and **Observed** as 0.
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
# At **Comedy** on the programme axis, read **Simple** as 0.1682 and **Candidate** as 0.092.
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
# At **6** on the shortfall multiplier axis, read **Simple** as 180 and **Candidate** as 204.2857.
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
# At **1** on the week removed axis, read **With one week removed** as 0.069 and **Full period** as 0.0609.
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
# ## 20 · Worked lab · Nearest neighbours
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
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
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`ravel`**  A flattened array can be a view. The default traversal reads across the last axis first. Keep the original shape and traversal convention with saved features so a future reader can reconstruct the image.
#
# **`reshape`**  The new dimensions must multiply to the original number of entries. The single inferred dimension is written as −1. A successful reshape proves a size constraint, but only the source order can establish the meaning of the new coordinates.
# ## 21 · Compare methods · Decision trees and overfitting
# Could a few written rules replace a list of neighbours?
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
# ### Method notes
#
# **`DecisionTreeClassifier`**  At each node candidate splits compete to reduce label impurity. max_depth limits how long the longest interview may become. min_samples_leaf protects against conclusions supported by too few training examples. A leaf frequency is a coarse probability and can be unstable near a boundary. Inspect a few complete paths.
# ## 22 · Independent management brief
# Pick a booking with short notice and a long stay. Collect its five nearest records before and after scaling. Explain which guest entered the comparison and why.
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
# List absolute differences in both fields beside the row identifiers. Divide by the fitted training standard deviations and recompute distances. Report the overlap and the change in votes. Retain tied records in your audit even when only five can cast a vote.
#
# **Return to your first call.** The definition of similar is part of the policy. Changing the unit can change the neighbours. Explain whether your recommendation changed and name the specific result that influenced it.
# ## 23 · Method index
# |Method|First note|
# |---|---|
# |`agg`|Section 04|
# |`append`|Section 08|
# |`arange`|Section 08|
# |`argsort`|Section 03|
# |`array`|Section 03|
# |`astype`|Section 18|
# |`between`|Section 13|
# |`binomial`|Section 20|
# |`DecisionTreeClassifier`|Section 21|
# |`default_rng`|Section 08|
# |`fit`|Section 05|
# |`get_dummies`|Section 13|
# |`groupby`|Section 13|
# |`idxmax`|Section 05|
# |`idxmin`|Section 13|
# |`KNeighborsClassifier`|Section 06|
# |`make_pipeline`|Section 15|
# |`map`|Section 14|
# |`mean`|Section 07|
# |`median`|Section 08|
# |`predict`|Section 08|
# |`predict_proba`|Section 06|
# |`ravel`|Section 20|
# |`reshape`|Section 20|
# |`score`|Section 07|
# |`sort`|Section 08|
# |`sqrt`|Section 04|
# |`StandardScaler`|Section 05|
# |`transform`|Section 05|
# |`value_counts`|Section 17|
