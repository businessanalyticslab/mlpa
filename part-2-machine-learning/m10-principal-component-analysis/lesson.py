# Python cell script · M10 · Principal component analysis
# https://businessanalyticslab.github.io/mlpa/guides/M10.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M10.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m10-principal-component-analysis/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m10-principal-component-analysis/practice.ipynb)
# # M10 · Principal component analysis
#
# A music app places two songs so close that the icons touch. One is ideal for a workout and the other is almost acoustic. Find out whether the map or the playlist rule is responsible.
#
# ### What you will decide
#
# PCA preserves overall variation efficiently. A particular listener may care about a small direction the map discards.
#
# |Question|Case definition|
# |---|---|
# |What does one observation represent?|One fictional track|
# |What do we want to learn?|No target in the projection|
# |What information must stay outside the inputs?|Later skips and saves|
# |What happens after scoring?|Make a playlist map|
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
# Start with the pictures. Move the controls in the [interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M10.html), inspect a surprising result and try the question before opening its answer. In Colab run the cells from the beginning. Each case starts a fresh analysis and can reuse names from the previous one. In Spyder use the cell markers in the [Python file](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m10-principal-component-analysis/lesson.py). The saved tables are a reference for checking your own run. Randomised fits, runtime measurements and small numerical details can vary across installations.
#
# [Open the classroom simulation and quiz](https://businessanalyticslab.github.io/mlpa/#M10/lab)
# ### Project a song onto a ruler
#
# Put two tracks on a sheet at coordinates (1, 3) and (3, 1). Lay a ruler along the rising diagonal. Drop a perpendicular from each track to the ruler. Repeat along the falling diagonal. Decide which view a listener interested in the difference would choose.
#
# **Check yourself.** What should we notice?
#
# **Reasoning.** Both tracks have the same coordinate sum, so they occupy the same point on the rising diagonal. Their differences have opposite signs, so the falling diagonal separates them. With just these two centred observations the falling diagonal contains all variation. Add a third track before claiming the same for the entire catalogue.
#
# [Watch the narrated walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M10.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m10)
# ## 01 · Open the case file
# Our working file is [tracks.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/tracks.csv). One row represents **one fictional track**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
#
# `df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/tracks.csv")`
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
df=load_table("tracks")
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

# **Review decision.** Reserve later skips and saves for the appropriate later audit. Name a field that would become unreliable if the source software changed. Who should be notified before the next prediction?
# ## 03 · Which song sounds closest?
# Five audio descriptors compete to define similarity. Beats per minute spans much larger numbers than energy or danceability. Squared distance in the raw table can be almost entirely tempo. PCA finds new directions that capture variation. It inherits the meaning of variation from the units chosen first.

# %%
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

Z = StandardScaler().fit_transform(df)
pca = PCA().fit(Z)
raw = PCA().fit(df)
view = pd.DataFrame(
    {
        "Raw": raw.explained_variance_ratio_,
        "Scaled": pca.explained_variance_ratio_,
    },
    index=range(1, 6),
)
view.index.name = "Component"
view.columns.name = "Variance share"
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
# At **1** on the component axis, read **Raw** as 0.9998 and **Scaled** as 0.7787.
#
# A dominant first axis can reflect units. Standardisation gives each descriptor equal starting variance. That too is an assumption. A running playlist may have good reasons to privilege tempo.
# ### Check the calculation
#
# Locate the first observation by position. Check the units before interpreting its values.

# %%
print(view.iloc[0].round(4))

# ### Method notes
#
# **`StandardScaler`**  Each column gets its own training mean and scale. A transformed value of two means two fitted standard deviations above that column’s mean. It does not mean twice the original amount. Save these values for later inference. Large outliers can pull both the mean and the scale, so inspect distributions first.
#
# **`fit_transform`**  This convenience method learns a representation and returns transformed training rows. The vocabulary, medians or scaling factors become part of the recipe. To process later examples reuse the same object with transform. Asking for a fresh fit on later rows would move the reference points against which the model was trained.
#
# **`PCA`**  n_components specifies how many new directions to keep. Fitting centres the measurements but does not automatically give each feature equal variance. components_ contains the directions. transform returns coordinates of examples along those directions. A new set of coordinates cannot be read as the original measurements.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
# **Check yourself.** Would changing beats per minute into beats per second alter raw PCA?
#
# **Reasoning.** Yes. The numerical variance changes by the square of the conversion.
# ## 04 · Read shared movement
# Covariance is the average product of centred deviations, commonly using n−1 in a sample. Two descriptors moving together contribute positive products. Opposite directions give negative products. Correlation divides by both standard deviations. On standardised inputs PCA can exploit a pattern shared by several columns instead of repeating it on the screen.

# %%
import seaborn as sns

fig, ax = plt.subplots(figsize=(7, 4))
sns.heatmap(
    df.corr(), annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="vlag", ax=ax
)
plt.show()

# Ignore the diagonal. Look for strong blocks and for a descriptor that varies independently. A negative correlation can still support compression because one column provides information about the other in reverse.
# ### Method notes
#
# **`heatmap`**  Rows and columns in the supplied table determine the geometry. A colour bar supplies the value scale. When a second table supplies annotations, match its row and column order before drawing.
#
# **`corr`**  Pairwise correlation can use different subsets when some fields have missing values. Inspect paired counts before comparing coefficients. A mechanically derived variable can appear strongly associated with its inputs without offering new evidence.
# **Check yourself.** Could two uncorrelated features still be related?
#
# **Reasoning.** Yes. A curved relationship can give almost zero linear correlation.
# ## 05 · Turn the map
# Picture projecting each song onto a ruler. Rotate the ruler until the projected positions spread out as far as possible. This direction is the first principal component. The second captures the greatest remaining spread subject to a right angle. Its scores are uncorrelated with the first on the fitted data. The directions are eigenvectors of the covariance matrix and their variances are eigenvalues.

# %%
angles = np.arange(0, 181, 15)
pair = Z[:, [1, 2]]
view = pd.DataFrame(
    {
        "Projected spread": [
            np.var(pair @ np.array([np.cos(t), np.sin(t)]), ddof=1)
            for t in np.radians(angles)
        ]
    },
    index=angles,
)
view.index.name = "Degrees"
view.columns.name = "Projected variance"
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
# Compare **Projected spread** at degrees settings **0** and **45**. The displayed values are 1.0112 and 1.9377.
#
# This rotation uses only energy and danceability. At 180 degrees the ruler is reversed. All signs change while distances and variance remain identical. The full model finds directions in five dimensions.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# ### Method notes
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`var`**  Variance collects squared departures from a centre. It grows with the square of a unit conversion. A minutes-to-seconds change multiplies the variance by 3,600 while multiplying standard deviation by 60.
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** Why can two software packages show mirrored maps?
#
# **Reasoning.** Both orientations of the same axis are valid.
# ## 06 · Name an invisible direction
# The components matrix gives one weight per original descriptor for each axis. A track score is the sum of its standardised values multiplied by those weights. People also use the word loadings for weights scaled by the square root of component variance. State the convention. Here we plot unit direction weights.

# %%
scores = pca.transform(Z)
view = pd.DataFrame(
    pca.components_[:2].T, index=df.columns, columns=["Axis one", "Axis two"]
)
print(Z[0] @ pca.components_[0], scores[0, 0])
view.index.name = "Descriptor"
view.columns.name = "Direction weight"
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
# At **acoustic** on the descriptor axis, read **Axis one** as -0.5042 and **Axis two** as 0.0277.
#
# Large absolute weights shape the axis. Opposite signs describe a contrast. Check tracks at both ends before giving it a name. A component labelled party energy is an interpretation, not listener research.
# ### Check the calculation
#
# Inspect the last two rows. These are selected by position. Check how the source table was ordered before treating them as the latest observations.

# %%
display(view.tail(2).round(3))

# ### Method notes
#
# **`transform`**  Read this as applying a stored rule. A scaler returns rescaled measurements. A text vectorizer returns known-token columns. For a fitted K-means object the columns are distances to the learned centres. Consult the transformation being used before interpreting a number as an original business measurement.
# **Check yourself.** Does a large negative coefficient mean the descriptor is undesirable?
#
# **Reasoning.** No. Reversing the axis would change its sign.
# ## 07 · What gets lost?
# Project a song onto only a few components and map it back. Inverse transformation restores the fitted mean and retained directions. Discarded directions return at their average. A small global loss can hide damage to a feature important to a niche listener. Compare cumulative explained variance with reconstruction error.

# %%
def rebuild(n):
    model = PCA(n).fit(Z)
    back = model.inverse_transform(model.transform(Z))
    return model.explained_variance_ratio_.sum(), np.mean((Z - back) ** 2)


view = pd.DataFrame(
    [rebuild(i) for i in range(1, 6)],
    index=range(1, 6),
    columns=["Retained fraction", "Mean squared loss"],
)
view.index.name = "Directions kept"
view.columns.name = "Standardised scale"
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
# At **3** on the directions kept axis, read **Retained fraction** as 1 and **Mean squared loss** as 0.
#
# Because the columns have unit population variance, the average squared reconstruction error here is the discarded fraction up to rounding. Recovering all five dimensions should reproduce the input. A two-dimensional plot chooses convenience over perfect fidelity.
# ### Check the calculation
#
# Read the simple column averages. Each plotted row receives equal weight regardless of how many observations it represents.

# %%
print(view.mean().round(4))

# ### Method notes
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
# **Check yourself.** Can an axis with little variance matter?
#
# **Reasoning.** Yes. A small variation in vocals may be critical for someone seeking instrumental music.
# ## 08 · Transfer to a consumer survey
# Suppose a service survey contains speed, convenience and trust. The first two move almost together. A map can compress them while losing a minority concerned about trust. Simulate a survey and compare how much information each item loses. The example uses continuous scores for clarity. Ordinal survey scales need extra care.

# %%
rng = np.random.default_rng(7)
speed = rng.normal(size=120)
survey = np.column_stack(
    [speed, speed + rng.normal(0, 0.2, 120), rng.normal(size=120)]
)
U = StandardScaler().fit_transform(survey)


def errors(k):
    m = PCA(k).fit(U)
    return ((U - m.inverse_transform(m.transform(U))) ** 2).mean(0)


view = pd.DataFrame(
    {"One component": errors(1), "Two components": errors(2)},
    index=["Speed", "Convenience", "Trust"],
)
view.index.name = "Survey item"
view.columns.name = "Mean squared loss"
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
# At **Speed** on the survey item axis, read **One component** as 0.0361 and **Two components** as 0.0111.
#
# The first direction rewards a duplicated theme. A survey designer can change the map by asking several variants of a question. Check item balance before reporting that customers care most about one theme.
# ### Check the calculation
#
# Look at the last row in isolation and reconstruct its position on the chart.

# %%
print(view.iloc[-1].round(4))

# ### Method notes
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
# **Check yourself.** Can PCA infer what causes satisfaction?
#
# **Reasoning.** No. It summarises input variation without a satisfaction outcome.
# ## 09 · Compare the same observations
# Measure how closely reconstructed descriptors match the originals for each song. Compare a one-axis list with a two-axis map. These projections are fitted and graded on the same catalogue.
#
# The unit on the report is **average squared reconstruction error**. Call the current arrangement A and the proposed alternative B. Lower cost is better. To compare them fairly, retain both outcomes on the same row. An easy case should help both methods, and a difficult case should challenge both. Comparing A on an ordinary Monday and B during a disruption would mix a change of method with a change of workload.
#
# We will subtract B from A. A positive number means the proposed change saves something. A negative number means it makes this case worse. This convention is easy to reverse by accident, so check the first observation by hand before showing the result to a manager.

# %%
d = df.copy()
one = PCA(1).fit(Z)
two = PCA(2).fit(Z)
before_cost = np.asarray(
    ((Z - one.inverse_transform(one.transform(Z))) ** 2).mean(1), dtype=float
)
after_cost = np.asarray(
    ((Z - two.inverse_transform(two.transform(Z))) ** 2).mean(1), dtype=float
)
print(len(before_cost), len(after_cost))


# %%
paired = pd.DataFrame(
    {
        "A": before_cost,
        "B": after_cost,
        "group": np.asarray(
            np.where(d.vocal > d.vocal.median(), "More vocal", "Less vocal")
        ),
    }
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

# A second orthogonal direction should never worsen the exact reconstruction of an individual training song beyond rounding. This check evaluates representation, not whether listeners like the result. Try covering the totals and reading only the three bars. What conclusion would you draw? Now recover the sizes of gains and losses. Explain why a majority vote over cases need not agree with the total saving.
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
ax.set_xlabel("Mean saving in average squared reconstruction error")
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
# ## 13 · Programme a film festival
# The cinema needs three kinds of promotional material and space for one audience map. Build a profile for each screening from posted price, reservations, pre-show rating and weekend status. Leave eventual attendance aside until the map has been designed. A show is the unit of analysis. Similar screenings do not imply that the people in the auditorium share a personality.

# %%
cin = load_table("cinema")
past = cin[cin.day <= 168]
later = cin[cin.day > 168]
fields = ["price", "advance", "rating", "weekend"]
display(past.head())
view = past.groupby("film")[["advance", "seats"]].mean()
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
# At **Thriller** on the film axis, read **advance** as 32.0595 and **seats** as 89.5238.
#
# The category means conceal variation within a programme. A matinee with strong advance bookings may have more in common with a booked-out comedy than with another family screening. Consider whether the staff can implement a policy that cuts across film genres.
# ### Check the calculation
#
# Locate the smallest plotted value in each column. If two rows tie the first one is returned.

# %%
print(view.idxmin())

# ### Method notes
#
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.
#
# **`idxmin`**  This returns the index label at the smallest observed value per column. Look back at the table to recover the value itself. When several settings perform almost equally, consider simplicity, sampling uncertainty and whether the improvement clears a business hurdle.
# **Check yourself.** Why exclude seats from the map?
#
# **Reasoning.** We want to choose a promotion before the screening. Final attendance is unavailable.
# ## 14 · Change the scale of the map
# A projection keeps directions with large variance. A centre-based partition pays attention to large squared distances. Both respond to scale. Measure each column’s share of total variance before and after standardisation. The weekend field is a binary switch. Equal variance gives it considerable influence because a jump between states is a discrete move.

# %%
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

scale = StandardScaler().fit(past[fields])
z = scale.transform(past[fields])
variance = past[fields].var()
view = pd.DataFrame(
    {
        "Raw": variance / variance.sum(),
        "Standardised": z.var(0) / z.var(0).sum(),
    },
    index=fields,
)
view.index.name = "Field"
view.columns.name = "Share of variance"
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
# At **price** on the field axis, read **Raw** as 0.8578 and **Standardised** as 0.25.
#
# Switching a ticket price from rupees to paise could dominate the raw solution without changing any product. Equalising variance removes that unit problem. It does not settle how heavily weekend status should influence a campaign.
# ### Check the calculation
#
# Count rows and series before comparing the bars. A summary row may represent many transactions.

# %%
print(view.shape)

# **Check yourself.** How would you test the weekend choice?
#
# **Reasoning.** Fit once with weekend, once without and compare which screenings change groups.
# ## 15 · Separate pictures from assignments
# Fit three groups on the four measurements and project the results into two dimensions. Then cluster directly on the two-dimensional picture. These are different procedures. Projection maximises retained spread. Clustering searches for compact groups. A small direction discarded by the map may still separate two commercially distinct offers.

# %%
from sklearn.metrics import adjusted_rand_score, silhouette_score


def group(X):
    return KMeans(3, random_state=21, n_init=15).fit(X)


full = group(z)
projection = PCA(2).fit(z)
coords = projection.transform(z)
flat = group(coords)
print(adjusted_rand_score(full.labels_, flat.labels_))
fig, ax = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
for a, g, title in zip(
    ax, [full, flat], ["Group then project", "Project then group"]
):
    a.scatter(*coords.T, c=g.labels_, s=14, cmap="viridis", alpha=0.6)
    a.set(title=title, xlabel="First direction", ylabel="Second direction")
plt.show()

# Each mark has the same coordinates in both pictures. Only assignment changes. Numbers attached to centres are arbitrary, so judge whether points stay together. Adjusted Rand agreement handles renaming. A rotated screen does not add back lost dimensions.
# ### Method notes
#
# **`KMeans`**  n_clusters fixes how many centres must be located. n_init asks the algorithm to try several starting arrangements and keep the lowest final inertia. random_state makes those starts repeatable. The reported cluster_centers_ live on the input scale supplied to fit, including any logarithms or standardisation.
#
# **`adjusted_rand_score`**  This compares two assignment lists for the same observations. It counts whether pairs belong together across both arrangements and adjusts for chance. One means agreement up to a relabelling. Values near zero suggest chance-level agreement and negative values are possible.
# **Check yourself.** What if colourful regions overlap?
#
# **Reasoning.** The projection may hide separation. Inspect distances in the original standardised space and consider genuinely ambiguous cases.
# ## 16 · How much detail should survive?
# Repeat with one to four components. Retention reports how much overall variation survives. Agreement compares the resulting partition with the original grouping. Both can be high, but neither is guaranteed by the other. A four-dimensional rotation preserves all distances up to numerical precision.

# %%
experiments = []
for n in range(1, 5):
    proj = PCA(n).fit(z)
    projected = proj.transform(z)
    model = group(projected)
    experiments.append(
        [
            proj.explained_variance_ratio_.sum(),
            adjusted_rand_score(full.labels_, model.labels_),
            silhouette_score(z, model.labels_),
        ]
    )
view = pd.DataFrame(
    experiments,
    index=range(1, 5),
    columns=["Retention", "Agreement", "Original silhouette"],
)
view.index.name = "Directions"
view.columns.name = "Index"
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
# At **3** on the directions axis, read **Retention** as 0.7702 and **Agreement** as 0.4355.
#
# Evaluate silhouette back on the same original ruler in every trial. Computing it in a compressed space could reward an algorithm for erasing difficult differences. The same silhouette value can still hide a tiny expensive segment.
# ### Check the calculation
#
# Read the first series without the other columns. State what information is lost by showing just one measure.

# %%
print(view.iloc[:,0].round(3))

# ### Method notes
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.
#
# **`silhouette_score`**  Supply the observations in the distance space being evaluated together with one assignment per observation. The result averages individual silhouette values. Large groups therefore have more influence. Inspect small groups separately before spending money on a dedicated campaign.
# **Check yourself.** How should the editor use a two-axis printout?
#
# **Reasoning.** Present it as a simplified display and state how the actual assignments were made.
# ## 17 · Write a useful group description
# A centre expresses an average in transformed coordinates. Invert the scaling to recover rupees and reservations. A group average of 0.7 for weekends means about seven screenings in ten occur on those days. It does not describe a possible individual day. Read within-group variation alongside each description.

# %%
profile = pd.DataFrame(
    scale.inverse_transform(full.cluster_centers_), columns=fields
)
display(profile)
summary = past.groupby(full.labels_).advance
view = summary.quantile([0.25, 0.5, 0.75]).unstack()
view.columns = ["Lower quarter", "Median", "Upper quarter"]
print(summary.size())
view.index.name = "Group"
view.columns.name = "Advance tickets"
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
# At **0** on the group axis, read **Lower quarter** as 38 and **Median** as 46.
#
# If two groups have similar ticket ranges but different days, staffing by volume alone may not need both descriptions. A marketing team scheduling weekend reminders might still value the distinction. Evaluate the segmentation against the action it serves.
# ### Check the calculation
#
# Identify the tick labels used in this comparison. They describe the groups or settings, not necessarily a continuous timeline.

# %%
print(view.index.tolist())

# ### Method notes
#
# **`quantile`**  The probability argument is a fraction between zero and one. With linear interpolation the result can lie between observations. Keep the chosen interpolation method consistent across groups and report how many measurements support the estimate.
#
# **`size`**  A grouped size counts records including those with missing measurements. A grouped column count can be smaller because it counts present values only. Exposing both helps a reviewer see the denominator behind an average.
# **Check yourself.** Why avoid calling a group premium merely because of price?
#
# **Reasoning.** Ticket price is a product setting. No individual willingness to pay has been measured.
# ## 18 · Place new shows without moving the map
# Keep the original transformation and centres. Apply both to the final six weeks. That preserves the meaning of each group. Compare the typical distance to the nearest training centre for earlier and later shows. A new kind of event might be far from every centre even though predict always returns a group.

# %%
fresh = scale.transform(later[fields])
g = full.predict(fresh)
dist = full.transform(fresh).min(1)
early = full.transform(z).min(1)
view = pd.DataFrame(
    {
        "Earlier": pd.Series(early).groupby(full.labels_).mean(),
        "Later": pd.Series(dist).groupby(g).mean(),
    }
)
print(
    "Review beyond",
    np.quantile(early, 0.95),
    sum(dist > np.quantile(early, 0.95)),
)
view.index.name = "Group"
view.columns.name = "Mean nearest-centre distance"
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
# At **2** on the group axis, read **Earlier** as 1.7155 and **Later** as 1.6381.
#
# The 95th percentile is a classroom review trigger. It implies some familiar cases will be sent for review. Adjust the trigger to staff capacity and the cost of assigning the wrong creative. Check whether a particular film category is overrepresented.
# ### Check the calculation
#
# Switch the rows and columns. The same observations can be easier to inspect across a row than down a long table.

# %%
display(view.round(2).T)

# ### Method notes
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
# **Check yourself.** Why not fit a separate scaler on the new period?
#
# **Reasoning.** It would redefine the ruler and could hide genuine movement.
# ## 19 · Test a campaign proposal
# Compare the eventual busy share in each frozen group. A rival venue enters the final period. The rate of busy shows can change even with a similar input map. The promoter proposes spending on the least busy group. Examine the base rate but keep the effect of promotion separate.

# %%
view = pd.DataFrame(
    {
        "Before": past.groupby(full.labels_).busy.mean(),
        "After": later.groupby(g).busy.mean(),
    }
)
display(
    later.groupby(g).agg(shows=("day", "size"), average=("seats", "mean"))
)
view.index.name = "Group"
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
# At **2** on the group axis, read **Before** as 0.5069 and **After** as 0.4167.
#
# The group with the most spare seats may also be the least responsive. An offer could move existing buyers from full to discounted tickets. Compare incremental revenue net of discounts and marketing expense across randomly assigned eligible showings.
# ### Check the calculation
#
# Read the highest value in each series. Use the full table to find the observation behind it.

# %%
print(view.max().round(3))

# ### Method notes
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** How could nearby screenings interfere?
#
# **Reasoning.** Promotion can move customers between shows. Consider assigning entire programme weeks or separate venues to different treatments.
# ## 20 · Worked lab · Principal component analysis
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### Compress a playlist without losing its meaning
#
# A song has five measurements. A scatterplot offers only two axes. Choosing tempo and energy is simple, but these can be nearly the same signal. Principal component analysis, or PCA, constructs new axes from combinations of the original measurements. It uses no genre or preference label. The goal is to preserve as much spread as possible for the chosen number of coordinates.
#
# ### Imagine turning a strip of paper
#
# Plot standardised tempo against energy. If the points form a diagonal cloud, place a strip through its centre and drop each point onto the strip at a right angle. Rotate the strip. Along the long direction, the projected marks spread out. Across the cloud they bunch together. The first principal component chooses the direction with the greatest variance of projected positions.
#
# The second component chooses the greatest remaining spread while remaining perpendicular to the first. In two dimensions, keeping both simply rotates or reflects the picture. Throwing away the second coordinate projects all songs onto one line. Information is lost only when coordinates are discarded.
#
# ### Follow one song through the calculation
#
# Suppose a track is one standard deviation above average in tempo and half a standard deviation above average in energy. A unit direction with weights 0.8 and 0.6 has length one because 0.8² + 0.6² = 1. Its score is 0.8 × 1 + 0.6 × 0.5 = 1.1. The weights specify the direction. The score locates a particular song. Mixing up these two ideas leads to misreading a component table.
#
# The covariance matrix records how the centred variables move together. Its principal directions are called eigenvectors. The variance along each direction is its eigenvalue. Software can find equivalent directions by decomposing the data matrix directly. Dividing one direction’s variance by total variance gives its explained variance ratio.
#
# ### Use the result deliberately
#
# In these simulated tracks, acoustic fraction is constructed as one minus energy. That exact redundancy helps explain the unusually high compression. Real audio measurements need not behave this way. Repeating a signal in several columns can still give it excessive influence after scaling.
#
# A curator interested in a broad visual tour might accept two directions. A recommendation service needs to ask a different question. For every track, which other track is nearest before and after compression? If that answer changes often, use the map to explore and the full space to rank. The extension on film recommendations asks what happens when the listener has no history.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(18)
beat = rng.uniform(0,1,90)
df = pd.DataFrame(dict(bpm=(80+80*beat).round(),energy=beat,
    dance=(.7*beat+rng.uniform(0,.3,90)),acoustic=1-beat,
    vocal=rng.uniform(0,1,90))).round(3)
print(df.head().to_string(index=False))

# ### 01 / Give every feature a fair scale
# Track IDs are row numbers. The audio descriptors are fictional. Standardise each column so the large tempo values cannot dominate simply because of their units. Correlated features may still describe the same property repeatedly.

# %%
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
X = StandardScaler().fit_transform(df)
print(df.corr().round(2))

# ### Project a point onto a direction
#
# |Point|First coordinate (x+y)/√2|Second (x−y)/√2|
# |---|---|---|
# |(1, 1)|1.414|0|
# |(1, −1)|0|1.414|
# |(0, 0)|0|0|
#
# Keeping only the first direction collapses the last two points to one location. This is the geometric price of compression even when the discarded coordinate carries little overall variance.
# ### 02 / Rotate, then discard
# A principal component is a weighted sum of centred features. The first direction captures the largest variance. Each subsequent direction is perpendicular to the earlier ones and captures as much remaining variance as possible. Keeping just two coordinates discards variation along the other directions.

# %%
pca = PCA().fit(X)
coords = pca.transform(X)[:,:2]
print("Component directions")
print(pd.DataFrame(pca.components_[:2].T,index=df.columns,columns=["PC1","PC2"]).round(2))
print("Variance retained",pca.explained_variance_ratio_[:2].sum())
plt.scatter(*coords.T,c=df.vocal,cmap="viridis")
plt.colorbar(label="Vocal fraction")
plt.xlabel("PC 1")
plt.ylabel("PC 2")
plt.title("Track positions after projection")
plt.show()

# Compare signs and magnitudes. Opposite signs for energy and acoustic indicate a contrast. Flipping every sign of a component mirrors the map without changing distances.
# ### 03 / Challenge a recommendation
# Exclude the zero distance from each song to itself. Find the most distorted neighbour by measuring how much farther away the map’s pick is than the true nearest track.

# %%
def distances(values):
    result = pairwise_distances(values)
    np.fill_diagonal(result,np.inf)
    return result
full = distances(X)
flat = distances(coords)
pick = flat.argmin(axis=1)
original = full.argmin(axis=1)
gap = full[np.arange(len(X)),pick]-full.min(axis=1)
i = gap.argmax()
print("Changed matches",sum(pick!=original))
print("Query, map pick, full pick")
print(df.iloc[[i,pick[i],original[i]]])

# High retained variance can coexist with bad local matches. Use the map for browsing and rerank candidates with full features. Whether anyone enjoys the result needs listener feedback.
# ### Reading the result
# Two components retain 97.5% of variation, yet only 52.2% of tracks keep their nearest neighbour.
# ### In class · 15 minutes
# Build maps with one, two and three components. Compare nearest-neighbour agreement with all five features and identify a track whose recommendation changes. Explain one mismatch using the original features.
#
# **Exit question** · What does high retained variance guarantee? Choose between “Much global variation remains” and “Every nearest neighbour survives”. Defend your answer before checking the interactive reader.
# ### Take this further
# [What should we screen next?](https://businessanalyticslab.github.io/mlpa/#X01) · The campus film club has one screen and a new member with no viewing history. Build a short list from preferences and compare it with a popularity rule. Start after M06 and M10.
# ### Method notes
#
# **`argmax`**  An index of a maximum is useful for locating the associated observation. If several positions share that value, the first can be returned. On a multidimensional array a flattened position needs conversion back to coordinates.
# ## 21 · Compare methods · Nearest neighbours
# Would a neighbour selected on the map remain close using every descriptor?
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
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`ravel`**  A flattened array can be a view. The default traversal reads across the last axis first. Keep the original shape and traversal convention with saved features so a future reader can reconstruct the image.
#
# **`KNeighborsClassifier`**  Fitting stores the reference examples. Scoring looks up n_neighbors nearby rows and combines their votes. Scaling, distance and weighting determine who gets a say. The prediction service needs access to the reference set, so response time and storage often grow with the training collection.
#
# **`make_pipeline`**  Follow the arguments from left to right like stations at an airport. Each intermediate station must know how to transform a table. The final station makes the decision or estimate. A validation routine can copy and fit this entire chain in each round, protecting the validation rows from the learning steps.
#
# **`predict_proba`**  One incoming row produces one row of class probabilities. Look up the ordering in classes_. The slice [:, 1] keeps the second column for every row. It represents the positive event here because the classes are ordered zero then one. A score needs calibration evidence before using it to provision rooms or staff.
#
# **`reshape`**  The new dimensions must multiply to the original number of entries. The single inferred dimension is written as −1. A successful reshape proves a size constraint, but only the source order can establish the meaning of the new coordinates.
#
# **`score`**  The default score depends on the estimator. Classifiers commonly report fraction correct and regressors commonly report R². Always identify the metric before comparing results. A custom scoring rule can be more appropriate when the decision has a hard capacity limit or unequal costs.
# ## 22 · Independent management brief
# Pick a track and compare the nearest track on one, two and five components. Write a listener-facing explanation for the biggest disagreement.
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
# Find distances in standardised feature space, exclude the track itself, then repeat after projection. Inspect absolute differences on the features omitted most strongly. A listener promise about vocals may require a separate filter even if the projected map retains most variation.
#
# **Return to your first call.** PCA preserves overall variation efficiently. A particular listener may care about a small direction the map discards. Explain whether your recommendation changed and name the specific result that influenced it.
# ## 23 · Method index
# |Method|First note|
# |---|---|
# |`adjusted_rand_score`|Section 15|
# |`agg`|Section 19|
# |`append`|Section 16|
# |`arange`|Section 05|
# |`argmax`|Section 20|
# |`array`|Section 05|
# |`binomial`|Section 21|
# |`corr`|Section 04|
# |`default_rng`|Section 08|
# |`fit`|Section 03|
# |`fit_transform`|Section 03|
# |`groupby`|Section 13|
# |`heatmap`|Section 04|
# |`idxmax`|Section 05|
# |`idxmin`|Section 13|
# |`KMeans`|Section 15|
# |`KNeighborsClassifier`|Section 21|
# |`make_pipeline`|Section 21|
# |`mean`|Section 07|
# |`PCA`|Section 03|
# |`predict`|Section 18|
# |`predict_proba`|Section 21|
# |`quantile`|Section 17|
# |`ravel`|Section 21|
# |`reshape`|Section 21|
# |`score`|Section 21|
# |`silhouette_score`|Section 16|
# |`size`|Section 17|
# |`StandardScaler`|Section 03|
# |`transform`|Section 06|
# |`var`|Section 05|
