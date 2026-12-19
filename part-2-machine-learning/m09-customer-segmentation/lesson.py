# Python cell script · M09 · K-means and RFM
# https://businessanalyticslab.github.io/mlpa/guides/M09.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M09.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m09-customer-segmentation/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m09-customer-segmentation/practice.ipynb)
# # M09 · K-means and RFM
#
# The marketing director has budget for three messages. The analyst has discovered five colourful clusters. Before paying for artwork, decide which distinctions can change an offer and which merely look interesting.
#
# ### What you will decide
#
# A map describes past shopping behaviour. Campaign profitability depends on a comparison with customers who would have purchased anyway.
#
# |Question|Case definition|
# |---|---|
# |What does one observation represent?|One eligible customer|
# |What do we want to learn?|No given segment label|
# |What information must stay outside the inputs?|Future campaign response|
# |What happens after scoring?|Design groups for a controlled offer|
#
# **Make a first call.** Write the action you would authorise today and one piece of evidence that could change it. Keep the note until the final briefing. If you work in a team, ask one person to represent the customer, another to defend the budget and a third to check how the evidence was collected.
#
# ### Choose a path
#
# |Session|Activity|Your output|
# |---|---|---|
# |1 · See the model|Explore the first 9 visual explanations|A sketch and a prediction in your own words|
# |2 · Change the setting|Move the method into the cinema case|A decision with a numerical comparison|
# |3 · Check the reasoning|Run the worked lab and compare with M10|A reproducible test and a limitation|
# |4 · Defend the decision|Complete the independent brief and practice file|A short recommendation for management|
#
# Start with the pictures. Move the controls in the [interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M09.html), inspect a surprising result and try the question before opening its answer. In Colab run the cells from the beginning. Each case starts a fresh analysis and can reuse names from the previous one. In Spyder use the cell markers in the [Python file](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m09-customer-segmentation/lesson.py). The saved tables are a reference for checking your own run. Randomised fits, runtime measurements and small numerical details can vary across installations.
#
# [Open the classroom simulation and quiz](https://businessanalyticslab.github.io/mlpa/#M09/lab)
# ### Move the flags
#
# Place six cards at purchase counts 1, 2, 3, 8, 9 and 13. Put two flags at 1 and 3. The card at two ties and joins the first flag. Have each group calculate its new average and move its flag. Repeat until no card changes hands.
#
# **Check yourself.** What should we notice?
#
# **Reasoning.** After one move the flags sit at 1.5 and 8.25. The card at three now prefers the first group. After the next move the flags sit at 2 and 10. The midpoint is six. Every card stays put. Compare the original assignments and the final ones before using group numbers as customer labels.
#
# [Watch the narrated walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M09.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m09)
# ## 01 · Open the case file
# Our working file is [retail.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/retail.csv). One row represents **one eligible customer**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
#
# `df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/retail.csv")`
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
df=load_table("retail")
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

# **Review decision.** Reserve future campaign response for the appropriate later audit. Name a field that would become unreliable if the source software changed. Who should be notified before the next prediction?
# ## 03 · Start with the offer
# A retailer can send a welcome offer, a loyalty reward or a return invitation. Those are different actions. A customer with one large purchase may deserve a different message from someone with twelve modest orders. Recency counts days since the latest kept order, frequency counts distinct kept invoices and monetary value adds their rupees. Recent means a small recency number. Decide whether a returned order should count before constructing the customer table.

# %%
kept = df.loc[df.returned]
r = kept.groupby("id").agg(
    days=("day", lambda s: 365 - s.max()),
    orders=("invoice", "nunique"),
    spend=("inr", "sum"),
)
print(len(r), df.id.nunique())
view = (
    r[["spend"]]
    .groupby(
        pd.cut(
            r.orders,
            [0, 3, 6, 9, 12, 100],
            labels=["1–3", "4–6", "7–9", "10–12", "13+"],
        ),
        observed=True,
    )
    .median()
    .dropna()
)
view.index.name = "Kept orders"
view.columns.name = "Median annual INR"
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
# Compare **spend** at kept orders settings **7–9** and **1–3**. The displayed values are 7,004 and 1,055.
#
# The chart groups by frequency before looking at value. Spending and order count may be related, so including both can give purchasing activity more weight than intended. People with only returns are absent and need a separate service rule.
# ### Check the calculation
#
# Locate the first observation by position. Check the units before interpreting its values.

# %%
print(view.iloc[0].round(4))

# ### Method notes
#
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
#
# **`nunique`**  Distinct counts ignore missing observations by default. To detect duplicate keys, compare the count with the number of present records and check missingness separately. A unique value in one extract may be reused across days.
#
# **`cut`**  Supply ordered boundary values and define which endpoint belongs to each interval. Values outside the supplied limits become missing. Verify the first and final groups, especially when the lower boundary equals a real observation.
#
# **`median`**  Sort the measurements first. For an odd count the middle observation determines the result. For an even count average the central pair. The median can resist an extreme value while still changing when many observations move together.
#
# **`dropna`**  Specify the columns necessary for the particular analysis in subset. Dropping every row with any missing field can remove valid observations and change the study population. Compare inclusion rates across groups.
# **Check yourself.** Why not cluster invoice rows?
#
# **Reasoning.** A frequent shopper would influence the fit many times and might receive several conflicting messages.
# ## 04 · Move two centres by hand
# Pretend purchase counts are 1, 2, 3, 8, 9 and 13. Place two cardboard flags at 1 and 3. Assign each receipt to the nearer flag, breaking ties toward the first. Replace each flag with its group mean. Repeat. Membership can change when the boundary moves. Each new mean minimises the sum of squared distances for its assigned records.

# %%
orders = np.array([1, 2, 3, 8, 9, 13])
centres = np.array([1.0, 3.0])
history = []
for i in range(5):
    distance = (orders[:, None] - centres) ** 2
    owner = distance.argmin(1)
    history.append(centres.copy())
    print(i, owner, distance.min(1).sum())
    centres = np.array([orders[owner == j].mean() for j in [0, 1]])
view = pd.DataFrame(history, columns=["Flag A", "Flag B"])
view.index.name = "Round"
view.columns.name = "Order count at centre"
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
# At **4** on the round axis, read **Flag A** as 2 and **Flag B** as 10.
#
# Initially the second flag absorbs nearly all the long-distance observations. Watch the customer with three orders switch sides. Once assignments and means stop changing, another round makes no improvement. The centre can be fractional even though every order count is whole.
# ### Check the calculation
#
# Inspect the range of the displayed values in each column. The minimum and maximum may belong to different rows.

# %%
display(view.agg(['min','max']).round(4))

# ### Method notes
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
# **Check yourself.** Does convergence prove the best partition?
#
# **Reasoning.** No. It proves stability for this sequence. Start from other flags to look for a better solution.
# ## 05 · Design a ruler
# In raw units a ₹500 distance overwhelms a difference of ten days. A log transform compresses very large values. Adding one before the logarithm allows zero days. Standardisation then measures each coordinate in standard deviations. Equal scale is a choice about business importance. Double the recency coordinate and its contribution to squared distance quadruples.

# %%
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

Z = StandardScaler().fit_transform(np.log1p(r))
fit = lambda z, k, seed=4: KMeans(k, n_init=12, random_state=seed).fit(z)
base = fit(Z, 3)
weights = [0.25, 0.5, 1, 1.5, 2, 3]
view = pd.DataFrame(
    {
        "Agreement with equal scales": [
            adjusted_rand_score(base.labels_, fit(Z * [w, 1, 1], 3).labels_)
            for w in weights
        ]
    },
    index=weights,
)
view.index.name = "Recency multiplier"
view.columns.name = "Adjusted Rand index"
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
# Compare **Agreement with equal scales** at recency multiplier settings **0.25** and **1.0**. The displayed values are 0.3802 and 1.
#
# Adjusted Rand compares pairs that stay together or apart, correcting for chance. It does not depend on whether the group is named A or B. A high value describes a stable grouping under this perturbation. It says nothing about response to an offer.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# ### Method notes
#
# **`StandardScaler`**  Each column gets its own training mean and scale. A transformed value of two means two fitted standard deviations above that column’s mean. It does not mean twice the original amount. Save these values for later inference. Large outliers can pull both the mean and the scale, so inspect distributions first.
#
# **`fit_transform`**  This convenience method learns a representation and returns transformed training rows. The vocabulary, medians or scaling factors become part of the recipe. To process later examples reuse the same object with transform. Asking for a fresh fit on later rows would move the reference points against which the model was trained.
#
# **`log1p`**  This computes the natural logarithm of one plus each input and is accurate for very small inputs. Zero stays zero. A change on the resulting scale has a different interpretation from a change measured in the original currency.
#
# **`KMeans`**  n_clusters fixes how many centres must be located. n_init asks the algorithm to try several starting arrangements and keep the lowest final inertia. random_state makes those starts repeatable. The reported cluster_centers_ live on the input scale supplied to fit, including any logarithms or standardisation.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`adjusted_rand_score`**  This compares two assignment lists for the same observations. It counts whether pairs belong together across both arrangements and adjusts for chance. One means agreement up to a relabelling. Values near zero suggest chance-level agreement and negative values are possible.
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** What would justify giving recency more weight?
#
# **Reasoning.** A reason linked to a time-sensitive action and a prospective comparison of campaign outcomes.
# ## 06 · Read the elbow
# Inertia adds squared distances from shoppers to their assigned centres. Each extra centre gives the model more freedom. With a centre for every unique record the distance can be zero and the campaign impossible to operate. An elbow is a bend where the additional reduction becomes much smaller. Read both the level and the saving from the previous choice.

# %%
fits = [fit(Z, k) for k in range(1, 10)]
loss = np.array([f.inertia_ for f in fits])
print("Savings", np.round(-np.diff(loss), 1))
view = pd.DataFrame(
    {"Within-group sum of squares": loss}, index=range(1, 10)
)
view.index.name = "Number of offers"
view.columns.name = "Inertia in scaled space"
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
# Compare **Within-group sum of squares** at number of offers settings **1** and **9**. The displayed values are 324 and 42.8999.
#
# Compare the drop from two to three with the drop from three to four. Ask the team what the fourth message would say. Two managers can see different bends in a smooth curve. There is no automatic test that a particular number of natural customer types exists.
# ### Check the calculation
#
# Inspect the last two rows. These are selected by position. Check how the source table was ordered before treating them as the latest observations.

# %%
display(view.tail(2).round(3))

# ### Method notes
#
# **`diff`**  A first difference compares adjacent values in their current order. A sequence of differences therefore depends on sorting. A pandas result keeps the initial position with a missing value, while a NumPy difference normally shortens that axis.
# **Check yourself.** Why use several starts?
#
# **Reasoning.** K-means++ spreads initial centres and repeated starts reduce the risk of retaining a poor local solution.
# ## 07 · Separation versus repeatability
# For each shopper calculate average distance to others in the same group, a. Compare with the smallest average distance to another group, b. Silhouette is (b−a) divided by the larger distance. Near one means well separated. Near zero indicates a boundary. A negative value suggests a closer alternative. Separately, remove a fifth of customers and see whether the rebuilt map gives similar assignments.

# %%
sample = np.random.default_rng(10).choice(
    len(Z), int(0.8 * len(Z)), replace=False
)
view = pd.DataFrame(
    [
        [
            silhouette_score(Z, f.labels_),
            adjusted_rand_score(f.labels_, fit(Z[sample], k).predict(Z)),
        ]
        for k, f in enumerate(fits[1:], 2)
    ],
    index=range(2, 10),
    columns=["Silhouette", "Resample agreement"],
)
view.index.name = "Groups"
view.columns.name = "Index"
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
# At **6** on the groups axis, read **Silhouette** as 0.3838 and **Resample agreement** as 0.745.
#
# The measures ask different questions. A partition can be reproducible despite a fuzzy boundary. One resample is a demonstration. Repeat it and examine the smallest audience as well as the mean before committing staff.
# ### Check the calculation
#
# Read the simple column averages. Each plotted row receives equal weight regardless of how many observations it represents.

# %%
print(view.mean().round(4))

# ### Method notes
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`choice`**  Random draws come from a sequence or an integer range. A size tuple specifies the output shape. Replacement permits repeated positions, an essential feature in ordinary bootstrap resampling.
#
# **`silhouette_score`**  Supply the observations in the distance space being evaluated together with one assignment per observation. The result averages individual silhouette values. Large groups therefore have more influence. Inspect small groups separately before spending money on a dedicated campaign.
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
#
# **`enumerate`**  This iterator supplies a counter and an item on each pass. A chosen starting number affects the displayed counter, leaving the underlying sequence positions unchanged. Use it to attach line numbers to an exception report.
# **Check yourself.** Why omit one group?
#
# **Reasoning.** There is no other group against which to compare within-group distances.
# ## 08 · Cut a family tree
# Hierarchical clustering begins with individual customers and merges groups step by step. Single linkage measures the closest pair and can chain shoppers together. Complete linkage considers the most distant pair. Average linkage uses all cross-group distances. Ward chooses the smallest increase in within-group squared variation. The dendrogram records merge heights. A horizontal cut determines how many branches remain.

# %%
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster

link = linkage(Z[:24], method="ward")
fig, ax = plt.subplots(figsize=(9, 4))
dendrogram(
    link,
    labels=r.index[:24].astype(str),
    leaf_rotation=90,
    ax=ax,
    color_threshold=3,
)
ax.axhline(3, ls="--", color="black")
ax.set_ylabel("Ward merge height")
plt.show()
print(fcluster(link, 3, criterion="distance"))

# Use this 24-person demonstration to trace two customers upward until their branches meet. A long vertical gap offers room for different cuts without changing membership. Left-to-right leaf order is a drawing choice.
# ### Method notes
#
# **`astype`**  This conversion asks for a representation, not a cleaning strategy. A narrow integer type may discard fractional detail or overflow. Test both the range before conversion and a small round trip afterwards.
# **Check yourself.** Why avoid generalising from this picture?
#
# **Reasoning.** It uses the first 24 rows. A full portfolio can change the merge sequence.
# ## 09 · Allow an exception
# DBSCAN asks how crowded the neighbourhood around each shopper is. A core point has enough nearby observations within a radius, counting itself. Connected core regions grow into clusters. Border customers can attach without extending the dense chain. Remaining observations receive label −1. A premium shopper can be unusual without being an error.

# %%
from sklearn.cluster import DBSCAN


def density(e):
    lab = DBSCAN(eps=e, min_samples=6).fit_predict(Z)
    print(e, len(set(lab) - {-1}))
    return [sum(lab == -1), sum(lab != -1)]


eps = [0.2, 0.35, 0.5, 0.65, 0.8, 1]
view = pd.DataFrame(
    [density(e) for e in eps], index=eps, columns=["Unassigned", "Grouped"]
)
view.index.name = "Radius"
view.columns.name = "Customers"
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
# At **1.0** on the radius axis, read **Unassigned** as 13 and **Grouped** as 95.
#
# A larger radius can absorb exceptions and join formerly separate groups. Unlike K-means, density clustering need not assign everybody or demand a number of groups upfront. One global radius can struggle with differing densities.
# ### Check the calculation
#
# Locate the smallest plotted value in each column. If two rows tie the first one is returned.

# %%
print(view.idxmin())

# ### Method notes
#
# **`fit_predict`**  This learns a grouping and returns assignments for the very rows used to create it. The result has one group identifier per row. A label is an arbitrary name. Whether new observations can be assigned later without refitting depends on the clustering algorithm.
#
# **`idxmin`**  This returns the index label at the smallest observed value per column. Look back at the table to recover the value itself. When several settings perform almost equally, consider simplicity, sampling uncertainty and whether the improvement clears a business hurdle.
# **Check yourself.** Who should receive the default offer?
#
# **Reasoning.** Review unassigned customers separately. Do not turn the noise label into a low-value customer label.
# ## 10 · Let membership overlap
# A Gaussian mixture imagines several overlapping clouds. Each has a centre, spread, orientation and population share. Expectation assigns fractional responsibilities according to the current clouds. Maximisation updates their parameters using those weights. Repeat until improvement becomes small. Unlike a nearest-centre rule, the shape and prior share also affect membership.

# %%
from sklearn.mixture import GaussianMixture

mix = GaussianMixture(3, random_state=7, n_init=5).fit(Z)
prob = mix.predict_proba(Z)
pick = np.argsort(prob.max(1))[:6]
view = pd.DataFrame(prob[pick], index=r.index[pick], columns=["A", "B", "C"])
display(r.iloc[pick])
view.index.name = "Customer"
view.columns.name = "Component probability"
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
# At **1209** on the customer axis, read **A** as 0.7267 and **B** as 0.
#
# These are the least decisive memberships. Each row sums to one. A 55 percent membership weight is not a 55 percent chance of redemption. The first concerns the shape of a fitted distribution. The second needs outcomes from campaigns.
# ### Check the calculation
#
# Count rows and series before comparing the bars. A summary row may represent many transactions.

# %%
print(view.shape)

# ### Method notes
#
# **`predict_proba`**  One incoming row produces one row of class probabilities. Look up the ordering in classes_. The slice [:, 1] keeps the second column for every row. It represents the positive event here because the classes are ordered zero then one. A score needs calibration evidence before using it to provision rooms or staff.
#
# **`argsort`**  The result contains the original positions in sorted order. Use it as a shared ordering for measurements, labels and other aligned fields. This avoids losing the link between a high numerical value and its owner.
# **Check yourself.** What would you do with an ambiguous shopper?
#
# **Reasoning.** Use neutral messaging or a separate comparison between plausible offers, subject to contact permissions.
# ## 11 · Transfer to a shopping mall
# The mall records income in thousands and a spending score. These describe different behaviour from recency and invoices. Compare five compact groups against a density approach. Look for customers who change interpretation at the margins. Keep age and gender out of the fit. A descriptive map does not confer permission to target people using sensitive characteristics.

# %%
mall = load_table("mall")
U = StandardScaler().fit_transform(mall[["income", "score"]])
fig, axs = plt.subplots(
    1, 2, figsize=(9, 4), sharey=True, layout="constrained"
)
for ax, lab, title in zip(
    axs,
    [fit(U, 5).labels_, DBSCAN(eps=0.38, min_samples=6).fit_predict(U)],
    ["Five centres", "Dense regions"],
):
    ax.scatter(
        mall.income,
        mall.score,
        c=["#aaaaaa" if j < 0 else plt.cm.tab10(j % 10) for j in lab],
    )
    ax.set(title=title, xlabel="Annual income (thousands)")
axs[0].set_ylabel("Spending score")
plt.show()

# Colours are local to each panel. Grey means unassigned. In the linked retail lab rotate the three-dimensional plot. Two shoppers can overlap in a flat picture and differ on the third axis. Read the numeric group profiles before naming either segment.
# **Check yourself.** How would you test commercial value?
#
# **Reasoning.** Randomise an appropriate offer against ordinary service within each eligible group. Compare incremental margin net of offer cost and opt-outs.
# ## 12 · Compare the same observations
# Compare how tightly each fitted segmentation describes existing customers. Group assignments and centres are learned from these same rows, so the exercise examines in-sample representation.
#
# The unit on the report is **squared distance to a centre**. Call the current arrangement A and the proposed alternative B. Lower cost is better. To compare them fairly, retain both outcomes on the same row. An easy case should help both methods, and a difficult case should challenge both. Comparing A on an ordinary Monday and B during a disruption would mix a change of method with a change of workload.
#
# We will subtract B from A. A positive number means the proposed change saves something. A negative number means it makes this case worse. This convention is easy to reverse by accident, so check the first observation by hand before showing the result to a manager.

# %%
d = r.copy()
two = fit(Z, 2)
three = fit(Z, 3)
before_cost = np.asarray(two.transform(Z).min(1) ** 2, dtype=float)
after_cost = np.asarray(three.transform(Z).min(1) ** 2, dtype=float)
print(len(before_cost), len(after_cost))


# %%
paired = pd.DataFrame(
    {
        "A": before_cost,
        "B": after_cost,
        "group": np.asarray(np.where(d.orders >= 8, "8+ orders", "Below 8")),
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
# ## 13 · Look beyond the average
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

# More centres improve the best achievable total fit, yet an individual customer can be farther away after all the centres move. Do not confuse shorter distances with incremental campaign margin. Try covering the totals and reading only the three bars. What conclusion would you draw? Now recover the sizes of gains and losses. Explain why a majority vote over cases need not agree with the total saving.
# ## 14 · Who carries the downside?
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
ax.set_xlabel("Mean saving in squared distance to a centre")
plt.show()

# The weighted calculation should reproduce the overall mean. The equally weighted calculation describes a hypothetical mix where every group contributes equally. Neither automatically represents next month. Ask operations for a forecast of the incoming mix and test a proposal under both ordinary and difficult conditions.
# ## 15 · Could a few observations change the story?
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
# ## 16 · Programme a film festival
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
# At **Family** on the film axis, read **advance** as 29.7798 and **seats** as 81.2083.
#
# The category means conceal variation within a programme. A matinee with strong advance bookings may have more in common with a booked-out comedy than with another family screening. Consider whether the staff can implement a policy that cuts across film genres.
# ### Check the calculation
#
# Read the first series without the other columns. State what information is lost by showing just one measure.

# %%
print(view.iloc[:,0].round(3))

# **Check yourself.** Why exclude seats from the map?
#
# **Reasoning.** We want to choose a promotion before the screening. Final attendance is unavailable.
# ## 17 · Change the scale of the map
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
# Identify the tick labels used in this comparison. They describe the groups or settings, not necessarily a continuous timeline.

# %%
print(view.index.tolist())

# ### Method notes
#
# **`transform`**  Read this as applying a stored rule. A scaler returns rescaled measurements. A text vectorizer returns known-token columns. For a fitted K-means object the columns are distances to the learned centres. Consult the transformation being used before interpreting a number as an original business measurement.
#
# **`var`**  Variance collects squared departures from a centre. It grows with the square of a unit conversion. A minutes-to-seconds change multiplies the variance by 3,600 while multiplying standard deviation by 60.
# **Check yourself.** How would you test the weekend choice?
#
# **Reasoning.** Fit once with weekend, once without and compare which screenings change groups.
# ## 18 · Separate pictures from assignments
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
# **`PCA`**  n_components specifies how many new directions to keep. Fitting centres the measurements but does not automatically give each feature equal variance. components_ contains the directions. transform returns coordinates of examples along those directions. A new set of coordinates cannot be read as the original measurements.
# **Check yourself.** What if colourful regions overlap?
#
# **Reasoning.** The projection may hide separation. Inspect distances in the original standardised space and consider genuinely ambiguous cases.
# ## 19 · How much detail should survive?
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
# At **4** on the directions axis, read **Retention** as 1 and **Agreement** as 1.
#
# Evaluate silhouette back on the same original ruler in every trial. Computing it in a compressed space could reward an algorithm for erasing difficult differences. The same silhouette value can still hide a tiny expensive segment.
# ### Check the calculation
#
# Read the highest value in each series. Use the full table to find the observation behind it.

# %%
print(view.max().round(3))

# **Check yourself.** How should the editor use a two-axis printout?
#
# **Reasoning.** Present it as a simplified display and state how the actual assignments were made.
# ## 20 · Write a useful group description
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
# At **1** on the group axis, read **Lower quarter** as 8.5 and **Median** as 15.
#
# If two groups have similar ticket ranges but different days, staffing by volume alone may not need both descriptions. A marketing team scheduling weekend reminders might still value the distinction. Evaluate the segmentation against the action it serves.
# ### Check the calculation
#
# Locate the first observation by position. Check the units before interpreting its values.

# %%
print(view.iloc[0].round(4))

# ### Method notes
#
# **`quantile`**  The probability argument is a fraction between zero and one. With linear interpolation the result can lie between observations. Keep the chosen interpolation method consistent across groups and report how many measurements support the estimate.
#
# **`size`**  A grouped size counts records including those with missing measurements. A grouped column count can be smaller because it counts present values only. Exposing both helps a reviewer see the denominator behind an average.
# **Check yourself.** Why avoid calling a group premium merely because of price?
#
# **Reasoning.** Ticket price is a product setting. No individual willingness to pay has been measured.
# ## 21 · Place new shows without moving the map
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
# At **1** on the group axis, read **Earlier** as 1.4184 and **Later** as 1.4178.
#
# The 95th percentile is a classroom review trigger. It implies some familiar cases will be sent for review. Adjust the trigger to staff capacity and the cost of assigning the wrong creative. Check whether a particular film category is overrepresented.
# ### Check the calculation
#
# Inspect the range of the displayed values in each column. The minimum and maximum may belong to different rows.

# %%
display(view.agg(['min','max']).round(4))

# **Check yourself.** Why not fit a separate scaler on the new period?
#
# **Reasoning.** It would redefine the ruler and could hide genuine movement.
# ## 22 · Test a campaign proposal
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
# At **0** on the group axis, read **Before** as 0.3027 and **After** as 0.25.
#
# The group with the most spare seats may also be the least responsive. An offer could move existing buyers from full to discounted tickets. Compare incremental revenue net of discounts and marketing expense across randomly assigned eligible showings.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# **Check yourself.** How could nearby screenings interfere?
#
# **Reasoning.** Promotion can move customers between shows. Consider assigning entire programme weeks or separate venues to different treatments.
# ## 23 · Worked lab · K-means and RFM
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# **Data** · [Download the simulated retail ledger](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/retail.csv). The setup below recreates the data offline. To load the published version instead, replace the setup for this table with the following line after importing pandas.
#
# ```python
# ledger = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/retail.csv")
# ```
# ### Who gets the offer?
#
# **M09 · Machine learning · 90 min**
# A retailer has ₹50,000 and room for two campaigns. Would you send a discount to someone who already buys every week? First find customers with similar behaviour. Then decide whether an offer is worth testing.
#
# **You need** pandas grouping and a basic understanding of averages. You will turn invoices into features, check a clustering solution and propose a controlled test. The retail ledger is synthetic. We simulate shopping habits along a continuum without assigning segment labels.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M09.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m09)
# ### What counts as a useful customer segment?
#
# Suppose a retailer has enough staff to run only two campaigns. One customer bought a costly appliance once. Another buys modest baskets every fortnight. Their total spending can be identical. Would you send the same reminder to both? A segment groups people in a way that supports a different action, message or service. Choosing what similarity means is the analyst’s first decision.
#
# Classification learns a mapping to a recorded label such as “cancelled”. In this case no invoice says “loyal” or “at risk”. **Clustering** proposes groups from patterns in measurements. Any word like “loyal” is our interpretation, to be tested against later behaviour. A model can produce clusters even if spending varies smoothly with no natural dividing lines.
#
# ### Decide what one point means
#
# One invoice per point would group shopping occasions. One customer per point groups histories. We combine retained purchases over a fixed window ending on the same snapshot date for everyone. Recency counts days back to the latest purchase. Frequency counts distinct purchases. Monetary value adds net rupees.
#
# Consider a shopper with retained orders on days 100, 280 and 360 for ₹400, ₹500 and ₹600. At day 365 the point is (5, 3, 1500). A refunded order on day 364 must not make that customer look more recent under this definition. A newly acquired customer has had fewer chances to build frequency. Consider comparing customers of similar tenure before treating low frequency as disengagement.
#
# ### Geometry is a business choice
#
# Two customers differ by ten days, two orders and ₹100. In raw units their squared distance is 10² + 2² + 100² = 10,104. Spend contributes 10,000 by itself. Changing the currency unit to thousands would radically change the grouping even though behaviour is unchanged. In the lab we compress long tails using log(1+x), then express each transformed feature in standard deviations. Large spending differences still matter, but doubling a basket now matters more consistently across spending levels.
#
# If frequency and spend measure much the same behaviour, using both can give that behaviour extra influence. Refit with one omitted. If memberships change, ask whether the marketing decision also changes.
# ### How K-means builds a partition
#
# Choose k, the number of centres. K-means++ spreads initial centres by favouring points far from existing centres. Each customer joins the closest centre by squared Euclidean distance. Recalculate each centre as the coordinate-wise mean of its assigned points. Repeat assignment and update until movement is small or an iteration limit is reached. A centre represents a profile and need not be an actual customer.
#
# Why a mean? For customers at positions 1 and 5, placing the centre at 1 costs 0² + 4² = 16. At 3 it costs 2² + 2² = 8. At 4 it costs 3² + 1² = 10. The mean minimises this sum. That property applies independently to every coordinate.
#
# Each step can maintain or reduce the objective. It can still settle on a locally good arrangement that another start improves upon. The lab tries ten starts per fit and retains the lowest cost. Group letters have no inherent order. A refit may rename an otherwise identical group.
#
# ### Other ways to group the same customers
#
# | Approach | How it forms a group | When to investigate it |
# |---|---|---|
# | K-means | Nearest mean, one assignment per customer | Compact groups and fast assignment of new customers |
# | K-medoids | A real member represents each group | A team needs an actual example or distances other than ordinary squared distance |
# | Agglomerative hierarchy | Start with individual points and merge similar groups | A campaign needs broad audiences with smaller subgroups |
# | DBSCAN | Connect dense neighbourhoods and leave isolated points as noise | Unusual customers should remain unassigned or groups curve around one another |
# | Gaussian mixture | Estimate overlapping distributions and membership probabilities | Borderline cases need softer treatment than a hard boundary |
#
# In a hierarchy, **linkage** determines which groups merge. Single linkage uses the nearest pair and can connect distant groups through a chain. Complete linkage uses the farthest pair and discourages long groups. Ward linkage merges the pair with the smallest increase in within-group squared error. On a dendrogram, a horizontal cut determines the surviving branches. It provides multiple possible resolutions of the same hierarchy.
#
# DBSCAN asks whether enough observations lie within radius epsilon. A core point has at least the minimum count in its neighbourhood, including itself in scikit-learn. Border points lie near core points but lack enough neighbours of their own. Remaining observations are labelled −1. Too small a radius leaves many points isolated. Too large a radius joins groups. Different local densities can make one radius inadequate.
#
# A Gaussian mixture treats each group as a distribution with a centre and spread. It alternates estimating how much each group explains a point and updating the groups using those weights. A customer with membership probabilities 0.52 and 0.48 is an ambiguous case. Neither probability estimates response to an offer.
# ### 01 / Reconstruct the year
#
# The shop records one row per invoice. Returns are full refunds. Day 0 is 1 January 2025. The snapshot is midnight on day 365. Never use a later transaction to define a customer today.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
from threadpoolctl import threadpool_limits

rng = np.random.default_rng(42)
rows = []
for customer in range(1001, 1241):
    visits = 1 + rng.poisson(rng.lognormal(1.5, .85))
    basket = rng.lognormal(6.8, .65)
    for day in rng.integers(0, 365, visits):
        amount = round(basket * rng.uniform(.5, 1.5))
        rows.append((customer, len(rows)+1, day, amount, rng.random() < .07))
ledger = pd.DataFrame(rows, columns=["id", "invoice", "day", "inr", "returned"])
print(ledger.head().to_string(index=False))
print("Invoices", len(ledger), "Refunds", ledger.returned.sum())

# The seed recreates this exercise. Each customer has a different typical basket and visit rate. A purchase on day 364 is one day old. A returned invoice contributes zero net spend here. Partial refunds would need line-level adjustments.
#
# ### 02 / Turn transactions into customers
#
# **R**ecency is days since the last retained purchase. Lower means more recent. **F**requency counts distinct retained invoices. **M**onetary value is net spend in rupees. Customers with only refunds fall outside this analysis.

# %%
kept = ledger.loc[~ledger.returned].copy()
rfm = kept.groupby("id").agg(days=("day", lambda x: 365-x.max()),
                             orders=("invoice", "nunique"), spend=("inr", "sum"))
assert rfm.spend.sum() == kept.inr.sum()
print(rfm.head())
print("Eligible", len(rfm), "Excluded", 240-len(rfm))
print(rfm.quantile([0, .5, 1]))

# **Audit** · Filter the ledger for the first eligible ID. Recalculate its three numbers by hand. One row in the next chart represents one customer, regardless of how many times they bought.
#
# ### 03 / Become the algorithm
#
# Imagine customers at 1, 3, 8 and 12 days with starting centres at 1 and 8. Assign each to the nearer centre. The means move to 2 and 10. Repeat until assignments stop changing. K-means does this across several dimensions, minimising the sum of squared distances to the assigned centres.

# %%
fig, axes = plt.subplots(2, 1, figsize=(9, 3), sharex=True)
for ax, centres, label in zip(axes, [[1,8],[2,10]], ["Start", "Update"]):
    ax.scatter([1,3,8,12], [0]*4, c=["#0072B2"]*2+["#D55E00"]*2, s=100)
    ax.scatter(centres, [.45]*2, marker="X", s=140, color="#171917")
    ax.set(ylim=(-.35,.85), yticks=[], ylabel=label, xticks=range(1,13))
    ax.spines[["left","top","right"]].set_visible(False)
axes[0].set_title("Crosses move to the mean of each group")
axes[1].set_xlabel("Days since purchase")
plt.tight_layout()
plt.show()

# A ₹1,000 difference would overwhelm a difference of ten orders in raw Euclidean distance. We compress long tails with log(1 + x), then subtract the column mean and divide by its standard deviation. A one-unit change now means one standard deviation in the transformed feature. Frequency and spend may still double-count similar behaviour.
#
# ### 04 / How many segments?
#
# Silhouette compares closeness to your own group with closeness to the nearest alternative. Near 1 suggests separation, near 0 suggests overlap. Adjusted Rand index (ARI) compares two assignments while ignoring label names. A score of 1 means identical grouping. We refit on smaller samples and compare assignments across the same customers.

# %%
X = StandardScaler().fit_transform(np.log1p(rfm))
def fit_groups(x, k, seed=7):
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)

models, checks = {}, []
for k in range(2, 7):
    models[k] = fit_groups(X, k)
    labels = models[k].labels_
    stability = []
    for seed in range(8):
        sample = np.random.default_rng(seed).choice(len(X), int(.8*len(X)), replace=False)
        other = fit_groups(X[sample], k, seed).predict(X)
        stability.append(adjusted_rand_score(labels, other))
    checks.append([k, silhouette_score(X, labels), np.mean(stability), np.bincount(labels).min()])
print(pd.DataFrame(checks, columns=["k","silhouette","mean_ARI","smallest"]).round(3).to_string(index=False))

# ### The elbow method on our 236 customers
#
# For each customer, measure the distance to the assigned centre, square that distance and add across customers. This total is **within-cluster sum of squares**, also called WCSS or inertia. A lower value means the points sit closer to their centres in the transformed space. If every shopper had a private centre the total would be zero. That would be useless for a marketing team.
#
# Keep the data and scaling fixed. Fit a range of k values and inspect the drop in inertia when one centre is added. If the curve goes from steep to shallow, the change of slope is the elbow. It marks diminishing returns rather than an automatic answer. For example, 500 → 280 → 210 → 195 saves 220, then 70, then 15. A retailer might investigate two and three groups. There may be several bends or none.
#
# **Predict before running.** Will the number of campaigns always equal k? A campaign might target multiple groups. Some groups should receive no offer.

# %%
ks = np.arange(1,10)
inertia = np.array([fit_groups(X,int(j)).inertia_ for j in ks])
saved = -np.diff(inertia)
print(pd.DataFrame({"groups":ks,"WCSS":inertia,
                    "drop_from_previous":np.r_[np.nan,saved]}).round(1).to_string(index=False))
fig,ax = plt.subplots(1,2,figsize=(10,3.8))
ax[0].plot(ks,inertia,"o-",color="#39499b",lw=2)
ax[0].set(xlabel="Number of groups",ylabel="Within-group sum of squares",xticks=ks,title="Fit improves as groups split")
ax[1].bar(ks[1:],saved,color="#006b62")
ax[1].set(xlabel="New total groups",ylabel="Reduction in WCSS",xticks=ks[1:],title="What does one more group buy?")
plt.tight_layout()
plt.show()

# Read the second panel at four to find the improvement over three. The first split removes much more variation than later ones. Check whether a small extra improvement pays for a new audience, message and operating process.
#
# ### How to tell whether a point belongs
#
# Let a be the average distance to the other members of a customer’s own group. Let b be the smallest average distance to members of another group. The silhouette is (b − a) divided by the larger of a and b. With a = 2 and b = 5 the result is 0.6. With a = 5 and b = 2 it is −0.6. That customer is closer on average to another group. A score near zero warns of a boundary. Never interpret 0.6 as 60% probability of membership.
#
# Inertia asks how compact the groups are. Silhouette also asks how far apart they are. Stability asks whether you get similar memberships after changing the sample. The checks above keep the feature scaling fixed, so they test refitting the groups under resampling, not the entire data-preparation pipeline.
#
# ### Compare four ways of reading the same space
#
# All algorithms below see the same three transformed RFM columns. The plots show just two. The chart for the mixture uses its most probable component. DBSCAN can return a single group or noise depending on the radius. Cluster labels and colours are local to each panel.

# %%
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
mixture = GaussianMixture(3,random_state=7,n_init=5).fit(X)
variants = {"K-means":models[3].labels_,
            "Ward hierarchy":AgglomerativeClustering(n_clusters=3).fit_predict(X),
            "Density":DBSCAN(eps=.55,min_samples=6).fit_predict(X),
            "Mixture":mixture.predict(X)}
fig, axes = plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
for ax,(name,lab) in zip(axes.flat,variants.items()):
    print(name,dict(zip(*[a.tolist() for a in np.unique(lab,return_counts=True)])))
    for j in np.unique(lab):
        mask = lab==j
        ax.scatter(X[mask,0],X[mask,1],s=18,alpha=.75,
                   marker="x" if j==-1 else "os^DP"[j%5],
                   color="grey" if j==-1 else ["#0072B2","#D55E00","#006B62","#8055A4"][j%4])
    ax.set_title(name)
fig.supxlabel("Recency after log and scaling")
fig.supylabel("Frequency after log and scaling")
plt.tight_layout()
plt.show()
membership = mixture.predict_proba(X)
uncertain = membership.max(axis=1).argmin()
print("Most ambiguous ID",rfm.index[uncertain],"membership shares",membership[uncertain].round(3))

# **Audit the result.** A grey cross marks a point the density rule left outside its clusters. It may represent an excellent customer. Change epsilon from 0.55 to 0.35 and 0.85 and recount the unassigned records. Compare the least certain mixture member with its hard K-means label. A small probability gap is a reason to test softer messaging.
#
# **Pitch challenge.** Choose the smallest grouping for which you can describe genuinely different actions. Name the group you would leave alone. Give evidence from the elbow, silhouette, resampling and original-unit medians. Explain how you would recognise incremental contribution after a campaign.
#
# [Further reading on clustering families and evaluation](https://scikit-learn.org/stable/modules/clustering.html)
# Two clusters lead on both average measures. Four is a stronger candidate than three on both measures in this run. Keep a simpler grouping if additional splits are unstable or call for identical actions. Eight resamples give a classroom diagnostic. They do not establish that natural customer types exist.
#
# ### 05 / Inspect a candidate
#
# Start with three groups to explore three possible policies, including doing nothing. Try 2 through 6 and rerun from here. Letters are arbitrary and may change meaning after a refit. Profile medians describe real business units, whereas centres live in transformed space.

# %%
k = 3
groups = rfm.copy()
groups["segment"] = [chr(65+i) for i in models[k].labels_]
profile = groups.groupby("segment").agg(n=("days","size"), days=("days","median"),
                                         orders=("orders","median"), INR=("spend","median"))
profile["share_pct"] = (100*profile.n/len(groups)).round(1)
print(profile)
raw = fit_groups(rfm, k)
print("Agreement with raw units (ARI)", round(adjusted_rand_score(raw.labels_, models[k].labels_), 2))

# In this run B has a median of 14 orders and only eight days since purchase. C has two orders and 138 days. The raw-unit fit agrees weakly with our scaled grouping (ARI 0.14). Read across one row. Which behaviour would you try to change? A high spend figure can reflect many small purchases or a few expensive ones.

# %%
palette = ["#0072B2","#D55E00","#006B62","#8055A4","#A56A00","#528AAD"]
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (a,b) in zip(axes, [("days","orders"),("orders","spend"),("days","spend")]):
    for j,(name,g) in enumerate(groups.groupby("segment")):
        ax.scatter(g[a],g[b],s=23,alpha=.75,label=name,color=palette[j],marker="os^DPX"[j])
    ax.set(xlabel=a, ylabel="spend (INR)" if b=="spend" else b)
axes[0].legend(title="Segment")
fig.suptitle("Three views of the same customers", weight="bold")
plt.tight_layout()
plt.show()

# ### 06 / Rotate the evidence
#
# Run the next cell and set `interactive = True` to rotate and zoom in a live notebook or browser. The offline student reader also includes the live map. Click a legend entry to hide a group. Find a pair that looks close in two dimensions and check the third. The axes show raw values, so apparent gaps can differ from fitted distances.

# %%
import plotly.express as px
chart = px.scatter_3d(groups.reset_index().sort_values("segment"), x="days", y="orders", z="spend",
                      color="segment", symbol="segment", hover_name="id",
                      labels={"days":"Days since purchase","orders":"Orders","spend":"Spend (INR)"},
                      color_discrete_sequence=palette)
chart.update_traces(marker_size=4)
interactive = False
if interactive:
    chart.show()
else:
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    for j,(name,g) in enumerate(groups.groupby("segment")):
        ax.scatter(g.days,g.orders,g.spend,label=name,color=palette[j],marker="os^DPX"[j])
    ax.set(xlabel="Days",ylabel="Orders",zlabel="INR",title="Customer behaviour in three dimensions")
    ax.legend()
    plt.show()
    plt.close(fig)

# ### 07 / Spend the budget
#
# **Teams of three · 20 min.** The analyst names groups from their medians. The marketer chooses up to two audiences. The finance lead challenges the cost. For a worked example, reserve ₹300 per customer in the group with the longest median absence. Randomly hold out half for comparison.

# %%
target = profile.days.idxmax()
eligible = groups.loc[groups.segment == target]
treated = eligible.sample(frac=.5, random_state=13)
print("Segment", target, "Offer", len(treated), "Holdout", len(eligible)-len(treated))
print("Maximum cost (INR)", 300*len(treated))

# A lapsed customer might return without an offer. Measure 30-day contribution after campaign costs per assigned customer, including non-buyers. Compare the offer and holdout means within each segment. This ledger cannot supply a treatment effect.
#
# **Twist** · Your budget falls to ₹30,000. Compare your policy with targeting anyone absent for 90 days. If both fit, explain what additional evidence would justify spending more.
#
# **Submit** a labelled map, a profile table and a 90-second pitch. Include a stability check, budget calculation, excluded audience and a measurable test. **Exit** · What evidence would make you abandon clustering altogether?
# ### Method notes
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
# ## 24 · Compare methods · Principal component analysis
# What might be lost when you compress a high-dimensional customer portrait into two dimensions?
#
# Use this companion case from M10 to compare assumptions. Identify one idea that transfers to the opening decision and one that would give a misleading answer. The exercise uses its own sample and operating assumptions.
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
# **`corr`**  Pairwise correlation can use different subsets when some fields have missing values. Inspect paired counts before comparing coefficients. A mechanically derived variable can appear strongly associated with its inputs without offering new evidence.
#
# **`argmax`**  An index of a maximum is useful for locating the associated observation. If several positions share that value, the first can be returned. On a multidimensional array a flattened position needs conversion back to coordinates.
# ## 25 · Independent management brief
# Propose two campaigns and a no-contact option. Pick a boundary customer and show how the decision changes with an alternative number of centres. Specify how to handle customers who only return items.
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
# Choose an action based on interpretable group medians and minimum viable size. Route uncertain memberships to neutral communication. Separate return-only accounts for service review. Hold out eligible customers within each group and compare incremental contribution after discounts and contact costs.
#
# **Return to your first call.** A map describes past shopping behaviour. Campaign profitability depends on a comparison with customers who would have purchased anyway. Explain whether your recommendation changed and name the specific result that influenced it.
# ## 26 · Method index
# |Method|First note|
# |---|---|
# |`adjusted_rand_score`|Section 05|
# |`agg`|Section 03|
# |`append`|Section 04|
# |`arange`|Section 23|
# |`argmax`|Section 24|
# |`argsort`|Section 10|
# |`array`|Section 04|
# |`astype`|Section 08|
# |`choice`|Section 07|
# |`corr`|Section 24|
# |`cut`|Section 03|
# |`default_rng`|Section 07|
# |`diff`|Section 06|
# |`dropna`|Section 03|
# |`enumerate`|Section 07|
# |`fit`|Section 05|
# |`fit_predict`|Section 09|
# |`fit_transform`|Section 05|
# |`groupby`|Section 03|
# |`idxmax`|Section 05|
# |`idxmin`|Section 09|
# |`KMeans`|Section 05|
# |`log1p`|Section 05|
# |`mean`|Section 04|
# |`median`|Section 03|
# |`nunique`|Section 03|
# |`PCA`|Section 18|
# |`predict`|Section 07|
# |`predict_proba`|Section 10|
# |`quantile`|Section 20|
# |`silhouette_score`|Section 07|
# |`size`|Section 20|
# |`StandardScaler`|Section 05|
# |`transform`|Section 17|
# |`var`|Section 17|
