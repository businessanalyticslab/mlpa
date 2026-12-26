# Python cell script · M06 · Nearest neighbours
# https://businessanalyticslab.github.io/mlpa/guides/M06.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M06.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m06-nearest-neighbours/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m06-nearest-neighbours/practice.ipynb)
# # M06 · Nearest neighbours
#
# ### Who counts as a neighbour?
#
# A guest books 30 days ahead for four nights. Guest A booked 31 days ahead for eight nights. Guest B booked 40 days ahead for four. Which is closer?

# %%
from math import hypot

for days in [1, 10]:
    print(days, "A", round(hypot(1 / days, 4), 2), "B", hypot(10 / days, 0))

# With equal numerical units A is closer. Giving ten days the weight of one night puts B closer. A rule about units can change the example a manager uses to justify a decision.
#
# **Check yourself.** Why decide how to scale before checking the final outcomes?
#
# **Reasoning.** A ruler chosen to flatter the test set makes that test optimistic. Choose on training and validation data.
# ![How much does a day count? Raw units — Guest A wins. 10 to 1 — Guest B wins.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/M06.png)
# ### The business decision
#
# A guest says that another traveller with a similar booking received a different reminder. Pull the comparison records and explain the result before offering a defence of the algorithm.
#
# |Question|What matters in this case|
# |---|---|
# |What is one observation?|One hotel reservation|
# |What are we trying to learn?|Cancellation|
# |Which evidence is unavailable at decision time?|Future changes to the stay|
# |What can the team do?|Find comparable guests|
#
# The definition of similar is part of the policy. Changing the unit can change the neighbours.
#
# Predict an outcome before running the case. Compare it with the evidence and give one reason you might change your mind. The final brief asks you to defend your choice.
# ### Try this in class
#
# Let classmates stand on a grid of advance days and nights. Give each a folded historical outcome. Place a new request among them and ask the nearest three people to vote. Stretch only the nights axis and repeat without changing any booking.
#
# **Check yourself.** What did the group discover?
#
# **Reasoning.** A new result can come entirely from the ruler. When two people are equally distant, decide whether both should speak or whether the team needs a tie breaker. Describe what each square is meant to represent before declaring either map fairer.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M06.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m06)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Try the final task before opening the worked answers or comparing your approach with a partner.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m06-nearest-neighbours/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m06-nearest-neighbours/lesson.py)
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
# Check for incomplete rows and apparent duplicates. Before changing anything, ask what makes two observations distinct. A repeated feature pattern may describe two different customers. A missing value may be a measurement problem. Inspect a few examples and document why you keep or exclude them.

# %%
print("Incomplete rows", df.isna().any(axis=1).sum())
print("Exact repeats", df.duplicated().sum())
display(df.iloc[:, :7].describe(include="all").T.round(2))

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
# Use the same rows for both methods. Subtract the new cost from the original cost. A positive saving favours the new method. A negative value means that case became worse.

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

# An unchanged accuracy can conceal different guests receiving the wrong label. Investigate examples where a new neighbour changes the vote, especially if errors are concentrated in one payment group.
# ## 10 · Worked lab · Nearest neighbours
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

# ### Vote by distance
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
# ### Plot the regions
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

# ### Inspect an individual vote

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
# ## 11 · Independent management brief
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
# **Compare with another method.** Could a few written rules replace a list of neighbours? Explore [Decision trees and overfitting](https://businessanalyticslab.github.io/mlpa/guides/M07.html).
# ## 12 · Method index
#
# |Method|First use|
# |---|---|
# |`append`|Section 08|
# |`arange`|Section 08|
# |`argsort`|Section 03|
# |`array`|Section 03|
# |`astype`|Section 09|
# |`bar`|Section 04|
# |`bar_label`|Section 09|
# |`barh`|Section 09|
# |`binomial`|Section 10|
# |`DataFrame`|Section 04|
# |`default_rng`|Section 08|
# |`describe`|Section 02|
# |`duplicated`|Section 02|
# |`fit`|Section 05|
# |`isna`|Section 02|
# |`KNeighborsClassifier`|Section 06|
# |`legend`|Section 03|
# |`make_pipeline`|Section 10|
# |`mean`|Section 09|
# |`median`|Section 08|
# |`plot`|Section 06|
# |`predict`|Section 08|
# |`predict_proba`|Section 06|
# |`ravel`|Section 10|
# |`read_csv`|Section 01|
# |`reindex`|Section 09|
# |`reshape`|Section 10|
# |`scatter`|Section 03|
# |`score`|Section 07|
# |`sort`|Section 08|
# |`sqrt`|Section 04|
# |`StandardScaler`|Section 05|
# |`subplots`|Section 03|
# |`transform`|Section 05|
# |`value_counts`|Section 09|
