# Python cell script · M15 · Capstone and peer audit
# https://businessanalyticslab.github.io/mlpa/guides/M15.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M15.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m15-capstone-and-peer-audit/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m15-capstone-and-peer-audit/practice.ipynb)
# # M15 · Capstone and peer audit
#
# Two consulting teams have exactly the same bookings. One recommends fifty calls. The other recommends stopping the campaign. Your job is to find which assumption, row or rule explains the disagreement.
#
# ### What you will decide
#
# A reproducible calculation can still answer the wrong question. Separate predictive evidence, assumed value and measured intervention effect.
#
# |Question|Case definition|
# |---|---|
# |What does one observation represent?|One eligible booking|
# |What do we want to learn?|Historical cancellation|
# |What information must stay outside the inputs?|Whether a future call changes behaviour|
# |What happens after scoring?|Recommend a limited pilot or pause|
#
# **Make a first call.** Write the action you would authorise today and one piece of evidence that could change it. Keep the note until the final briefing. If you work in a team, ask one person to represent the customer, another to defend the budget and a third to check how the evidence was collected.
#
# ### Choose a path
#
# |Session|Activity|Your output|
# |---|---|---|
# |1 · See the model|Explore the first 6 visual explanations|A sketch and a prediction in your own words|
# |2 · Change the setting|Move the method into the cinema case|A decision with a numerical comparison|
# |3 · Check the reasoning|Run the worked lab and compare with M08|A reproducible test and a limitation|
# |4 · Defend the decision|Complete the independent brief and practice file|A short recommendation for management|
#
# Start with the pictures. Move the controls in the [interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M15.html), inspect a surprising result and try the question before opening its answer. In Colab run the cells from the beginning. Each case starts a fresh analysis and can reuse names from the previous one. In Spyder use the cell markers in the [Python file](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m15-capstone-and-peer-audit/lesson.py). The saved tables are a reference for checking your own run. Randomised fits, runtime measurements and small numerical details can vary across installations.
#
# [Open the classroom simulation and quiz](https://businessanalyticslab.github.io/mlpa/#M15/lab)
# ### A procurement hearing
#
# Give the operations team a budget for fifty calls at ₹18 each. Tell finance that each saved stay contributes ₹900. Reveal that fifteen selected guests would have cancelled without contact. Ask both teams to specify the minimum rescue effect they need before buying a new model.
#
# **Check yourself.** What should we notice?
#
# **Reasoning.** The calls cost ₹900. One saved stay covers that cost. Across comparable groups the required rescue fraction is one fifteenth, roughly 6.7 percent of otherwise cancelling guests. The true counterfactual is rarely printed on a booking. A prospective trial must supply the missing evidence.
#
# [Watch the narrated walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M15.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m15)
# ## 01 · Open the case file
# Our working file is [bookings.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv). One row represents **one eligible booking**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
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

# **Review decision.** Reserve whether a future call changes behaviour for the appropriate later audit. Name a field that would become unreliable if the source software changed. Who should be notified before the next prediction?
# ## 03 · Agree the decision before the contest
# The hotel can contact at most fifty guests per two hundred arrivals. Revenue management wants fewer empty rooms. Guest services wants fewer unwanted calls. Agree what counts as a successful rescue and who may be contacted. Use the first six hundred bookings for fitting, the next two hundred for choosing policy and the remainder once for audit. Practising on the same course file means this is a rehearsal for independent evidence.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

X = df[["lead", "prepaid", "nights"]]
y = df.cancelled
models = {
    "Logistic": LogisticRegression(max_iter=1000),
    "Tree": DecisionTreeClassifier(
        max_depth=3, min_samples_leaf=25, random_state=6
    ),
    "Forest": RandomForestClassifier(
        n_estimators=80, min_samples_leaf=15, random_state=6
    ),
}
for model in models.values():
    model.fit(X[:600], y[:600])
view = pd.DataFrame(
    {
        "Cancelled": [
            y[i:j].mean() for i, j in [(0, 600), (600, 800), (800, 1000)]
        ]
    },
    index=["Fit", "Select", "Audit"],
)
print(view.index)
view.index.name = "Partition"
view.columns.name = "Share cancelled"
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
# Compare **Cancelled** at partition settings **Audit** and **Fit**. The displayed values are 0.33 and 0.32.
#
# A partition summary can document case mix. In a formal blind assessment an independent auditor should withhold the last label summary until the decision is frozen. The action should never depend on fields unavailable at the time of contact.
# ### Check the calculation
#
# Locate the first observation by position. Check the units before interpreting its values.

# %%
print(view.iloc[0].round(4))

# ### Method notes
#
# **`LogisticRegression`**  The word regression refers to fitting the underlying score. The estimator produces class probabilities and class decisions. Its default regularisation discourages very large coefficients. C controls the inverse strength of that penalty. max_iter is a limit for the numerical solver. Increasing it can help convergence but does not add new evidence.
#
# **`DecisionTreeClassifier`**  At each node candidate splits compete to reduce label impurity. max_depth limits how long the longest interview may become. min_samples_leaf protects against conclusions supported by too few training examples. A leaf frequency is a coarse probability and can be unstable near a boundary. Inspect a few complete paths.
#
# **`RandomForestClassifier`**  n_estimators counts decision trees. With the usual bootstrap setting, a tree sees a sample drawn with replacement. Candidate predictors are also sampled during splitting. The forest averages tree-level class probabilities. Increasing the count can stabilise this average while increasing memory and time per request.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
# **Check yourself.** Which additional constraint is absent from this file?
#
# **Reasoning.** Consent and contact preferences. These must be verified before a real outreach programme.
# ## 04 · Hold a fair tournament
# Evaluate all candidates against the same guests. A stable sort uses the original row position when scores tie. Measure cumulative historical cancellations in the first ten through fifty places. The ordering matters more than the number of correct rejections when a fixed team can make only a few calls.

# %%
scores = {n: m.predict_proba(X[600:800])[:, 1] for n, m in models.items()}
actual = y[600:800].values
caps = np.arange(0, 51, 10)


def select(p, n):
    return np.argsort(-p, kind="stable")[:n]


def hits(p, t, n):
    return int(t[select(p, n)].sum())


view = pd.DataFrame(
    {name: [hits(p, actual, c) for c in caps] for name, p in scores.items()},
    index=caps,
)
coverage = view.copy()
view.index.name = "Eligible contacts"
view.columns.name = "Cancellations in queue"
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
# At **50** on the eligible contacts axis, read **Logistic** as 28 and **Tree** as 27.
#
# Read the slope between successive capacity levels. If two policies cover the same count they may still select different people. Compare membership and document the tie rule for a second team.
# ### Check the calculation
#
# Inspect the range of the displayed values in each column. The minimum and maximum may belong to different rows.

# %%
display(view.agg(['min','max']).round(4))

# ### Method notes
#
# **`predict_proba`**  One incoming row produces one row of class probabilities. Look up the ordering in classes_. The slice [:, 1] keeps the second column for every row. It represents the positive event here because the classes are ordered zero then one. A score needs calibration evidence before using it to provision rooms or staff.
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`argsort`**  The result contains the original positions in sorted order. Use it as a shared ordering for measurements, labels and other aligned fields. This avoids losing the link between a high numerical value and its owner.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** Could a tree have many ties?
#
# **Reasoning.** Yes. Every guest reaching one leaf receives the same probability.
# ## 05 · Negotiate a break-even effect
# Assume ₹900 of contribution from a rescued stay, ₹18 cost per attempted contact and a hypothetical 12 percent rescue rate among historical cancellations. Multiply covered cancellations by the assumed expected value and subtract total contact cost. Include zero calls as a genuine choice. State how these quantities would be measured.

# %%
margin = 900
cost = 18
effect = 0.12
view = coverage.mul(margin * effect).sub(caps * cost, axis=0)
n, name = view.stack().idxmax()
print("Freeze", name, n)
winner = models[name]
view.index.name = "Calls"
view.columns.name = "Scenario contribution (INR)"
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
# At **50** on the calls axis, read **Logistic** as 2,124 and **Tree** as 2,016.
#
# The highest validation value is conditional on an invented intervention effect. Model selection introduces optimism. Freeze the rule before opening the audit labels. If several choices are effectively tied, discuss explainability and lower contact volume.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# ### Method notes
#
# **`stack`**  NumPy stacking creates a new axis and requires matching input shapes. Pandas stacking instead moves a column level to the index. Inspect the shape and labels after the operation to see what has become a row.
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** Why keep zero calls?
#
# **Reasoning.** At a low enough effect a busy intervention destroys value. Doing nothing is an available policy.
# ## 06 · Open the audit envelope
# Now apply the selected estimator and contact limit exactly once. Make no changes in response to disappointing outcomes. Compare expected contribution over a range of rescue assumptions. Keep the model and chosen people fixed. This is sensitivity analysis rather than another search over policies.

# %%
final = winner.predict_proba(X[800:])[:, 1]
target = y[800:].values
h = hits(final, target, n)
effects = np.arange(0, 0.26, 0.05).round(2)
view = pd.DataFrame(
    {"Selected policy": h * margin * effects - n * cost, "No calls": 0},
    index=effects,
)
print(
    "Selected",
    n,
    "Covered",
    h,
    "Required rescue",
    n * cost / (margin * h) if h else "No positive return",
)
view.index.name = "Rescue assumption"
view.columns.name = "Net INR"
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
# At **0.0** on the rescue assumption axis, read **Selected policy** as -900 and **No calls** as 0.
#
# The slope depends on historical cancellations among the selected guests. The intercept is the cost even if nobody responds. An attractive scenario is a reason to test a policy, not a booking of realised revenue.
# ### Check the calculation
#
# Inspect the last two rows. These are selected by position. Check how the source table was ordered before treating them as the latest observations.

# %%
display(view.tail(2).round(3))

# **Check yourself.** What if the audit fails the agreed hurdle?
#
# **Reasoning.** Report failure. Any revision becomes a new proposal requiring another independent audit.
# ## 07 · Run a controlled pilot
# Among eligible guests assign outreach or normal service at random. Compare all guests as assigned, including unanswered calls. Otherwise a willingness to pick up the phone can distort the result. Repeat a simulated trial under two assumed effects to see the variability a small team may face. These draws are synthetic planning examples.

# %%
rng = np.random.default_rng(19)


def experiment(size, effect):
    control = rng.binomial(size, 0.4, 1000) / size
    called = rng.binomial(size, 0.4 - effect, 1000) / size
    return np.quantile(100 * (control - called), [0.1, 0.5, 0.9])


sizes = [25, 50, 100, 250, 500, 1000]
view = pd.DataFrame(
    [experiment(i, 0.04) for i in sizes],
    index=sizes,
    columns=["10th percentile", "Median", "90th percentile"],
)
print("No effect at 50", experiment(50, 0))
view.index.name = "Guests per arm"
view.columns.name = "Reduction in percentage points"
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
# At **250** on the guests per arm axis, read **10th percentile** as -1.64 and **Median** as 4.
#
# The simulated improvement is four percentage points from a starting cancellation rate of forty percent. A negative observed difference can occur even when the intervention helps on average. Plan sample size with an analyst and specify an acceptable effect before launch.
# ### Check the calculation
#
# Read the simple column averages. Each plotted row receives equal weight regardless of how many observations it represents.

# %%
print(view.mean().round(4))

# ### Method notes
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`quantile`**  The probability argument is a fraction between zero and one. With linear interpolation the result can lie between observations. Keep the chosen interpolation method consistent across groups and report how many measurements support the estimate.
# **Check yourself.** Why report an absolute difference?
#
# **Reasoning.** It translates directly to stays per hundred eligible guests. A relative reduction needs a baseline.
# ## 08 · Make another team reproduce it
# Hand over the input fields, split positions, training settings, tie rule, capacity, assumptions and anonymised selection list. A second team should rebuild the scores and explain disagreements before comparing slides. Test the implementation on a reordered file. Large tied groups can make an otherwise correct policy sensitive to row order.

# %%
chosen = set(select(final, n))
counts = []
for seed in range(8):
    order = np.random.default_rng(seed).permutation(len(final))
    again = set(order[select(final[order], n)])
    counts.append([len(chosen & again), len(again - chosen)])
view = pd.DataFrame(counts, columns=["Common", "Replaced"])
assert len(chosen) == n <= 50
print(sorted(chosen)[:8])
view.index.name = "Shuffle seed"
view.columns.name = "Selected bookings"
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
# At **0** on the shuffle seed axis, read **Common** as 50 and **Replaced** as 0.
#
# If the count changes, define a reproducible tie breaker with a legitimate purpose. If it stays fixed, test a deliberately tied example. A model audit must also check that identifiers refer to the intended guests after a merge.
# ### Check the calculation
#
# Look at the last row in isolation and reconstruct its position on the chart.

# %%
print(view.iloc[-1].round(4))

# ### Method notes
#
# **`permutation`**  A shuffled copy retains the original values and their frequencies. Reallocating them to groups destroys the original association. This makes a useful null comparison only when the labels can be exchanged under the proposed explanation.
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.
# **Check yourself.** What is the deliverable?
#
# **Reasoning.** One recommendation, one visual, the tested code, a reconciliation table and an explicit reason to pause or reverse rollout.
# ## 09 · Compare the same observations
# Compare the frozen outreach policy against no calls. Use ₹18 per call, ₹900 contribution and a hypothetical 12 percent rescue rate among otherwise cancelling guests. Negative cost represents expected benefit.
#
# The unit on the report is **assumed net cost in rupees**. Call the current arrangement A and the proposed alternative B. Lower cost is better. To compare them fairly, retain both outcomes on the same row. An easy case should help both methods, and a difficult case should challenge both. Comparing A on an ordinary Monday and B during a disruption would mix a change of method with a change of workload.
#
# We will subtract B from A. A positive number means the proposed change saves something. A negative number means it makes this case worse. This convention is easy to reverse by accident, so check the first observation by hand before showing the result to a manager.

# %%
d = df.iloc[800:]
flag = np.zeros(len(d), bool)
flag[select(final, n)] = True
before_cost = np.asarray(np.zeros(len(d)), dtype=float)
after_cost = np.asarray(flag * (18 - 900 * 0.12 * target), dtype=float)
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

# The calculation assumes the same rescue rate for every selected cancellation. Sampling variation cannot validate that causal assumption. Investigate the response in a randomised test before committing staff. Try covering the totals and reading only the three bars. What conclusion would you draw? Now recover the sizes of gains and losses. Explain why a majority vote over cases need not agree with the total saving.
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
ax.set_xlabel("Mean saving in assumed net cost in rupees")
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
# Freeze a staffing rule and defend it to a panel. A commercial lead may challenge the assumed cost of missing a busy screening. An operations lead will challenge capacity. The venue runs one screening of each of three film categories every day. Each auditorium has 160 seats. The manager must plan before the doors open. Advance reservations, posted ticket price, a pre-show rating and weekend status are available. Final occupancy is the answer. The busy flag is calculated from that answer at 110 seats. Both would leak the future if used as predictors.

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
# Change one choice at a time. Here that choice is review threshold. Each candidate receives the same training examples and the same rehearsal dates. A fresh estimator prevents information from one trial spilling into the next. Charge ₹180 whenever staff are assigned and ₹650 for an uncovered busy show. The numbers describe a hypothetical staffing policy.

# %%
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def screen(v):
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.1, max_iter=1200)
    )
    model.fit(features[build], truth[build])
    p = pd.Series(model.predict_proba(features)[:, 1], index=cin.index)
    cost = pd.Series(np.where(p >= v, 180, 650 * truth), index=truth.index)
    return model, p, cost


grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
trials = []
for v in grid:
    fitted, p, errors = screen(v)
    trials.append([errors[build].mean(), errors[review].mean()])
view = pd.DataFrame(
    trials, index=list(map(str, grid)), columns=["Training", "Rehearsal"]
)
print("Lowest rehearsal value", view.Rehearsal.idxmin())
view.index.name = "Review threshold"
view.columns.name = "Staffing penalty in INR per screening"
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
# At **0.4** on the review threshold axis, read **Training** as 74.0741 and **Rehearsal** as 85.5556.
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
# **`where`**  With a condition and two alternatives, the result uses the first alternative at true positions and the second elsewhere. Both argument expressions can be evaluated before selection. Use a guarded numerical operation when an invalid division is possible.
# **Check yourself.** Why might the top two settings change places next month?
#
# **Reasoning.** Each is being judged on a limited number of programme weeks. A holiday or a surprise success can change their ranking.
# ## 16 · Put one forecast on the desk
# The venue proposes review threshold of 0.4 as a fixed demonstration policy. It was specified before ranking the candidates and need not win the rehearsal. Keep that proposal unchanged for the audit. First read six consecutive shows. Identify the largest disagreement and explain what a manager would have seen at the time. A record number is an identifier here. It carries no legitimate information about popularity.

# %%
v = 0.4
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
# At **381** on the record axis, read **Chance of a crowd** as 0.028 and **Observed** as 0.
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
baseline_loss = pd.Series(
    np.where(reference >= v, 180, 650 * truth), index=truth.index
)
audit_loss = pd.DataFrame(
    {"Simple": baseline_loss[hold], "Candidate": errors[hold]}
)
display(audit_loss.mean())
view = audit_loss.groupby(cin.film[hold]).mean()
print("Counts", cin.film[hold].value_counts())
view.index.name = "Programme"
view.columns.name = "Staffing penalty in INR per screening"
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
# At **Comedy** on the programme axis, read **Simple** as 128.8095 and **Candidate** as 100.4762.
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
# At **6** on the shortfall multiplier axis, read **Simple** as 180 and **Candidate** as 201.4286.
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
# At **1** on the week removed axis, read **With one week removed** as 44.6667 and **Full period** as 33.4921.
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
# ## 20 · Worked lab · Capstone and peer audit
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### The final product is a decision someone else can audit
#
# Your team has a prediction, a business constraint and a deadline. Before fitting, write one sentence that names the decision maker, the action, the unit of analysis and the time the action occurs. For example, the reservations manager will choose up to 50 bookings from tomorrow’s arrivals for reminder calls at 5 pm today. This determines which features are legitimate and how performance should be measured.
#
# ### Separate prediction from intervention
#
# An accurate forecast of cancellations can still be a poor guide to reminders. Some high-risk guests have already changed flights and cannot be persuaded. Others would stay with no call. The quantity the business ultimately needs is the change caused by contact. Historical risk can help decide where to test, but a randomised comparison is needed to measure the added value of the new policy reliably.
#
# Suppose 100 contacted guests generate ₹42,000 of contribution before call costs. Another 100 comparable, randomly withheld guests generate ₹39,000. The observed difference is ₹30 per assigned guest. Calls cost ₹40 each. Net incremental contribution is therefore −₹10 per guest. Comparing the contacted group only with zero revenue would have made almost any programme look successful.
#
# ### Register the comparison
#
# Write down the baseline, the candidate, the split and the metric before accessing the assessment batch. A baseline must be feasible under the same constraints. Comparing a model allowed 50 calls with a rule allowed only ten confuses a larger budget with better ranking. Include no action when spending nothing is a realistic alternative.
#
# For a time series, move the origin forward. For multiple purchases by the same customer, decide whether the task is predicting another purchase for known customers or generalising to new customers. The latter needs distinct customers across partitions. For each choice, specify when outcomes mature.
#
# ### Hand over a reproducible record
#
# A peer should be able to find one booking, reconstruct its available features, reproduce its score and determine why it landed above or below the cutoff. Record input version, package versions, seeds, transformations, comparison table and decision rule. Use a stable tie-breaker and report the number of affected rows. Keep holdout labels away from model authors until their code is frozen.
#
# **Defence question.** If the intervention becomes half as effective, which part of your analysis changes? The stored risk scores may stay exactly the same. Expected value, optimal contact volume and the launch recommendation can all change. Show this distinction in the memo.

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

# ### 01 / Agree on the decision before fitting
# The business question is whom to contact. The statistical target is cancellation. A contact costs ₹40. Suppose a timely warning could recover ₹120 per would-be cancellation. The gain depends on an assumption about intervention, which historical data alone cannot identify.

# %%
from sklearn.linear_model import LogisticRegression
features = ["lead","prepaid","nights"]
X, y = df[features], df.cancelled
model = LogisticRegression().fit(X.iloc[:600], y.iloc[:600])
risk = model.predict_proba(X.iloc[600:800])[:,1]
actual = y.iloc[600:800].to_numpy()
def policy(prob,labels,budget,value=120):
    ids = np.argsort(-prob,kind="stable")[:budget]
    hits = int(labels[ids].sum())
    return hits, value*hits-40*len(ids)
print("No calls",policy(risk,actual,0))
print("First arrivals",policy(np.ones(len(actual)),actual,50))

# ### Write the break-even condition
#
# |Calls|Cost (₹)|Hits|Required recovery per hit (₹)|
# |---|---|---|---|
# |50|2,000|20|100|
# |50|2,000|25|80|
# |50|2,000|40|50|
#
# These are hypothetical response scenarios. Only a controlled study can tell you how often a contacted guest changes behaviour.
# ### 02 / Select a policy before testing
# Compare prespecified capacities on validation rows only. Stable sorting resolves ties by original row order. If gains tie, choose fewer calls. The zero-contact baseline protects against an intervention that costs more than it returns.

# %%
choices = [0,10,20,30,40,50]
gains = [policy(risk,actual,n)[1] for n in choices]
chosen = choices[int(np.argmax(gains))]
print("Chosen calls",chosen)
plt.bar(choices,gains,width=7)
plt.axhline(0,color="grey")
plt.xlabel("Calls")
plt.ylabel("Assumed net value (INR)")
plt.title("Capacity selected on validation bookings")
plt.show()

# ### 03 / Audit a fixed recommendation
# Use the last 200 rows once for this worked demonstration. These public rows were also used in M08, so the class must use a different batch for assessed work.

# %%
final = model.predict_proba(X.iloc[800:])[:,1]
labels = y.iloc[800:].to_numpy()
assert len(labels)==200 and chosen<=50
for value in [60,120,180]:
    print("Value per hit",value,"Hits, net INR",policy(final,labels,chosen,value))
print("Booking rows to audit",800+np.argsort(-final,kind="stable")[:chosen][:5])

# The three outcomes change assumed recoverable value without changing the chosen audience. A result that depends on optimistic assumptions warrants a small controlled pilot. To measure true lift compare net contribution per assigned guest in randomised treatment and control groups.
#
# ### 04 / Deliver and defend
# Choose a brief in the [project handbook](https://github.com/businessanalyticslab/mlpa/tree/main/projects). Freeze the evaluation rule before opening the assessment batch. Submit runnable code, a one-page decision memo, an audit log and a three-minute oral defence. A reviewer must reproduce one number without guidance.
# ### Reading the result
# The chosen 50 calls cover 36 historical cancellations. Break-even recovery is ₹2,000 divided by 36, about ₹55.56 per hit.
# ### In class · 60 minutes
# Choose one of the three briefs. Write the decision, deadline, target, available fields and error costs first. Compare a simple policy and a challenger. Have another team rerun the code, change one constraint and record whether the decision survives.
#
# **Exit question** · Why keep a final batch separate? Choose between “To assess a frozen rule” and “To keep tuning until it wins”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`argmax`**  An index of a maximum is useful for locating the associated observation. If several positions share that value, the first can be returned. On a multidimensional array a flattened position needs conversion back to coordinates.
# ## 21 · Compare methods · Forests, boosting and importance
# Would switching to a more complex model settle the disagreement about customer behaviour?
#
# Use this companion case from M08 to compare assumptions. Identify one idea that transfers to the opening decision and one that would give a misleading answer. The exercise uses its own sample and operating assumptions.
# ### Why combine several imperfect trees?
#
# A small change in the bookings used for training can change a tree’s first split. That redirects every later question. If several trees make different mistakes, their average may be more stable. If they all depend on the same leaked field or unrepresentative sample, averaging preserves that problem.
#
# ### Bagging and the random forest
#
# Take a training set of 600 rows. Draw 600 times with replacement. Some bookings appear repeatedly and others are absent. Fit one tree to this bootstrap sample. Draw a new sample and train another. A particular row has probability (599/600) raised to 600 of never being drawn, roughly 37%. Predictions from trees that did not see that row can form an out-of-bag check when the sampling assumptions are appropriate.
#
# Random forests introduce a second source of diversity. At each split, consider a random subset of predictors. If lead time dominates the hotel data, this gives deposit and length of stay a chance to reveal additional structure. The class probabilities of the fitted trees are averaged. Adding more trees can stabilise that average, with diminishing returns. Leaf size still matters.
#
# ### Boosting works in sequence
#
# Start with one prediction for everybody. In squared-error regression, if a model predicts 25 minutes for a trip that takes 32, the remaining error is +7. A new shallow tree learns a correction for similar trips. If it suggests +5 and the learning rate is 0.2, update the prediction to 26. Repeat using errors from the updated model.
#
# For cancellation classification the corrections operate on scores. With logistic loss, a useful direction for a row is outcome minus predicted probability. A guest who cancelled despite a predicted risk of 0.10 supplies a signal of +0.90. A guest who stayed with the same prediction supplies −0.10. A tree groups similar signals, then the algorithm adjusts leaf contributions to improve the loss. Small steps usually require more rounds. Too many can fit noise.
#
# ### Choose a model the hotel can support
#
# Compare on identical folds. Report cost at an agreed policy, variability and prediction time. The lab records cross-validation runtime, which includes fitting. That is different from how long the booking screen waits for a single score. Measure both before making a service promise.
#
# **Interpretation check.** If shuffling prepaid status barely changes performance, ask whether another input substitutes for it. A permutation score measures how a fitted model uses a column given the other columns. It cannot predict how guests would behave if the hotel changed its deposit policy.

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

# ### 01 / Choose competitors
# A random forest trains trees on resampled observations and random subsets of features, then averages predictions. Gradient boosting builds a sequence of small trees. Each new tree follows the loss gradient to repair the ensemble’s current errors. Learning rate controls the size of each correction.

# %%
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix
from time import perf_counter
X = df[["lead","prepaid","nights"]].iloc[:800]
y = df.cancelled.iloc[:800]
models = {"Tree":DecisionTreeClassifier(max_depth=3,random_state=8),
          "Forest":RandomForestClassifier(n_estimators=80,min_samples_leaf=8,random_state=8),
          "Boost":GradientBoostingClassifier(n_estimators=60,max_depth=2,random_state=8)}
folds = list(StratifiedKFold(5,shuffle=True,random_state=8).split(X,y))
print([len(test) for train,test in folds])

# ### Compare ensemble mechanisms
#
# |Step|Forest|Boosting|
# |---|---|---|
# |First|Fit a resampled tree|Start from a constant score|
# |Next|Fit another randomised tree|Reduce the current loss|
# |Predict|Average class probabilities|Add corrections then transform|
#
# Averaging the votes 0.2, 0.7, 0.9 gives 0.6. In boosting a score of 0.2 plus a correction of 0.7 at learning rate 0.1 becomes 0.27 before the probability transformation.
# ### 02 / Compare like with like
# Every row gets one prediction from a model trained without it. A missed cancellation costs ₹120 and a false alert costs ₹40 in this illustrative comparison. All candidates use their default classification threshold. Timings depend on your machine.

# %%
rows = []
for name,model in models.items():
    start = perf_counter()
    p = cross_val_predict(model,X,y,cv=folds)
    tn,fp,fn,tp = confusion_matrix(y,p).ravel()
    rows.append([name,fp,fn,40*fp+120*fn,round(perf_counter()-start,3)])
scores = pd.DataFrame(rows,columns=["name","FP","FN","INR","seconds"])
print(scores)

# ### 03 / Challenge the winning model
# Permutation importance shuffles one feature and measures how much predictive quality falls. Here we inspect average precision on the last 200 bookings. This metric summarises ranking across thresholds. It differs from the fixed-threshold cost used to choose a candidate.

# %%
from sklearn.inspection import permutation_importance
winner = models[scores.loc[scores.INR.idxmin(),"name"]].fit(X,y)
test = df.iloc[800:]
imp = permutation_importance(winner,test[X.columns],test.cancelled,
    scoring="average_precision",n_repeats=15,random_state=8)
plt.barh(X.columns,imp.importances_mean,xerr=imp.importances_std)
plt.xlabel("Drop in average precision after shuffling")
plt.title("Which signals does the selected model rely on?")
plt.tight_layout()
plt.show()
print("Final accuracy",winner.score(test[X.columns],test.cancelled))

# Correlated inputs can replace one another, shrinking their individual importance. A large bar identifies predictive reliance. It cannot tell management what would happen if a deposit policy changed.
# ### Reading the result
# Boosting has the lowest illustrative cost, ₹20,360. Its ₹1,080 advantage over the tree depends on the error prices.
# ### In class · 15 minutes
# Repeat cross-validation on the development rows for 10, 40 and 100 trees. Compare the same folds and report the extra seconds per ₹100 of cost reduction where an improvement exists. Leave the final batch alone.
#
# **Exit question** · Why reuse fold assignments? Choose between “To hold case difficulty constant” and “To make every tree identical”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`split`**  Splitting with a specified separator returns a list of fields. Adjacent separators can create empty fields. Splitting without a separator treats runs of whitespace as a single break. Inspect the length before unpacking.
#
# **`confusion_matrix`**  Rows describe observed classes and columns describe predictions. Explicit label order keeps the table stable even when a sample lacks a class. With zero followed by one, reading across both rows yields true negatives, false positives, false negatives and true positives.
#
# **`ravel`**  A flattened array can be a view. The default traversal reads across the last axis first. Keep the original shape and traversal convention with saved features so a future reader can reconstruct the image.
#
# **`score`**  The default score depends on the estimator. Classifiers commonly report fraction correct and regressors commonly report R². Always identify the metric before comparing results. A custom scoring rule can be more appropriate when the decision has a hard capacity limit or unequal costs.
# ## 22 · Independent management brief
# Exchange an anonymised decision file and a short commercial memo with a rival team. Reproduce the first ten selected IDs, then change the rescue assumption without refitting.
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
# Reconcile row order, filters, score column, model settings and tie treatment before interpreting value. When the selected list agrees but the recommendation differs, show both commercial assumptions side by side. Propose a trial that could discriminate between them.
#
# **Return to your first call.** A reproducible calculation can still answer the wrong question. Separate predictive evidence, assumed value and measured intervention effect. Explain whether your recommendation changed and name the specific result that influenced it.
# ## 23 · Method index
# |Method|First note|
# |---|---|
# |`agg`|Section 04|
# |`append`|Section 08|
# |`arange`|Section 04|
# |`argmax`|Section 20|
# |`argsort`|Section 04|
# |`astype`|Section 18|
# |`between`|Section 13|
# |`binomial`|Section 07|
# |`confusion_matrix`|Section 21|
# |`DecisionTreeClassifier`|Section 03|
# |`default_rng`|Section 07|
# |`fit`|Section 03|
# |`get_dummies`|Section 13|
# |`groupby`|Section 13|
# |`idxmax`|Section 05|
# |`idxmin`|Section 13|
# |`LogisticRegression`|Section 03|
# |`make_pipeline`|Section 15|
# |`map`|Section 14|
# |`mean`|Section 03|
# |`permutation`|Section 08|
# |`predict_proba`|Section 04|
# |`quantile`|Section 07|
# |`RandomForestClassifier`|Section 03|
# |`ravel`|Section 21|
# |`score`|Section 21|
# |`split`|Section 21|
# |`stack`|Section 05|
# |`StandardScaler`|Section 15|
# |`value_counts`|Section 17|
# |`where`|Section 15|
