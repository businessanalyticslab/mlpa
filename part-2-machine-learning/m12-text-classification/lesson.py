# Python cell script · M12 · Text classification and TF-IDF
# https://businessanalyticslab.github.io/mlpa/guides/M12.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M12.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m12-text-classification/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m12-text-classification/practice.ipynb)
# # M12 · Text classification and TF-IDF
#
# The guest writes a glowing first sentence and reports a broken lock at the end. Can the routing system spot the request for help before it sends a cheerful thank-you note?
#
# ### What you will decide
#
# The content that matters to operations can be a small part of an otherwise positive review.
#
# |Question|Case definition|
# |---|---|
# |What does one observation represent?|One review|
# |What do we want to learn?|Needs service follow-up|
# |What information must stay outside the inputs?|A later resolution code|
# |What happens after scoring?|Escalate or request review|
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
# Start with the pictures. Move the controls in the [interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M12.html), inspect a surprising result and try the question before opening its answer. In Colab run the cells from the beginning. Each case starts a fresh analysis and can reuse names from the previous one. In Spyder use the cell markers in the [Python file](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m12-text-classification/lesson.py). The saved tables are a reference for checking your own run. Randomised fits, runtime measurements and small numerical details can vary across installations.
#
# [Open the classroom simulation and quiz](https://businessanalyticslab.github.io/mlpa/#M12/lab)
# ### Build a hotel help desk
#
# Give one group the words “clean room” and another the words “room not clean”. Put each word on a separate card. Remove any card outside the vocabulary clean, room, dirty. Shuffle the remaining cards. Ask a third team to point to the complaint using only the cards it receives.
#
# **Check yourself.** What should we notice?
#
# **Reasoning.** Both teams now have one clean and one room. Once the distinguishing word disappears, even an excellent classifier has no basis for separating them. Let the team restore not. Both “not clean room” and “clean room, not!” now still share counts. Preserve adjacent pairs and compare the resulting representations.
#
# [Watch the narrated walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M12.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m12)
# ### A four-document example
#
# Write four reviews on paper. The first is clean room. The second is quiet room. The third is dirty room. The fourth is dirty towels. Count the reviews that contain room and the reviews that contain towels. Room appears in three documents and towels in one. A repeated word inside a single review would still count once toward document frequency.
#
# With the smoothing rule used later, room receives a weight of one plus the natural logarithm of five divided by four, about 1.22. Towels receives one plus the natural logarithm of five divided by two, about 1.92. The rarer clue gets more emphasis. Nothing in that arithmetic knows that a dirty towel is unpleasant.
#
# Now imagine a fifth guest writes “towels towels towels”. The raw count for towels triples. Normalising the entire document to unit length will bring that single nonzero coordinate back to one. Compare a long message containing several different service issues. Its weights have to share the available length. A brief but serious phrase can become less prominent. The hotel therefore needs an escalation policy for urgent reports as well as a statistical classifier.
#
# Before running the example, have two classmates independently label “quiet room, broken lock”. A sentiment task and a safety-routing task need different instructions. Treat disagreement as an opportunity to improve those instructions before asking for a more complex model.
# ## 01 · Open the case file
# Our working file is [reviews.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/reviews.csv). One row represents **one review**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
#
# `df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/reviews.csv")`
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
df=load_table("reviews")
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

# **Review decision.** Reserve a later resolution code for the appropriate later audit. Name a field that would become unreliable if the source software changed. Who should be notified before the next prediction?
# ## 03 · Listen for the complaint
# A guest writes “great lobby but dirty room”. A star rating and an operational service problem are different targets. The desk cares whether someone needs to act. Agree what counts as a complaint, label borderline examples independently and resolve disagreements. Reserve the final six messages for challenges. They are deliberately difficult and cannot estimate typical performance.

# %%
train = df.iloc[:20]
challenge = df.iloc[20:]
display(challenge)
view = pd.DataFrame(
    {
        "Training": train.complaint.value_counts(),
        "Challenges": challenge.complaint.value_counts(),
    }
)
view.index = ["No complaint", "Complaint"]
view.index.name = "Routing decision"
view.columns.name = "Reviews"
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
# At **No complaint** on the routing decision axis, read **Training** as 10 and **Challenges** as 2.
#
# A balanced set of short phrases is useful for seeing mistakes. A real hotel may receive long descriptions, multilingual text and few complaints. The operating proportion affects how many alerts turn out to be relevant.
# ### Check the calculation
#
# Locate the first observation by position. Check the units before interpreting its values.

# %%
print(view.iloc[0].round(4))

# ### Method notes
#
# **`value_counts`**  A frequency table counts observed occurrences, normally in descending frequency order. Pass dropna=False to expose missing entries. With normalize=True the denominator depends on which records survived the selection.
# **Check yourself.** Does a positive word cancel a complaint?
#
# **Reasoning.** A guest can praise the staff and report a hazard. Keep the actionable issue visible.
# ## 04 · Build a vocabulary
# Tokenisation divides a message into units. CountVectorizer lowercases and selects word-like tokens by default. Fit the vocabulary on training messages and transform future messages into the same columns. A bag of words retains counts while losing order. A sparse matrix stores the positions of nonzero values efficiently.

# %%
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

cv = CountVectorizer()
counts = cv.fit_transform(train.text)
print(counts.shape, counts.nnz)
words = cv.get_feature_names_out()
sample = ["clean room", "dirty room", "room not clean", "room room"]
view = pd.DataFrame(
    cv.transform(sample).toarray(), columns=words, index=sample
)[["clean", "dirty", "room"]]
view.index.name = "Message"
view.columns.name = "Token count"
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
# At **room room** on the message axis, read **clean** as 0 and **dirty** as 0.
#
# The third row can match the first because the training vocabulary lacks negation. Converting a tiny slice to a dense array is useful for teaching. Doing it for millions of reviews can exhaust memory.
# ### Check the calculation
#
# Inspect the range of the displayed values in each column. The minimum and maximum may belong to different rows.

# %%
display(view.agg(['min','max']).round(4))

# ### Method notes
#
# **`fit_transform`**  This convenience method learns a representation and returns transformed training rows. The vocabulary, medians or scaling factors become part of the recipe. To process later examples reuse the same object with transform. Asking for a fresh fit on later rows would move the reference points against which the model was trained.
#
# **`transform`**  Read this as applying a stored rule. A scaler returns rescaled measurements. A text vectorizer returns known-token columns. For a fitted K-means object the columns are distances to the learned centres. Consult the transformation being used before interpreting a number as an original business measurement.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** Should we remove every common word?
#
# **Reasoning.** No. Words like not can reverse a judgement. Evaluate the effect before applying a stop list.
# ## 05 · Why a rare clue stands out
# Term frequency measures how often a token occurs in one message. Inverse document frequency discounts tokens found almost everywhere. With smoothing the library computes log((1+documents)/(1+documents containing the token)) plus one. Multiplication produces TF-IDF. Normalising each row to length one makes document direction easier to compare.

# %%
tf = TfidfVectorizer()
T = tf.fit_transform(train.text)
chosen = ["clean", "room", "dirty", "service"]
view = pd.DataFrame(
    {"IDF": pd.Series(tf.idf_, index=tf.get_feature_names_out())[chosen]}
)
print(tf.transform(["clean room"]).toarray().round(2))
view.index.name = "Word"
view.columns.name = "Inverse document weight"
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
# Compare **IDF** at word settings **service** and **clean**. The displayed values are 2.9459 and 3.3514.
#
# An unusual room number can have high weight and little transferable meaning. Replace identifying information before analysis. Weighting reflects rarity in this corpus, not sentiment intensity.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# ### Method notes
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** Why might the same word get a different score next month?
#
# **Reasoning.** Refitting on a new set changes document frequencies and possibly the vocabulary.
# ## 06 · Find similar cases
# Cosine similarity measures alignment of vectors. With unit-length TF-IDF rows it is their dot product. A query with overlapping terms points in a similar direction even when one phrase is longer. A completely unfamiliar message has no direction in the known vocabulary and requires a fallback.

# %%
from sklearn.metrics.pairwise import cosine_similarity

queries = [
    "great lobby but dirty room",
    "not clean",
    "unrecognised vocabulary",
]
similarity = cosine_similarity(T, tf.transform(queries))
idx = similarity.max(1).argsort()[-6:]
view = pd.DataFrame(
    similarity[idx],
    index=train.text.iloc[idx],
    columns=["Mixed", "Negation", "Unknown"],
)
view.index.name = "Training phrase"
view.columns.name = "Cosine similarity"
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
# At **pool closed** on the training phrase axis, read **Mixed** as 0 and **Negation** as 0.
#
# A close neighbour may express the opposite meaning. The zero column means no recognised evidence. Sending it to routine service by default can conceal a serious message.
# ### Check the calculation
#
# Inspect the last two rows. These are selected by position. Check how the source table was ordered before treating them as the latest observations.

# %%
display(view.tail(2).round(3))

# ### Method notes
#
# **`argsort`**  The result contains the original positions in sorted order. Use it as a shared ordering for measurements, labels and other aligned fields. This avoids losing the link between a high numerical value and its owner.
# **Check yourself.** How would retrieval help an agent?
#
# **Reasoning.** Show relevant past cases and their resolutions alongside the original text. Let the agent verify context.
# ## 07 · Give word order a chance
# Bigrams preserve adjacent pairs such as dirty room. Adding them creates many more possible features and requires examples of the phrases during fitting. Compare two logistic pipelines. Keep training rows fixed and inspect messages individually. A larger vocabulary alone cannot teach a negation rule never illustrated in training.

# %%
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression


def textmodel(n):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, n)), LogisticRegression(C=5)
    ).fit(train.text, train.complaint)


models = [textmodel(n) for n in (1, 2)]
view = pd.DataFrame(
    {
        name: m.predict_proba(challenge.text)[:, 1]
        for name, m in zip(["Words", "Words and pairs"], models)
    },
    index=range(21, 27),
)
display(challenge)
view.index.name = "Review number"
view.columns.name = "Complaint probability"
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
# At **24** on the review number axis, read **Words** as 0.6997 and **Words and pairs** as 0.6487.
#
# Read the review alongside the score. A near-half result can reflect a lack of useful vocabulary. Record whether a mistake came from an unseen expression, a mixed message or an ambiguous labelling rule.
# ### Check the calculation
#
# Read the simple column averages. Each plotted row receives equal weight regardless of how many observations it represents.

# %%
print(view.mean().round(4))

# ### Method notes
#
# **`make_pipeline`**  Follow the arguments from left to right like stations at an airport. Each intermediate station must know how to transform a table. The final station makes the decision or estimate. A validation routine can copy and fit this entire chain in each round, protecting the validation rows from the learning steps.
#
# **`LogisticRegression`**  The word regression refers to fitting the underlying score. The estimator produces class probabilities and class decisions. Its default regularisation discourages very large coefficients. C controls the inverse strength of that penalty. max_iter is a limit for the numerical solver. Increasing it can help convergence but does not add new evidence.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
#
# **`predict_proba`**  One incoming row produces one row of class probabilities. Look up the ordering in classes_. The slice [:, 1] keeps the second column for every row. It represents the positive event here because the classes are ordered zero then one. A score needs calibration evidence before using it to provision rooms or staff.
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
# **Check yourself.** What evidence would improve this test?
#
# **Reasoning.** Collect naturally occurring negations and mixed reviews from earlier periods. Preserve a later independent evaluation set.
# ## 08 · Red-team the hotel desk
# Construct paired messages that change a single meaning-bearing phrase. One guest reports a dirty room. Another says it was never dirty. A third has a broken lift. Compare predicted risk with how much of the message the system recognises. This is a diagnostic exercise with invented reviews, not an accuracy sample.

# %%
texts = [
    "dirty room",
    "never dirty room",
    "not clean",
    "clean",
    "lift jammed",
    "clean but lift jammed",
]
token = cv.build_analyzer()
coverage = [
    sum(w in cv.vocabulary_ for w in token(s)) / len(token(s)) for s in texts
]
view = pd.DataFrame(
    {
        "Known token share": coverage,
        "Complaint score": models[1].predict_proba(texts)[:, 1],
    },
    index=range(1, 7),
)
print(list(enumerate(texts, 1)))
view.index.name = "Challenge"
view.columns.name = "Share or score"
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
# At **1** on the challenge axis, read **Known token share** as 1 and **Complaint score** as 0.7273.
#
# An incident can be hidden by familiar praise. Staff escalation rules for urgent content need their own checks. Sample quiet cases as well as alerts so that the team can learn about false negatives.
# ### Check the calculation
#
# Look at the last row in isolation and reconstruct its position on the chart.

# %%
print(view.iloc[-1].round(4))

# ### Method notes
#
# **`enumerate`**  This iterator supplies a counter and an item on each pass. A chosen starting number affects the displayed counter, leaving the underlying sequence positions unchanged. Use it to attach line numbers to an exception report.
# **Check yourself.** Why avoid training on the six final challenges and quoting their revised accuracy?
#
# **Reasoning.** They would become examples the analyst already optimised for. Reserve new data for evaluation.
# ## 09 · A cinema complaint desk
# A fictional cinema introduces an online support desk. Its messages look familiar to the hotel model because both businesses have seats, queues and refreshments. A cinema uses the word screen differently. Keep a copy of the hotel pipeline and see which phrases fall outside its vocabulary before making a transfer decision.

# %%
messages = [
    "great screen",
    "dirty seats",
    "screen frozen",
    "clean seats",
    "not clean",
    "friendly staff",
    "rude staff",
    "no sound",
    "loved the film",
    "cold popcorn",
    "quick service",
    "late start",
]
labels = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1])
print(list(enumerate(messages, 1)))
view = pd.DataFrame(
    {
        "Hotel risk": models[1].predict_proba(messages)[:, 1],
        "Review needed": labels,
    },
    index=range(1, 13),
)
view.index.name = "Message"
view.columns.name = "Probability or label"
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
# At **12** on the message axis, read **Hotel risk** as 0.5 and **Review needed** as 1.
#
# The labels are an instructor judgement for this exercise. A phrase like cold popcorn might be a mild disappointment or a service complaint depending on policy. Document the meaning of the label before measuring success.
# ### Check the calculation
#
# Locate the smallest plotted value in each column. If two rows tie the first one is returned.

# %%
print(view.idxmin())

# ### Method notes
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.
#
# **`idxmin`**  This returns the index label at the smallest observed value per column. Look back at the table to recover the value itself. When several settings perform almost equally, consider simplicity, sampling uncertainty and whether the improvement clears a business hurdle.
# **Check yourself.** Does a high hotel test score justify automatic cinema routing?
#
# **Reasoning.** No. The input language, incidents and cost of missed messages have shifted.
# ## 10 · Measure unfamiliar language
# Before retraining, calculate the fraction of recognised words per message. A word can be familiar while its meaning changes. Coverage is a screening signal. It measures whether the system has a representation for each token. It does not check sentiment or severity.

# %%
def known(text):
    tokens = token(text)
    return sum(t in cv.vocabulary_ for t in tokens) / max(1, len(tokens))


view = pd.DataFrame(
    {"Coverage": [known(m) for m in messages]}, index=range(1, 13)
)
print([m for m in messages if not known(m)])
view.index.name = "Message"
view.columns.name = "Known share"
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
# Compare **Coverage** at message settings **1** and **6**. The displayed values are 0.5 and 1.
#
# A completely unknown message often receives a score set by the intercept. That default can be quite confident when a training set is unbalanced. A human fallback is safer than assuming unknown means ordinary.
# ### Check the calculation
#
# Count rows and series before comparing the bars. A summary row may represent many transactions.

# %%
print(view.shape)

# **Check yourself.** What about a blank submission?
#
# **Reasoning.** Treat it as a separate input-quality issue. Request more detail instead of assigning a complaint label.
# ## 11 · Collect a small training set
# Build a separate set of illustrative examples from earlier shifts. Keep the evaluation messages outside this set. Both positive and negative language should mention the same service areas. Otherwise the model may decide that every mention of sound implies dissatisfaction. These hand-written examples are educational probes and cannot establish deployment accuracy.

# %%
extra = [
    "clear screen",
    "broken screen",
    "great sound",
    "bad sound",
    "clean chairs",
    "dirty chairs",
    "hot popcorn",
    "stale popcorn",
    "polite usher",
    "rude usher",
    "on time",
    "started late",
    "good seats",
    "broken seats",
    "film started",
    "film frozen",
]
answers = [0, 1] * 8
extended = pd.concat(
    [train, pd.DataFrame({"text": extra, "complaint": answers})],
    ignore_index=True,
)
newcv = CountVectorizer().fit(extended.text)
view = pd.DataFrame(
    {
        "Known before": [known(m) for m in messages],
        "Known after": [
            np.mean([t in newcv.vocabulary_ for t in token(m)])
            for m in messages
        ],
    },
    index=range(1, 13),
)
view.index.name = "Message"
view.columns.name = "Recognised share"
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
# At **3** on the message axis, read **Known before** as 0 and **Known after** as 1.
#
# Vocabulary can expand without improving the decision. Examples teach relationships between words and labels. Merely seeing screen in both classes should make its presence less decisive. Review the balance of each term in its context.
# ### Check the calculation
#
# Place the first and last observations side by side. Check whether looking only at these two would hide a reversal in the middle.

# %%
display(view.iloc[[0,-1]].round(3))

# ### Method notes
#
# **`concat`**  Concatenation aligns the other axis by its labels. Check column names and types before stacking rows. A source identifier can distinguish original offsets after the combined table receives a new index.
# **Check yourself.** Why pair terms across classes?
#
# **Reasoning.** A model that sees chairs only in complaints may learn a shortcut about furniture.
# ## 12 · Inspect the new evidence
# Fit one new pipeline with a mixed vocabulary. Recover feature names in the same order as coefficients. The most positive weights increase the complaint score holding the representation fixed. TF-IDF normalisation means adding one word can change several weights at once. Treat this view as a diagnostic.

# %%
mixed = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=5)
).fit(extended.text, extended.complaint)
weights = pd.Series(
    mixed[-1].coef_[0], index=mixed[0].get_feature_names_out()
).sort_values()
view = pd.concat([weights.head(4), weights.tail(4)]).to_frame("Weight")
view.index.name = "Term"
view.columns.name = "Logistic coefficient"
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
# Compare **Weight** at term settings **great** and **dirty**. The displayed values are -1.3079 and 1.3156.
#
# Inspect a strongly negative term and invent a complaint containing it. A positive-sounding word can appear in sarcasm or in a contrast. Staff should be able to challenge a shortcut with a concrete counterexample.
# ### Check the calculation
#
# Read the first series without the other columns. State what information is lost by showing just one measure.

# %%
print(view.iloc[:,0].round(3))

# ### Method notes
#
# **`sort_values`**  Supply the ordering columns in priority order, with a direction for each. Choose a deterministic tie-breaker when selecting a top group. Retain original identifiers while rearranging rows for display.
# **Check yourself.** Do negative coefficients indicate offensive language?
#
# **Reasoning.** No. The sign points toward the model’s no-complaint class.
# ## 13 · Set a routing threshold
# Score the same twelve messages under the two recipes. With only a few messages each routing choice has a large effect on the summary. Count missed service issues separately from unnecessary escalations. The team should agree on the cost of both before choosing a threshold.

# %%
from sklearn.metrics import confusion_matrix

p = mixed.predict_proba(messages)[:, 1]
original = models[1].predict_proba(messages)[:, 1]
view = pd.DataFrame({"Hotel": original, "Mixed": p}, index=range(1, 13))
print(confusion_matrix(labels, p >= 0.5))
view.index.name = "Message"
view.columns.name = "Routing score"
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
# At **1** on the message axis, read **Hotel** as 0.3065 and **Mixed** as 0.2725.
#
# Review individual mistakes and write down a reason for each. The small stress set was assembled by the same people designing the examples. A future assessment should be sampled independently across languages and channels.
# ### Check the calculation
#
# Identify the tick labels used in this comparison. They describe the groups or settings, not necessarily a continuous timeline.

# %%
print(view.index.tolist())

# ### Method notes
#
# **`confusion_matrix`**  Rows describe observed classes and columns describe predictions. Explicit label order keeps the table stable even when a sample lacks a class. With zero followed by one, reading across both rows yields true negatives, false positives, false negatives and true positives.
# **Check yourself.** What is wrong with using the best cutoff on these twelve as a performance claim?
#
# **Reasoning.** It rewards the quirks of this evaluation set.
# ## 14 · Send uncertainty to an agent
# A three-way policy automatically escalates a high score, leaves a low score in the ordinary queue and sends the middle interval for a human decision. Widen the interval symmetrically around one half. Count how many messages require attention and how many mistakes remain outside review. This calculation assumes the reviewer handles every referred case correctly.

# %%
bands = np.arange(0, 0.5, 0.05)
result = []
for width in bands:
    review = np.abs(p - 0.5) <= width
    wrong = (p >= 0.5) != labels
    result.append([review.sum(), (wrong & (review == False)).sum()])
view = pd.DataFrame(
    result, index=bands.round(2), columns=["Manual", "Unreviewed mistakes"]
)
view.index.name = "Half width"
view.columns.name = "Message count"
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
# At **0.45** on the half width axis, read **Manual** as 12 and **Unreviewed mistakes** as 0.
#
# The review queue can grow in jumps because several messages have similar scores. An unfamiliar message can remain outside review if the classifier is confidently wrong. Audit a sample from both automatic decisions.
# ### Check the calculation
#
# Switch the rows and columns. The same observations can be easier to inspect across a row than down a long table.

# %%
display(view.round(2).T)

# ### Method notes
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.
# **Check yourself.** What changes with a slow human queue?
#
# **Reasoning.** Review itself creates delay. Track time to resolution and the seriousness of the delayed messages.
# ## 15 · Try a wording attack in class
# Give teams one original sentence. Ask each to preserve the underlying complaint while adding praise, changing punctuation or replacing a familiar word with a synonym. Hold the label fixed. A robust routing policy should keep the operational issue visible across different expressions.

# %%
variants = [
    "dirty seats",
    "dirty seats!",
    "DIRTY SEATS",
    "filthy seats",
    "great film but dirty seats",
    "loved the film but dirty seats",
]
print(list(enumerate(variants, 1)))
view = pd.DataFrame(
    {"Complaint": mixed.predict_proba(variants)[:, 1]}, index=range(1, 7)
)
view.index.name = "Variant"
view.columns.name = "Complaint probability"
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
# Compare **Complaint** at variant settings **6** and **1**. The displayed values are 0.4133 and 0.7054.
#
# Case and punctuation may disappear during tokenisation while an unfamiliar synonym has a much larger effect. Analyse token lists before attributing a difference to sophisticated language understanding. Collect examples with permission and remove identifying information.
# ### Check the calculation
#
# Read the highest value in each series. Use the full table to find the observation behind it.

# %%
print(view.max().round(3))

# **Check yourself.** How would you prevent the next evaluation becoming easier by accident?
#
# **Reasoning.** Keep paraphrases of the same incident in one partition and test on genuinely new incidents.
# ## 16 · Compare the same observations
# Run the original hotel classifier and the extended cinema vocabulary against the same twelve authored messages. The score compares the assigned risk with the intended classroom label.
#
# The unit on the report is **squared routing error**. Call the current arrangement A and the proposed alternative B. Lower cost is better. To compare them fairly, retain both outcomes on the same row. An easy case should help both methods, and a difficult case should challenge both. Comparing A on an ordinary Monday and B during a disruption would mix a change of method with a change of workload.
#
# We will subtract B from A. A positive number means the proposed change saves something. A negative number means it makes this case worse. This convention is easy to reverse by accident, so check the first observation by hand before showing the result to a manager.

# %%
d = pd.DataFrame({"label": labels, "message": messages})
s0 = original
s1 = p
before_cost = np.asarray((d.label - s0) ** 2, dtype=float)
after_cost = np.asarray((d.label - s1) ** 2, dtype=float)
print(len(before_cost), len(after_cost))


# %%
paired = pd.DataFrame(
    {
        "A": before_cost,
        "B": after_cost,
        "group": np.asarray(np.where(d.label, "Complaint", "Other")),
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
# ## 17 · Look beyond the average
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

# The sample was constructed for diagnosis. Repeating messages in a simulation cannot make them representative. Look for the particular word that changed the score and seek independent examples. Try covering the totals and reading only the three bars. What conclusion would you draw? Now recover the sizes of gains and losses. Explain why a majority vote over cases need not agree with the total saving.
# ## 18 · Who carries the downside?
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
ax.set_xlabel("Mean saving in squared routing error")
plt.show()

# The weighted calculation should reproduce the overall mean. The equally weighted calculation describes a hypothetical mix where every group contributes equally. Neither automatically represents next month. Ask operations for a forecast of the incoming mix and test a proposal under both ordinary and difficult conditions.
# ## 19 · Could a few observations change the story?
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
# ## 20 · Worked lab · Text classification and TF-IDF
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### How a model reads a guest review
#
# A manager cares whether an employee should follow up. That differs from asking whether the guest sounded happy. A guest can praise the staff and still report a broken lock. Write the label definition before collecting examples. Give two reviewers the same ambiguous messages and investigate disagreements. Even a very powerful classifier cannot reliably learn an inconsistently defined request.
#
# ### From words to coordinates
#
# A document is one review. The corpus is the collection. Tokenisation splits text into units such as words. A vocabulary gives each recognised token a column. A bag of words stores counts and discards order. Imagine columns clean, room and dirty. “clean room” becomes (1,1,0). “dirty room” becomes (0,1,1). The shared column helps establish topic but cannot distinguish the two labels.
#
# Most rows contain zeros because a short comment uses very few words from the full vocabulary. Sparse storage remembers only the nonzero entries and their positions. This is why a linear classifier can work with thousands of possible word features even on a modest laptop.
#
# ### Weighting and classification solve different problems
#
# TF-IDF boosts terms that recur within a document but occur in relatively few documents. In the training set, clean occurs in one of 20 reviews and room in two. Before normalisation their weights in “clean room” are about 3.35 and 2.95. Divide by the length of that two-number vector, about 4.46, to get approximately 0.75 and 0.66. Normalisation reduces the advantage a long comment might get simply from containing more words.
#
# Logistic regression then learns one signed coefficient per token. The score adds the intercept and the products of the document weights and the learned coefficients. A rare guest name might receive a high TF-IDF value without being useful for follow-up. Remove personal details before modelling.
#
# ### What gets lost?
#
# “Not clean” and “clean” can look identical if the first word never appeared in the training vocabulary. Removing common words carelessly can also erase negation. A bigram preserves two neighbouring words as one feature. This can separate “not clean” from “very clean”, but requires examples and creates more columns. Contextual models can represent word meaning in a sentence, yet still require independent checks on local languages, sarcasm and mixed opinions.
#
# **Manager’s test.** If a guest writes only unfamiliar words, a linear model sees a zero vector and falls back to its intercept. Route such cases to review. Track false negatives separately for serious service failures. Six hand-picked probes demonstrate failure modes. They cannot justify an accuracy claim about all hotel reviews.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
praise = ["clean room","great service","friendly staff","very quiet","food arrived hot",
          "helpful desk","fresh towels","loved the pool","perfect stay","quick check in"]
issues = ["dirty room","slow service","rude staff","very noisy","food arrived cold",
          "unhelpful desk","missing towels","pool closed","bad stay","long check in"]
probe = ["not clean","not very quiet","great lobby but dirty room",
         "staff were not rude","pool closed again","loved the friendly staff"]
df = pd.DataFrame({"text":praise+issues+probe,"complaint":[0]*10+[1]*10+[1,1,1,0,1,0]})
print(df.head().to_string(index=False))

# ### 01 / Define the label
# We want follow-up requests, even when part of a comment is positive. The first twenty hand-labelled comments teach a toy classifier. Six deliberately difficult probes test its behaviour. They cannot estimate production accuracy.

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
train, probe = df.iloc[:20], df.iloc[20:].copy()
print(probe)

# ### Inspect a tiny vocabulary
#
# |Term|Documents containing term out of 20|Smoothed IDF|
# |---|---|---|
# |room|2|2.95|
# |clean|1|3.35|
# |not|0|Excluded|
#
# These are the raw inverse-frequency factors before row normalisation. Inspect the signs of the fitted coefficients separately. A high IDF indicates rarity, not sentiment.
# ### 02 / Turn words into features
# Term frequency counts occurrences. Inverse document frequency reduces the weight of terms found in many documents. The default smoothed IDF is 1 + log((1 + documents)/(1 + documents containing the word)). Rows are then normalised. Fit the vocabulary on training text alone.

# %%
model = make_pipeline(TfidfVectorizer(),LogisticRegression())
model.fit(train.text,train.complaint)
words = model[0].get_feature_names_out()
weights = pd.Series(model[1].coef_[0],index=words).sort_values()
print("Is not in vocabulary?", "not" in words)
pd.concat([weights.head(5),weights.tail(5)]).plot.barh(color="#39499B")
plt.xlabel("Coefficient towards complaint")
plt.title("Signals learned from twenty messages")
plt.tight_layout()
plt.show()

# A word with a positive coefficient pushes the score towards complaint. A coefficient near zero may indicate that both categories use the same word.
# ### 03 / Read every error

# %%
probe["risk"] = model.predict_proba(probe.text)[:,1]
probe["predicted"] = model.predict(probe.text)
print(probe.round(3).to_string(index=False))
print("Identical vectors", (model[0].transform(["clean"])!=model[0].transform(["not clean"])).nnz==0)

# The training examples never contain “not”. A clean room and a room that is not clean have identical vectors. Bigrams such as “not clean” can capture context only when examples of those phrases appear during fitting. Route uncertain messages for human review and exclude personal identifiers before collecting new training material.
# ### In class · 15 minutes
# Write eight new training messages in matched positive and negative pairs. Keep six fresh probes separate. Compare unigrams and bigrams. Present one error involving negation and one involving mixed sentiment.
#
# **Exit question** · Why does the model miss “not clean”? Choose between “The vocabulary excludes not” and “TF-IDF always reverses negation”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
# ## 21 · Compare methods · Logistic regression
# How should the desk interpret a score of 0.7 when the model has little vocabulary coverage?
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
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.
#
# **`cut`**  Supply ordered boundary values and define which endpoint belongs to each interval. Values outside the supplied limits become missing. Verify the first and final groups, especially when the lower boundary equals a real observation.
#
# **`linspace`**  The third argument counts samples. With both ends included, n samples make n−1 intervals. Use endpoint=False when adjoining grids must share a boundary without sampling that point twice.
# ## 22 · Independent management brief
# Write paired hotel reviews that change one service issue while preserving tone. Ask a partner to label them without seeing the scores. Analyse disagreements by cause.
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
# Keep the pairs together during evaluation. Record missing terms, negation, mixed topics and label ambiguity separately. Escalate urgent incidents under an independent service policy. Use genuinely new cases to evaluate any revised vocabulary.
#
# **Return to your first call.** The content that matters to operations can be a small part of an otherwise positive review. Explain whether your recommendation changed and name the specific result that influenced it.
# ## 23 · Method index
# |Method|First note|
# |---|---|
# |`agg`|Section 04|
# |`append`|Section 14|
# |`arange`|Section 14|
# |`argsort`|Section 06|
# |`array`|Section 09|
# |`binomial`|Section 21|
# |`concat`|Section 11|
# |`confusion_matrix`|Section 13|
# |`cut`|Section 21|
# |`default_rng`|Section 21|
# |`enumerate`|Section 08|
# |`fit`|Section 07|
# |`fit_transform`|Section 04|
# |`groupby`|Section 21|
# |`idxmax`|Section 05|
# |`idxmin`|Section 09|
# |`linspace`|Section 21|
# |`LogisticRegression`|Section 07|
# |`make_pipeline`|Section 07|
# |`mean`|Section 07|
# |`predict`|Section 20|
# |`predict_proba`|Section 07|
# |`sort_values`|Section 12|
# |`transform`|Section 04|
# |`value_counts`|Section 03|
