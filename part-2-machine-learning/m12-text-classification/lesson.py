# Python cell script · M12 · Text classification and TF-IDF
# https://businessanalyticslab.github.io/mlpa/guides/M12.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M12.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m12-text-classification/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m12-text-classification/practice.ipynb)
# # M12 · Text classification and TF-IDF
#
# ### When a complaint disappears
#
# A hotel receives “clean room” and “room not clean”. Its software recognises just clean, dirty and room. Can it tell which guest needs help?

# %%
known = {"clean", "room", "dirty"}
for text in ["clean room", "room not clean"]:
    print(sorted(word for word in text.split() if word in known))

# Both messages become the same two words. Once the crucial word disappears a classifier receiving those counts cannot recover the difference.
#
# **Check yourself.** Does adding not to the vocabulary solve every problem?
#
# **Reasoning.** It fixes this collision. Word order, sarcasm and unfamiliar phrases can still change the meaning.
# ![Does the vocabulary keep “not”? No — Both messages match. Yes — Check the neighbours.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/M12.png)
# ### The business decision
#
# The guest writes a glowing first sentence and reports a broken lock at the end. Can the routing system spot the request for help before it sends a cheerful thank-you note?
#
# |Question|What matters in this case|
# |---|---|
# |What is one observation?|One review|
# |What are we trying to learn?|Needs service follow-up|
# |Which evidence is unavailable at decision time?|A later resolution code|
# |What can the team do?|Escalate or request review|
#
# The content that matters to operations can be a small part of an otherwise positive review.
#
# Predict an outcome before running the case. Compare it with the evidence and give one reason you might change your mind. The final brief asks you to defend your choice.
# ### Build a hotel help desk
#
# Give one group the words “clean room” and another the words “room not clean”. Put each word on a separate card. Remove any card outside the vocabulary clean, room, dirty. Shuffle the remaining cards. Ask a third team to point to the complaint using only the cards it receives.
#
# **Check yourself.** What should we notice?
#
# **Reasoning.** Both teams now have one clean and one room. Once the distinguishing word disappears, even an excellent classifier has no basis for separating them. Let the team restore not. Both “not clean room” and “clean room, not!” now still share counts. Preserve adjacent pairs and compare the resulting representations.
#
# [Watch the narrated walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M12.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m12)
# ### Try this in class
#
# Give one group the words “clean room” and another the words “room not clean”. Put each word on a separate card. Remove any card outside the vocabulary clean, room, dirty. Shuffle the remaining cards. Ask a third team to point to the complaint using only the cards it receives.
#
# **Check yourself.** What did the group discover?
#
# **Reasoning.** Both teams now have one clean and one room. Once the distinguishing word disappears, even an excellent classifier has no basis for separating them. Let the team restore not. Both “not clean room” and “clean room, not!” now still share counts. Preserve adjacent pairs and compare the resulting representations.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M12.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m12)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Try the final task before opening the worked answers or comparing your approach with a partner.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m12-text-classification/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m12-text-classification/lesson.py)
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
# Check for incomplete rows and apparent duplicates. Before changing anything, ask what makes two observations distinct. A repeated feature pattern may describe two different customers. A missing value may be a measurement problem. Inspect a few examples and document why you keep or exclude them.

# %%
print("Incomplete rows", df.isna().any(axis=1).sum())
print("Exact repeats", df.duplicated().sum())
display(df.iloc[:, :7].describe(include="all").T.round(2))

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
# Use the same rows for both methods. Subtract the new cost from the original cost. A positive saving favours the new method. A negative value means that case became worse.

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

# The sample was constructed for diagnosis. Repeating messages in a simulation cannot make them representative. Look for the particular word that changed the score and seek independent examples.
# ## 17 · Worked lab · Text classification and TF-IDF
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

# ### Define the label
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
# ### Turn words into features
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
# ### Read every error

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
# ## 18 · Independent management brief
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
# **Compare with another method.** How should the desk interpret a score of 0.7 when the model has little vocabulary coverage? Explore [Logistic regression](https://businessanalyticslab.github.io/mlpa/guides/M04.html).
# ## 19 · Method index
#
# |Method|First use|
# |---|---|
# |`append`|Section 14|
# |`arange`|Section 14|
# |`argsort`|Section 06|
# |`array`|Section 09|
# |`bar`|Section 03|
# |`bar_label`|Section 16|
# |`barh`|Section 16|
# |`concat`|Section 11|
# |`confusion_matrix`|Section 13|
# |`copy`|Section 17|
# |`DataFrame`|Section 03|
# |`describe`|Section 02|
# |`duplicated`|Section 02|
# |`enumerate`|Section 08|
# |`fit`|Section 07|
# |`fit_transform`|Section 04|
# |`idxmin`|Section 09|
# |`isna`|Section 02|
# |`legend`|Section 03|
# |`LogisticRegression`|Section 07|
# |`make_pipeline`|Section 07|
# |`mean`|Section 11|
# |`plot`|Section 14|
# |`predict`|Section 17|
# |`predict_proba`|Section 07|
# |`read_csv`|Section 01|
# |`reindex`|Section 16|
# |`Series`|Section 05|
# |`sort_values`|Section 12|
# |`subplots`|Section 03|
# |`transform`|Section 04|
# |`value_counts`|Section 03|
# |`where`|Section 16|
