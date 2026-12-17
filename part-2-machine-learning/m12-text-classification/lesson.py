# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#M12) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m12-text-classification/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m12-text-classification/lesson.py)
#
# # Is a compliment hiding a complaint?
#
# **M12 · Text classification and TF-IDF**
#
# A hotel wants to route complaints to a manager. A review says “great lobby but dirty room”. Decide what a simple text model can recognise and what requires a human reader.
#
# **Simulated data** · One hand-written review. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/reviews.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#reviews). The setup recreates these rows offline.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M12.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m12)

# %%
# ## How a model reads a guest review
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

# %%
# ## 01 / Define the label
# We want follow-up requests, even when part of a comment is positive. The first twenty hand-labelled comments teach a toy classifier. Six deliberately difficult probes test its behaviour. They cannot estimate production accuracy.

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
train, probe = df.iloc[:20], df.iloc[20:].copy()
print(probe)

# %%
# ### Inspect a tiny vocabulary
#
# |Term|Documents containing term out of 20|Smoothed IDF|
# |---|---|---|
# |room|2|2.95|
# |clean|1|3.35|
# |not|0|Excluded|
#
# These are the raw inverse-frequency factors before row normalisation. Inspect the signs of the fitted coefficients separately. A high IDF indicates rarity, not sentiment.

# %%
# ## 02 / Turn words into features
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

# %%
# A word with a positive coefficient pushes the score towards complaint. A coefficient near zero may indicate that both categories use the same word.
# ## 03 / Read every error

# %%
probe["risk"] = model.predict_proba(probe.text)[:,1]
probe["predicted"] = model.predict(probe.text)
print(probe.round(3).to_string(index=False))
print("Identical vectors", (model[0].transform(["clean"])!=model[0].transform(["not clean"])).nnz==0)

# %%
# The training examples never contain “not”. A clean room and a room that is not clean have identical vectors. Bigrams such as “not clean” can capture context only when examples of those phrases appear during fitting. Route uncertain messages for human review and exclude personal identifiers before collecting new training material.

# %%
# ## In class · 15 minutes
# Write eight new training messages in matched positive and negative pairs. Keep six fresh probes separate. Compare unigrams and bigrams. Present one error involving negation and one involving mixed sentiment.
#
# **Exit question** · Why does the model miss “not clean”? Choose between “The vocabulary excludes not” and “TF-IDF always reverses negation”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m12-text-classification/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
