# Python cell script · X01 · Recommendation systems
# https://businessanalyticslab.github.io/mlpa/guides/X01.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/X01.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x01-film-recommendations/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x01-film-recommendations/practice.ipynb)
#
# # Practice · What should we screen next?
#
# **X01 · Recommendation systems**
#
# The campus film club has one screen and a new member with no viewing history. Build a short list from preferences and compare it with a popularity rule. Start after M06 and M10.
#
# Run the setup below to create the self-contained simulated sample. No account or API key is needed for the data.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
movies = pd.DataFrame([
    ["Night train",5,1,2,4],["Lucky goal",1,5,3,8],
    ["Mango season",1,3,5,5],["The last ferry",4,1,4,3],
    ["Side street",3,4,1,7],["Open wicket",1,5,2,6],
    ["Paper moon",2,2,5,2],["Silent platform",5,0,2,1]],
    columns=["title","suspense","humour","drama","votes"]).set_index("title")
print(movies)

# ## Your assignment
# Compare a comedy fan with a suspense fan. Remove seen films, produce three suggestions each and explain one repeated title. Simulate a new film with no votes. Propose a measure of diversity alongside hit rate.
# ### Change one assumption
# Save your original result and compare against it.

# %%
from sklearn.metrics.pairwise import cosine_similarity
# Compare two profiles [1,5,1] and [5,1,1]. Test at least three weights.

# **Submit** a comparison table, a supporting figure and a decision in 100 words. Award two marks for correct implementation, one for using the same evaluation cases, one for interpretation and one for recognising a limitation.
# [Open lesson in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x01-film-recommendations/lesson.ipynb) · [More workshops](https://businessanalyticslab.github.io/mlpa/#advanced)
