# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#X01) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x01-film-recommendations/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/advanced/x01-film-recommendations/lesson.py)
#
# # What should we screen next?
#
# **X01 · Recommendation systems**
#
# The campus film club has one screen and a new member with no viewing history. Build a short list from preferences and compare it with a popularity rule. Start after M06 and M10.
#
# Run the setup below to create the self-contained simulated sample. No account or API key is needed for the data.
#
# ![Film reel, returned purchase, garment detector and two café offers.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/illustrations/workshops.png)
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/X01.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#x01)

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

# %%
# ## 01 / Describe a film and a viewer
#
# The table contains fictional films. Three editorial scores from zero to five describe each film. Votes give an independent signal of popularity. A **content-based** system matches items to the attributes a viewer likes. A **collaborative** system instead looks for patterns in interactions, such as other members who attended the same screenings. Neither automatically knows how a new visitor feels.
#
# Our viewer liked Night train and The last ferry. Average their vectors to make a profile. A large dot product rewards alignment but can also reward large numbers. Cosine similarity divides by both vector lengths. Identical directions give one, even if one vector is longer. Perpendicular directions give zero. A zero vector has no direction, so define a fallback.

# %%
from sklearn.metrics.pairwise import cosine_similarity
attrs = movies[["suspense","humour","drama"]]
seen = ["Night train","The last ferry"]
profile = attrs.loc[seen].mean().to_numpy()
similarity = cosine_similarity(attrs,[profile])[:,0]
rank = pd.DataFrame({"similarity":similarity,"popularity":movies.votes/movies.votes.max()})
rank = rank.drop(seen)
print("Profile",profile)
print(rank.sort_values("similarity",ascending=False).round(3))

# %%
# ## 02 / Decide how much to personalise
#
# A weighted score allows an organiser to compromise between individual taste and likely attendance. Both inputs lie between zero and one here, but a vote share relative to the most popular title is not a probability of attendance. The weights reflect a policy.

# %%
def blend(weight):
    return weight*rank.similarity + (1-weight)*rank.popularity
scores = pd.DataFrame({"Popular":blend(0),"Mixed":blend(.6),"Personal":blend(1)})
print(scores.idxmax())
scores.sort_values("Mixed").plot.barh(figsize=(9,4),color=["#858585","#0072B2","#D55E00"])
plt.xlabel("Ranking score")
plt.title("A popular title can lose the personal vote")
plt.tight_layout()
plt.show()

# %%
# ## 03 / Test on a later choice
#
# Imagine that the viewer subsequently picked Silent platform. That choice was excluded from the profile. A hit at three means the chosen film appeared among the three recommendations. Reciprocal rank rewards an earlier position. Second earns one half. Tenth earns one tenth.

# %%
for weight in [0,.6,1]:
    order = blend(weight).sort_values(ascending=False,kind="stable").index.tolist()
    position = order.index("Silent platform")+1
    print(weight,order[:3],"Hit",position<=3,"Reciprocal rank",round(1/position,3))

# %%
# One viewer is a demonstration. Test across many people with earlier interactions for fitting and later interactions for evaluation. An unshown film is not a dislike. Exposure can make popular films appear increasingly attractive.
#
# **Cold start.** Ask a new member to choose between a tense mystery and a light comedy. If they decline, show a varied shortlist. A new film can use its attributes immediately even before votes arrive.

# %%
# ### Work out a ranking by hand
#
# Take the two films already watched. Their average suspense is (5 + 4) ÷ 2 = 4.5. Average humour is 1 and average drama is 3. For Silent platform the corresponding values are 5, 0 and 2. Multiply matching entries and add. The dot product is 22.5 + 0 + 6 = 28.5. The profile length is the square root of 30.25, or 5.5. The film length is the square root of 29. Dividing 28.5 by both lengths gives approximately 0.962.
#
# At a personal weight of 60%, Silent platform gets 0.6 × 0.962 + 0.4 × 0.125 = 0.6272. Lucky goal gets 0.6 × 0.569 + 0.4 × 1 = 0.7414. The stronger taste match loses because only one person voted for it.
#
# **Pause and check.** Try 80% in the browser before rerunning the notebook. Which title leads this pair? Silent platform now has about 0.795 and Lucky goal about 0.655. Check the full ranking too. A pairwise win does not guarantee first place among six titles.
#
# When comparing two policies, keep the list length fixed. A longer list can capture more later choices simply by using more space. A useful second measure is the average distance between pairs of recommended titles. Would you accept fewer hits if the club reached more distinct tastes?

# %%
# ## Independent investigation
# Compare a comedy fan with a suspense fan. Remove seen films, produce three suggestions each and explain one repeated title. Simulate a new film with no votes. Propose a measure of diversity alongside hit rate.

# %%
# [Open practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x01-film-recommendations/practice.ipynb) · [More workshops](https://businessanalyticslab.github.io/mlpa/#advanced)
