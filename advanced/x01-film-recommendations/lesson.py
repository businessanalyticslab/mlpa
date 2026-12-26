# Python cell script · X01 · Recommendation systems
# https://businessanalyticslab.github.io/mlpa/guides/X01.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/X01.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x01-film-recommendations/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x01-film-recommendations/practice.ipynb)
# # X01 · Recommendation systems
#
# ### Stock the first recommendation shelf
#
# A streaming service has one space left. One film scores 0.9 for personal taste and 0.3 for popularity. A second scores 0.5 and 0.8. Does the winner change as personalisation increases?

# %%
for weight in [0.2, 0.8]:
    print(
        weight,
        round(weight * 0.9 + (1 - weight) * 0.3, 2),
        round(weight * 0.5 + (1 - weight) * 0.8, 2),
    )

# The second film leads 0.74 to 0.42 at low personalisation. At high personalisation the first leads 0.78 to 0.56. The underlying films have not changed.
#
# **Check yourself.** What happens when there is no viewing history?
#
# **Reasoning.** Start with an appropriate popular list or ask for a few preferences. Measure subsequent choices before increasing personalisation.
# ![Do we know the viewer’s taste? No — Start with a choice. Yes — Rank unseen films.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/X01.png)
# ### The business decision
#
# The campus film club has one screen and a new member with no viewing history. Build a short list from preferences and compare it with a popularity rule. Start after M06 and M10.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/X01.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#x01)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Try the final task before opening the worked answers or comparing your approach with a partner.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x01-film-recommendations/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/advanced/x01-film-recommendations/lesson.py)
# ## 01 · Describe a film and a viewer
#
# The table contains fictional films. Three editorial scores from zero to five describe each film. Votes give an independent signal of popularity. A **content-based** system matches items to the attributes a viewer likes. A **collaborative** system instead looks for patterns in interactions, such as other members who attended the same screenings. Neither automatically knows how a new visitor feels.
#
# Our viewer liked Night train and The last ferry. Average their vectors to make a profile. A large dot product rewards alignment but can also reward large numbers. Cosine similarity divides by both vector lengths. Identical directions give one, even if one vector is longer. Perpendicular directions give zero. A zero vector has no direction, so define a fallback.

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
from sklearn.metrics.pairwise import cosine_similarity
attrs = movies[["suspense","humour","drama"]]
seen = ["Night train","The last ferry"]
profile = attrs.loc[seen].mean().to_numpy()
similarity = cosine_similarity(attrs,[profile])[:,0]
rank = pd.DataFrame({"similarity":similarity,"popularity":movies.votes/movies.votes.max()})
rank = rank.drop(seen)
print("Profile",profile)
print(rank.sort_values("similarity",ascending=False).round(3))

# ## 02 · Decide how much to personalise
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

# ### Work out a ranking by hand
#
# Take the two films already watched. Their average suspense is (5 + 4) ÷ 2 = 4.5. Average humour is 1 and average drama is 3. For Silent platform the corresponding values are 5, 0 and 2. Multiply matching entries and add. The dot product is 22.5 + 0 + 6 = 28.5. The profile length is the square root of 30.25, or 5.5. The film length is the square root of 29. Dividing 28.5 by both lengths gives approximately 0.962.
#
# At a personal weight of 60%, Silent platform gets 0.6 × 0.962 + 0.4 × 0.125 = 0.6272. Lucky goal gets 0.6 × 0.569 + 0.4 × 1 = 0.7414. The stronger taste match loses because only one person voted for it.
#
# **Pause and check.** Try 80% in the browser before rerunning the notebook. Which title leads this pair? Silent platform now has about 0.795 and Lucky goal about 0.655. Check the full ranking too. A pairwise win does not guarantee first place among six titles.
#
# When comparing two policies, keep the list length fixed. A longer list can capture more later choices simply by using more space. A useful second measure is the average distance between pairs of recommended titles. Would you accept fewer hits if the club reached more distinct tastes?
# ## 03 · Test on a later choice
#
# Imagine that the viewer subsequently picked Silent platform. That choice was excluded from the profile. A hit at three means the chosen film appeared among the three recommendations. Reciprocal rank rewards an earlier position. Second earns one half. Tenth earns one tenth.

# %%
for weight in [0,.6,1]:
    order = blend(weight).sort_values(ascending=False,kind="stable").index.tolist()
    position = order.index("Silent platform")+1
    print(weight,order[:3],"Hit",position<=3,"Reciprocal rank",round(1/position,3))

# One viewer is a demonstration. Test across many people with earlier interactions for fitting and later interactions for evaluation. An unshown film is not a dislike. Exposure can make popular films appear increasingly attractive.
#
# **Cold start.** Ask a new member to choose between a tense mystery and a light comedy. If they decline, show a varied shortlist. A new film can use its attributes immediately even before votes arrive.
# ## 04 · Build a shelf for a new customer
#
# A new member has no history. A popularity list solves the immediate problem but can repeatedly give the best places to the same titles. Ask for a favourite first. Here we simulate two people who choose different examples. Each profile is the average of the titles selected. We remove the examples so the service recommends a new film.

# %%
profiles = {
    "Suspense": ["Night train", "The last ferry"],
    "Comedy": ["Lucky goal", "Open wicket"],
}
personal = pd.DataFrame(index=movies.index)
for person, watched in profiles.items():
    query = attrs.loc[watched].mean().to_numpy()
    personal[person] = cosine_similarity(attrs, [query])[:, 0]
    personal.loc[watched, person] = np.nan
personal.plot.barh(color=["#00746a", "#494494"], figsize=(8, 4))
plt.xlabel("Similarity to the selected examples")
plt.tight_layout()
plt.show()
print(personal.idxmax())

# A missing bar is a film already seen. Compare the highest remaining titles for the two viewers. If one film is close to both profiles it could work for a shared screening. A missing history needs a separate policy, since there is no meaningful average of zero choices.
#
# **Check yourself.** What if a viewer declines to supply a preference?
#
# **Reasoning.** Use a disclosed default such as a varied popular list. Record which items were actually shown before interpreting clicks.
# ## 05 · Measure the cost of similar choices
#
# Three individually relevant titles can make a repetitive shelf. Calculate the average dissimilarity between different pairs in the top three. A value of zero would mean that all three point in the same direction in our feature space. We compare this with the shelf’s mean match to the viewer. The numbers describe the composition of the slate, not actual satisfaction.

# %%
def shelf(weight):
    titles = blend(weight).nlargest(3).index
    sim = cosine_similarity(attrs.loc[titles])
    variety = 1 - sim[np.triu_indices(3, 1)].mean()
    return ", ".join(titles), rank.loc[titles, "similarity"].mean(), variety


print(
    pd.DataFrame(
        [shelf(w) for w in [0, 0.3, 0.6, 1]],
        columns=["Titles", "Relevance", "Variety"],
        index=[0, 0.3, 0.6, 1],
    ).round(3)
)

# A change in weight can leave the same three films in place. The shelf changes only when the ordering crosses a boundary. Test a broader choice set with comparable audiences and monitor both completed viewings and exposure for less familiar titles.
#
# **Check yourself.** If all three recommendations are nearly identical, does a hit prove the shelf was ideal?
#
# **Reasoning.** One success leaves the value of the other two spaces unanswered. Compare repeat viewing and diversity under a controlled alternative.
# ## 06 · Independent investigation
#
# Compare a comedy fan with a suspense fan. Remove seen films, produce three suggestions each and explain one repeated title. Simulate a new film with no votes. Propose a measure of diversity alongside hit rate.
#
# **Hand in** a comparison table, one annotated picture, your decision and one condition that would change it. Include a small calculation a partner can reproduce by hand.
