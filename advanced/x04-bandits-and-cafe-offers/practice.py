# Python cell script · X04 · Exploration and exploitation
# https://businessanalyticslab.github.io/mlpa/guides/X04.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/X04.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x04-bandits-and-cafe-offers/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x04-bandits-and-cafe-offers/practice.ipynb)
#
# # Practice · Which café special should we try next?
#
# **X04 · Exploration and exploitation**
#
# The café can display one offer per visitor. Learn from feedback while balancing immediate contribution against information for tomorrow. Start after M05.
#
# Run the setup below to create the self-contained simulated sample. No account or API key is needed for the data.

# %%
import numpy as np
import matplotlib.pyplot as plt
names = ["Chai","Wrap","Cold brew"]
margin = np.array([18.,45.,60.])
chance = np.array([.55,.30,.20])
print("Expected INR per display",margin*chance)

# ## Your assignment
# Shorten the day to 50 visitors, then raise cold brew acceptance to 0.28. Compare at least 30 seeds with identical environments across policies. Give the owner a reason to keep some exploration even when a winner seems clear.
# ### Reproduce the reference method first
# The next cells restore the lesson model so you can work independently. Start your changes below them.

# %%
def simulate(epsilon,seed,n=500):
    env = np.random.default_rng(seed)
    policy = np.random.default_rng(seed+5000)
    potential = env.random((n,3)) < chance
    counts, estimate = np.zeros(3),np.zeros(3)
    best = (chance*margin).max()
    rewards,regret = [],[]
    for t in range(n):
        if t<3:
            arm = t
        elif policy.random()<epsilon:
            arm = policy.integers(3)
        else:
            arm = policy.choice(np.flatnonzero(estimate==estimate.max()))
        reward = margin[arm]*potential[t,arm]
        counts[arm] += 1
        estimate[arm] += (reward-estimate[arm])/counts[arm]
        rewards.append(reward)
        regret.append(best-chance[arm]*margin[arm])
    return np.sum(rewards),np.cumsum(regret),counts
print("Counts",simulate(.1,50)[2])

# ### Change one assumption
# Save your original result and compare against it.

# %%
# Choose two exploration rates.
chance[2] = .28
print(margin*chance)

# **Submit** a comparison table, a supporting figure and a decision in 100 words. Award two marks for correct implementation, one for using the same evaluation cases, one for interpretation and one for recognising a limitation.
# [Open lesson in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x04-bandits-and-cafe-offers/lesson.ipynb) · [More workshops](https://businessanalyticslab.github.io/mlpa/#advanced)
