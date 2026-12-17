# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#X04) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x04-bandits-and-cafe-offers/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/advanced/x04-bandits-and-cafe-offers/lesson.py)
#
# # Which café special should we try next?
#
# **X04 · Exploration and exploitation**
#
# The café can display one offer per visitor. Learn from feedback while balancing immediate contribution against information for tomorrow. Start after M05.
#
# Run the setup below to create the self-contained simulated sample. No account or API key is needed for the data.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/X04.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#x04)

# %%
import numpy as np
import matplotlib.pyplot as plt
names = ["Chai","Wrap","Cold brew"]
margin = np.array([18.,45.,60.])
chance = np.array([.55,.30,.20])
print("Expected INR per display",margin*chance)

# %%
# ## 01 / Separate sales from contribution
#
# All probabilities are invented for a simulator. A customer accepts or declines the displayed item. Chai has the highest conversion rate but pays little per sale. A wrap earns ₹45 on 30% of displays, giving ₹13.50 on average. The learner gets to observe only one realised reward, zero or the margin. The probabilities are hidden from its decision rule.
#
# A multi-armed bandit has actions, rewards and repeated choices. **Exploitation** uses the best current estimate. **Exploration** tries an alternative that might be better. Here the choice does not affect tomorrow’s customers. A full reinforcement learning problem can include changing state and delayed consequences.
# ## 02 / Update an average without storing every sale
#
# After n displays, update the previous average by adding (new reward − previous average) / n. Three previous rewards averaging ₹15 followed by ₹45 yield ₹22.50. Start by trying each offer once. After that, with probability epsilon choose uniformly at random, otherwise choose the current leader.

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

# %%
# ## 03 / Compare decisions across repeated days
#
# Expected regret for one display is the best possible expected margin minus the expected margin of the chosen action. Only the simulator knows these values. Actual sales are noisy. Compare several policies facing the same simulated visitors across 40 seeds.

# %%
for epsilon in [0,.1,.3,1]:
    runs = [simulate(epsilon,s) for s in range(40)]
    curves = np.array([r[1] for r in runs])
    print(epsilon,"mean INR",round(np.mean([r[0] for r in runs])),
          "regret quartiles",np.percentile(curves[:,-1],[25,50,75]).round())
    plt.plot(curves.mean(axis=0),label=str(epsilon))
plt.xlabel("Visitors")
plt.ylabel("Cumulative expected regret (INR)")
plt.legend(title="Epsilon")
plt.show()

# %%
# A lucky first sale can trap a greedy policy. Permanent exploration keeps spending some displays on weaker actions. A result at 500 visitors need not hold at 50. In a real café, track stockouts and waiting times alongside sales. Do not use personal attributes to ration service.

# %%
# ### Price the information in one more trial
#
# The expected contributions are ₹9.90, ₹13.50 and ₹12.00. Imagine the wrap is already leading. A random draw gives each item one chance in three, so its expected contribution is (9.90 + 13.50 + 12.00) ÷ 3 = ₹11.80. Exploration costs ₹1.70 per random draw in this special situation. With epsilon 0.1 that is ₹0.17 per decision on average. If the current leader is wrong, exploration may improve both current and later decisions.
#
# **Pause and check.** After the three initial trials, what is the probability of displaying the leader when epsilon is 0.1 and there are no ties? The policy deliberately selects it 90% of the time. In the remaining 10%, a third of random draws select it too. The total is about 93.33%. Counting every appearance of the leader as exploitation therefore overstates how often the policy chose greedily.
#
# Regret here is an opportunity cost calculated from known probabilities in a simulation. It cannot be read from the till. A real owner observes revenue for the chosen offer and has no receipt showing what would have happened under the alternatives. Keep a record of the selection rule alongside the sale.

# %%
# ## Independent investigation
# Shorten the day to 50 visitors, then raise cold brew acceptance to 0.28. Compare at least 30 seeds with identical environments across policies. Give the owner a reason to keep some exploration even when a winner seems clear.

# %%
# [Open practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x04-bandits-and-cafe-offers/practice.ipynb) · [More workshops](https://businessanalyticslab.github.io/mlpa/#advanced)
