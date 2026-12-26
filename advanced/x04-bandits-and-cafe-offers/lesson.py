# Python cell script · X04 · Exploration and exploitation
# https://businessanalyticslab.github.io/mlpa/guides/X04.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/X04.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x04-bandits-and-cafe-offers/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x04-bandits-and-cafe-offers/practice.ipynb)
# # X04 · Exploration and exploitation
#
# ### Which special earns more?
#
# A café can display one offer. Chai earns ₹18 when accepted, a wrap ₹45 and cold brew ₹60. Assume acceptance rates of 55%, 30% and 20%. Which offer should the board favour?

# %%
for item, margin, rate in [
    ("Chai", 18, 0.55),
    ("Wrap", 45, 0.30),
    ("Cold brew", 60, 0.20),
]:
    print(item, round(margin * rate, 2))

# The wrap leads at ₹13.50 expected contribution per display. The most popular item and the highest margin item both lose. The real desk must estimate acceptance from feedback.
#
# **Check yourself.** Why ever display an offer that currently looks worse?
#
# **Reasoning.** Small samples can mislead. A few planned trials can reveal a better option while enough customers remain to benefit.
# ![Is this an exploration round? Yes — Sample an offer. No — Show the current leader.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/X04.png)
# ### The business decision
#
# The café can display one offer per visitor. Learn from feedback while balancing immediate contribution against information for tomorrow. Start after M05.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/X04.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#x04)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Try the final task before opening the worked answers or comparing your approach with a partner.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x04-bandits-and-cafe-offers/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/advanced/x04-bandits-and-cafe-offers/lesson.py)
# ## 01 · Separate sales from contribution
#
# All probabilities are invented for a simulator. A customer accepts or declines the displayed item. Chai has the highest conversion rate but pays little per sale. A wrap earns ₹45 on 30% of displays, giving ₹13.50 on average. The learner gets to observe only one realised reward, zero or the margin. The probabilities are hidden from its decision rule.
#
# A multi-armed bandit has actions, rewards and repeated choices. **Exploitation** uses the best current estimate. **Exploration** tries an alternative that might be better. Here the choice does not affect tomorrow’s customers. A full reinforcement learning problem can include changing state and delayed consequences.

# %%
import numpy as np
import matplotlib.pyplot as plt
names = ["Chai","Wrap","Cold brew"]
margin = np.array([18.,45.,60.])
chance = np.array([.55,.30,.20])
print("Expected INR per display",margin*chance)

# ## 02 · Update an average without storing every sale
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

# ### Price the information in one more trial
#
# The expected contributions are ₹9.90, ₹13.50 and ₹12.00. Imagine the wrap is already leading. A random draw gives each item one chance in three, so its expected contribution is (9.90 + 13.50 + 12.00) ÷ 3 = ₹11.80. Exploration costs ₹1.70 per random draw in this special situation. With epsilon 0.1 that is ₹0.17 per decision on average. If the current leader is wrong, exploration may improve both current and later decisions.
#
# **Pause and check.** After the three initial trials, what is the probability of displaying the leader when epsilon is 0.1 and there are no ties? The policy deliberately selects it 90% of the time. In the remaining 10%, a third of random draws select it too. The total is about 93.33%. Counting every appearance of the leader as exploitation therefore overstates how often the policy chose greedily.
#
# Regret here is an opportunity cost calculated from known probabilities in a simulation. It cannot be read from the till. A real owner observes revenue for the chosen offer and has no receipt showing what would have happened under the alternatives. Keep a record of the selection rule alongside the sale.
# ## 03 · Compare decisions across repeated days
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

# A lucky first sale can trap a greedy policy. Permanent exploration keeps spending some displays on weaker actions. A result at 500 visitors need not hold at 50. In a real café, track stockouts and waiting times alongside sales. Do not use personal attributes to ration service.
# ## 04 · How long does the café have to learn?
#
# Exploration uses displays that could have gone to the current leader. A kiosk with fifty visitors left has less time to benefit from learning than one with five hundred. Repeat the simulated trading session across the same forty random seeds for each policy. Compare contribution per visitor so different lengths have a common unit.

# %%
for horizon in [50, 500]:
    totals = []
    for eps in [0, 0.1, 0.3, 1]:
        totals.append(
            np.mean(
                [
                    simulate(eps, seed, horizon)[0] / horizon
                    for seed in range(40)
                ]
            )
        )
    print(horizon, np.round(totals, 2))
    plt.plot(
        [0, 0.1, 0.3, 1], totals, "o-", label=str(horizon) + " visitors"
    )
plt.legend()
plt.xlabel("Exploration probability")
plt.ylabel("Mean INR per display")
plt.show()

# A noisy first sale can influence many later choices. Compare the greedy policy with occasional exploration before considering full randomisation. Simulated acceptance rates are fixed. If lunch demand changes after a lecture, a policy that remembers every observation equally may react slowly.
#
# **Check yourself.** How could a manager recognise stale learning?
#
# **Reasoning.** Review recent acceptance and contribution by time of day and offer. Keep a comparison policy so a change in traffic is visible.
# ## 05 · When today’s offer changes tomorrow
#
# In the bandit example each customer starts fresh. Now suppose the café has one wrap left. Selling it changes the next choice. The state is stock, the action is the offer and the reward is contribution. A Q-value combines the immediate reward with the discounted value of the best remaining choice. This tiny update uses two possible actions and a single observed reward.

# %%
old_q = 20
rate = 0.25
discount = 0.9
reward = 18
for stock, next_values in [("Wrap available", [10, 35]), ("No wrap", [10])]:
    target = reward + discount * max(next_values)
    updated = old_q + rate * (target - old_q)
    print(stock, "target", target, "updated estimate", round(updated, 2))

# When a wrap remains, the next opportunity is worth more. The update moves a quarter of the way from the old estimate toward the new target. A complete policy would need repeated state transitions, stock records and an explicit end of day. This example teaches the update, without claiming to fit such a policy.
#
# **Check yourself.** What happens after the very last customer?
#
# **Reasoning.** There is no next sale, so the continuation term is zero. Include any disposal or salvage value in the terminal reward.
# ## 06 · Independent investigation
#
# Shorten the day to 50 visitors, then raise cold brew acceptance to 0.28. Compare at least 30 seeds with identical environments across policies. Give the owner a reason to keep some exploration even when a winner seems clear.
#
# **Hand in** a comparison table, one annotated picture, your decision and one condition that would change it. Include a small calculation a partner can reproduce by hand.
