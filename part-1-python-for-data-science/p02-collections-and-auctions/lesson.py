# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#P02) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p02-collections-and-auctions/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p02-collections-and-auctions/lesson.py)
#
# # Who won the auction?
#
# **P02 · Lists, sets and dictionaries**
#
# Four bids arrive at a charity auction. The host thinks there are four bidders. Recover each person’s highest bid and report any tie. You need variables from P01.

# %%
# ## How should the auction remember a bid?
#
# Think of the auctioneer reading a message aloud. The name and amount belong together. That pair is a **tuple**. A chronological list of these pairs records what happened. A dictionary answers a different question quickly, such as “What is Ravi’s best offer?” A set of names answers “How many distinct people are here?” You can derive those summaries from events. You cannot reconstruct the original events from a set.
#
# | Operation | Read it as | Watch out for |
# |---|---|---|
# | `bids[1]` | Second event | Indexing starts at zero |
# | `bids[1][0]` | Name on the second event | The second index enters the tuple |
# | `bids[-2:]` | Last two events | Slicing returns a new list |
# | `bids.append(("Ravi", 750))` | Add an event | This changes the existing list |
#
# ### Decode a loop before the shorthand
#
# `for name, amount in bids` takes one pair at a time and assigns its two values to two variables. The lines indented below it run once per pair. In a list comprehension such as `[amount for name, amount in bids]`, the expression at the front tells Python what to save after each pass. Try reading the part after “for” first.
#
# A string method creates a cleaned value. The raw spelling survives in the source list. Sorting with `key=lambda pair: pair[1]` gives Python a tiny function whose answer is the field to compare. Sorting entire tuples without this instruction compares names first.
#
# **Self-check.** Two “Asha” accounts have different customer numbers. Would trimming the name and keeping only the higher bid be valid? No. Normalise spelling for display, but use the customer number as the key when identity matters.

# %%
# ## 01 / Preserve the evidence
# A list keeps order. Each tuple pairs a name with a rupee bid. Index 0 means the first entry and −1 the last. A slice stops just before its second index.

# %%
bids = [(" Asha",500), ("Neel",620), ("asha",700), ("Ravi",650)]
print(bids[0], bids[-1], bids[1:3])
print(bids[0][1])

# %%
# ### Track a changing record
#
# |Event|Key|Best so far (₹)|
# |---|---|---|
# |First Asha bid|asha|500|
# |Second Asha bid|asha|700|
# |Hypothetical later bid|asha|700|
#
# Suppose the last bid was ₹550. A running maximum keeps the ₹700 record. A blind update would overwrite it.

# %%
# ## 02 / Decide what counts as the same bidder
# A set retains distinct values. Strip outer spaces and fold case before counting. Two people can still share a name, so a real auction would need bidder IDs.

# %%
names = [name.strip().casefold() for name, amount in bids]
print(names)
print("Unique bidders", len(set(names)))

# %%
# The expression inside the brackets creates one cleaned string per pair. The result keeps all four events for audit.
# ## 03 / Rank without losing the winning bid
# A dictionary associates a unique key with a value. Each iteration visits a pair. For positive bids, zero is a safe starting value. Taking the maximum prevents a later lower bid from replacing an earlier one.

# %%
best = {}
for name, amount in bids:
    key = name.strip().casefold()
    best[key] = max(best.get(key, 0), amount)
ranking = sorted(best.items(), key=lambda pair: pair[1], reverse=True)
print(ranking)
winners = [key for key in best if best[key] == max(best.values())]
print("Winners", winners)

# %%
# The sorting key extracts the amount. Returning every name at the maximum avoids a silent tie-break.

# %%
import matplotlib.pyplot as plt
plt.barh(list(best),list(best.values()), color="#006B62")
plt.xlabel("Best bid (INR)")
plt.title("Four bid events produce three contenders")
plt.show()

# %%
# Asha wins at ₹700. Append a bid of ₹600 from Asha. Predict which answer would change if you used simple assignment instead of max.

# %%
# ## In class · 15 minutes
# Add a ₹700 bid from Ravi followed by ₹550 from Asha. Return all tied winners. Propose a fair tie rule and show that reversing the input leaves the winning amount unchanged.
#
# **Exit question** · Which structure preserves every bid in arrival order? Choose between “List of pairs” and “Set of names”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p02-collections-and-auctions/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
