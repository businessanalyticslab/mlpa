# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#P03) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p03-functions-and-tests/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p03-functions-and-tests/lesson.py)
#
# # Can two discounts be combined?
#
# **P03 · Control flow and functions**
#
# A shop promises 10% off baskets of at least ₹1,000 and a further ₹80 for members. The bill cannot go below zero. Write one consistent rule for all cashiers.

# %%
# ## Turn a policy into a sequence of decisions
#
# A cashier must answer three questions in order. Is the basket valid? Is the percentage offer earned? Is the customer a member? Try this trace before looking at code.
#
# | Point in the calculation | Value of total | Value of due |
# |---|---:|---:|
# | A member brings a ₹1,200 basket | 1,200 | 1,200 |
# | After the percentage offer | 1,200 | 1,080 |
# | After the member benefit | 1,200 | 1,000 |
#
# Preserving the original total matters because eligibility refers to what was purchased. Changing that input while computing the discount can make a customer fail an eligibility test they had already passed.
#
# ### Learn to read a function call
#
# `def` introduces a named procedure. The names between parentheses are parameters. When you call `bill(1200, True)`, the function receives these two values for this call. A default such as `member=False` saves you from specifying the ordinary case. Variables created inside the function are local. A new call starts its own calculation.
#
# `return` ends the call and hands a value to the caller. `print` merely displays something. If a function only prints a bill, another function cannot use that displayed number as the amount payable. It receives `None` without an explicit return.
#
# **Debug a boundary.** Indenting the membership deduction inside the percentage block would deny membership benefits to a ₹500 basket. An ordinary member with that basket should pay ₹420. Test this case and an invalid negative input separately. A negative input should raise a clear exception, since a refund follows different rules.

# %%
# ## 01 / Translate a promise
# A comparison produces True or False. The colon opens an indented block. The ≥ boundary matters for customers spending exactly ₹1,000.

# %%
basket = 1000
print(basket >= 1000, basket > 1000)
if basket >= 1000:
    print("Eligible for 10%")

# %%
# ### Specify a policy before coding
#
# |Basket (₹)|Member?|Expected bill (₹)|
# |---|---|---|
# |999|No|999|
# |1,000|No|900|
# |1,000|Yes|820|
# |50|Yes|0|
#
# These are acceptance tests. If the owner changes the order of discounts, rewrite expected results before editing the function.

# %%
# ## 02 / Package the rule
# A function accepts parameters and returns a value to its caller. Two independent if statements allow both discounts. An elif would skip the second test after a successful first one.

# %%
def bill(total, member=False):
    if total < 0:
        raise ValueError("Use the returns workflow")
    due = total
    if total >= 1000:
        due = total * .9
    if member:
        due -= 80
    return round(max(due, 0), 2)

for total in [50,999,1000,1200]:
    print(total, bill(total), bill(total, True))

# %%
# A ₹1,000 member pays ₹820. The same order with ₹80 subtracted first and a percentage applied to the remaining ₹920 would cost ₹828 if eligibility were fixed. State the order explicitly.
# ## 03 / Test the edges
# An assertion stops execution when its condition fails. Test both sides of the threshold and the floor. Use integer paise or decimal arithmetic for production billing.

# %%
assert bill(999) == 999
assert bill(1000,True) == 820
assert bill(50,True) == 0
print("Three checks passed")
import matplotlib.pyplot as plt
values = list(range(900,1101))
plt.plot(values,[bill(v,True) for v in values])
plt.xlabel("Basket (INR)")
plt.ylabel("Member pays (INR)")
plt.title("A bigger basket can produce a smaller bill")
plt.show()

# %%
# A member pays ₹919 at ₹999 but ₹820 at ₹1,000. Discuss whether the shop expects customers to add cheap items to cross the threshold.

# %%
# ## In class · 15 minutes
# Replace stacking with the single larger discount. Write a new function and three assertions. At ₹1,000 compare the two policies for a member. Include a basket below ₹80.
#
# **Exit question** · Which condition includes exactly ₹1,000? Choose between “total >= 1000” and “total > 1000”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p03-functions-and-tests/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
