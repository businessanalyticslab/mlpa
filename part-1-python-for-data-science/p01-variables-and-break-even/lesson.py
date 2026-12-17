# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#P01) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p01-variables-and-break-even/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p01-variables-and-break-even/lesson.py)
#
# # Can the festival café break even?
#
# **P01 · Variables and arithmetic**
#
# Rent costs ₹1,800 for one afternoon. You can sell at most 100 drinks. Decide whether to book the stall. Start here even if you have never programmed before.
#
# ![Customers wait at the campus lime soda stall while one visitor walks away.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/illustrations/cafe.png)

# %%
# ## Before you run the till
#
# A program is a set of instructions you can repeat with different inputs. Keep the givens, the calculation and the decision separate. If a supplier changes the price of lime, you should be able to change one number and calculate the entire budget again.
#
# **Read the symbols aloud.** In `price = 40`, Python gives the name on the left the value on the right. In `price == 40`, Python asks a question with a True or False answer. The text `"40"` looks like a number but adding two copies joins them into `"4040"`. Use `int("40")` for a whole number or `float("40.50")` for a decimal. The hash sign begins a comment that Python ignores.
#
# ### Trace the state of the notebook
#
# Imagine you have already run `margin = price - cost`. Now run only `price = 35`. The stored margin still says 22. A notebook remembers the result of an earlier calculation. It has no automatic dependency tracking like a spreadsheet. Rerun the margin and profit cells after any change, then restart and run all to confirm the notebook works without leftover values.
#
# Multiplication and division happen before addition and subtraction. With 10 orders, `10 * price - cost` deducts ingredients once. `10 * (price - cost)` deducts ingredients ten times. Write both on paper before using Python.
#
# **Check yourself.** With a price of ₹40 and a unit cost of ₹18, which expression overstates contribution, and by how much?
#
# **Check your reasoning.** The first gives ₹382 and the second gives ₹220. Nine missed ingredient charges explain the ₹162 gap. If your output differs, inspect the current values with `print(price, cost)`.

# %%
# ## 01 / Run your first cell
# In Colab click the triangle beside the code or press Shift+Enter. In Spyder open the script and press F5. Python reads from top to bottom. The equals sign stores the result on the right under a name on the left. Quotation marks mark text. Numbers without quotes can participate in arithmetic.

# %%
item = "Lime soda"
fixed = 1800
price = 40
cost = 18
margin = price - cost
print(item, margin, type(price), type(item))

# %%
# ### Read the units before using the formula
#
# |Quantity|Per cup (₹)|For 20 cups (₹)|
# |---|---|---|
# |Price|40|800|
# |Ingredients|18|360|
# |Available towards rent|22|440|
#
# The ₹1,800 rent stays fixed. Selling 20 cups leaves ₹1,360 of rent to recover. Try exchanging the two price numbers and predict the sign of profit.

# %%
# ## 02 / Cover the rent
# Each cup contributes ₹22 after ingredients. At q cups, profit in rupees is q × (price − cost) − rent. Break-even is the smallest whole quantity with non-negative profit. Division gives a fraction. Rounding down here would leave a loss.

# %%
import math
needed = math.ceil(fixed / margin)
print("Exact ratio", fixed / margin)
print("Cups", needed, "Profit", needed * margin - fixed)
print("One fewer", (needed - 1) * margin - fixed)

# %%
# At 81 cups you lose ₹18. At 82 you keep ₹4. If cost reaches price, division by zero raises an error. With a negative margin each sale increases the loss.
# ## 03 / Stress the price
# The plotting library draws a straight line between two endpoints because every additional cup adds the same amount. The horizontal line marks zero profit.

# %%
import matplotlib.pyplot as plt
plt.plot([0,100],[-fixed,100*margin-fixed], lw=3)
plt.axhline(0,color="grey",ls="--")
plt.scatter(needed, needed*margin-fixed,color="#D55E00",s=90)
plt.xlabel("Cups sold")
plt.ylabel("Profit (INR)")
plt.title("Rent is recovered on cup 82 at the original price")
plt.show()

# %%
# Change price to 35 and run from the top. The new margin is ₹17. Even 100 cups leave a ₹100 loss. Editing a cell alone leaves the old values in memory until you run it.

# %%
# ## In class · 15 minutes
# A competitor sets a ₹38 price ceiling. With 90 customers and cost ₹19, calculate the largest rent you could accept. Demonstrate what happens ₹1 above the limit. Then test a ₹2 cost increase.
#
# **Exit question** · Why must 81.82 be rounded up? Choose between “The next whole cup covers rent” and “Nearest integer always works”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p01-variables-and-break-even/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
