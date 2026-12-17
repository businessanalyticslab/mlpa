# %%
# [Interactive lab](https://businessanalyticslab.github.io/mlpa/#P05/lesson) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p05-pandas-and-contribution/lesson.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p05-pandas-and-contribution/lesson.py) · [Course index](https://businessanalyticslab.github.io/mlpa/)
#
# **Running this notebook** · In Colab, save a copy in Drive and run from the top. GitHub shows saved results. Follow the interactive lab link to experiment without Python.

# %%
# **Data** · [Download the simulated cafe ledger](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/cafe.csv). The setup below recreates the data offline. To load the published version instead, replace the setup for this table with the following line after importing pandas.
#
# ```python
# sales = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/cafe.csv")
# ```

# %%
# # The bestseller trap
#
# **P05 · Python for data science · 45 min**
# You run a campus café. Tomorrow's menu board has room for one item. The cashier votes for the biggest seller. The chef disagrees. What would you check before choosing?
#
# **You need** basic arithmetic and variables. Learn to read a CSV, calculate a new column and defend a ranking. Work through the ticket, the full ledger and a cost shock. All café figures are simulated for this exercise.

# %%
# ## From a receipt to a DataFrame
#
# The cashier remembers individual orders. The owner wants an item ranking. To move between them, establish the **grain**, meaning what one row represents. Two lines with order 101 indicate a basket with two different products. The line count, the number of distinct receipts and the number of individual products sold answer different questions.
#
# Think of a DataFrame as columns sharing an index. Selecting `sales["qty"]` gives a labelled one-dimensional Series. Selecting `sales[["qty"]]` keeps a two-dimensional table. The inner brackets form a list of requested names. A comparison such as `sales["qty"] >= 3` returns a Boolean for every line. Use those results inside `sales.loc[mask, ["item", "qty"]]` to inspect only qualifying lines.
#
# ### A safe order of operations
#
# 1. Check `sales.shape`, then `sales.dtypes`. A currency column containing a rupee symbol may have been read as text.
# 2. Derive line totals while both price and quantity are still attached to the right product.
# 3. Group by the decision unit, here the item. Choose a separate operation for each column. Quantities add, unit prices usually do not.
# 4. Compare the sum of grouped totals with the line-level total. Check one receipt manually too.
#
# **Check yourself.** Two cold brews sell for ₹100 each and a third sells for ₹70. If the first two share one line, the two line prices average ₹85. The effective selling price is ₹270 divided by three units, or ₹90. Grouping early can erase the quantities needed to calculate that weighted average.

# %%
# ## 01 / Read one ticket
#
# A row is one item on an order. An order can have several rows. Prices are actual selling prices in rupees and costs are per unit. We will reconstruct the same small CSV in memory so this runs even offline. The file is also in the data folder.

# %%
from io import StringIO
import pandas as pd
import matplotlib.pyplot as plt

ticket_csv = """order,item,qty,price,cost,minutes
101,Chai,3,30,12,1
101,Wrap,1,120,75,4
102,Cold brew,2,100,40,2
103,Chai,5,30,12,1
104,Wrap,4,120,75,4
105,Chai,4,30,12,1
106,Cold brew,3,100,40,2
107,Wrap,2,120,75,4
108,Chai,3,30,12,1
109,Cold brew,1,100,40,2"""
sales = pd.read_csv(StringIO(ticket_csv))
print(sales.head().to_string(index=False))

# %%
# `read_csv` turns comma-separated text into a DataFrame, a table with named columns. `head()` shows the first five rows. Notice that 101 appears twice. Deleting repeated order numbers would erase a legitimate sale.
#
# **Predict** · On the first line the cashier collects ₹90. How much remains after paying for the ingredients?
#
# ## 02 / Follow the money
#
# Revenue = quantity × selling price. Variable cost changes with the number of items sold. **Contribution** is what remains after those costs, available to cover fixed costs such as rent. We still need fixed costs to calculate profit.

# %%
sales["revenue"] = sales["qty"] * sales["price"]
sales["expense"] = sales["qty"] * sales["cost"]
sales["contribution"] = sales["revenue"] - sales["expense"]
print(sales.loc[:2, ["item", "qty", "revenue", "expense", "contribution"]].to_string(index=False))

# %%
# The first three cups contribute ₹54. A column expression applies that same calculation to every row. Multiplying total quantity by the sum of prices would mix unrelated products.
#
# ## 03 / Which ranking would you trust?
#
# `groupby` gathers all lines for the same item. The list selects the quantities worth adding. Summing unit prices would tell us very little.

# %%
columns = ["qty", "revenue", "expense", "contribution"]
menu = sales.groupby("item")[columns].sum()
assert menu["contribution"].sum() == sales["contribution"].sum()
print(menu.sort_values("qty", ascending=False))
print("Total contribution (INR)", menu["contribution"].sum())

# %%
# Chai wins on units, wraps on revenue and cold brew on contribution. The assertion checks that grouping preserved the total. It cannot tell us whether a ticket was missing in the original file.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharex=True)
for ax, key in zip(axes, ["revenue", "contribution"]):
    bars = ax.barh(menu.index, menu[key], color=["#0072B2" if v < menu[key].max() else "#006B62" for v in menu[key]])
    ax.bar_label(bars, padding=4)
    ax.set(title=key.title() + " (INR)", xlim=(0, 950))
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("The sales leader loses its lead after costs", weight="bold")
plt.tight_layout()
plt.show()

# %%
# ## 04 / The supplier calls
#
# Cold brew costs ₹40 per cup to make. The wrap contributes ₹315 across seven sales. For six cold brews to match that, each must contribute ₹52.50. That leaves **₹47.50** for cost. Predict the winner at ₹50, then change the value and rerun.

# %%
new_cost = 50
scenario = menu["contribution"].copy()
scenario.loc["Cold brew"] = 6 * (100 - new_cost)
print(pd.DataFrame({"original_INR": menu["contribution"], "revised_INR": scenario}))

# %%
# At ₹50 the wraps lead by ₹15. This comparison holds quantities fixed. A board promotion might change demand or displace another sale.
#
# ## 05 / Pitch the lunch special
#
# **Pairs · 12 minutes.** One person represents the chef, the other the cashier. Use the original ledger. The kitchen now has only 12 spare preparation minutes. Assume enough demand for any one product. How many whole units fit? Select a product, then swap roles and challenge the assumption.

# %%
items = sales.drop_duplicates("item").set_index("item")
capacity = 12 // items["minutes"]
extra = capacity * (items["price"] - items["cost"])
print(pd.DataFrame({"possible_units": capacity, "extra_INR": extra}))

# %%
# Cold brew contributes ₹360 in that window if six additional buyers appear. If only two arrive, chai could do better. Time is per unit and the exercise assumes one worker with no parallel preparation.
#
# **Submit** a two-row comparison and a 50-word recommendation. Name the constraint, a calculation and a reason your choice could fail. Test the board on comparable lunch periods randomly assigned to different displays. Compare total contribution per period.
#
# **Exit** · Can the revenue leader have negative contribution? Write one example. Then open the practice file for a different demand limit.

# %%
# ## Live experiment
# Run this optional display cell after the lesson. If your viewer blocks embedded controls, use the [browser experiment](https://businessanalyticslab.github.io/mlpa/#P05/lesson).

# %%
# [Start practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p05-pandas-and-contribution/practice.ipynb) · [Return to the case](https://businessanalyticslab.github.io/mlpa/#P05)

# %%
# ## Take this further
# [Which café special should we try next?](https://businessanalyticslab.github.io/mlpa/#X04) · The café can display one offer per visitor. Learn from feedback while balancing immediate contribution against information for tomorrow. Start after M05.
