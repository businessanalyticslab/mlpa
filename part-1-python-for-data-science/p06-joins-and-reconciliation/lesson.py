# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#P06) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p06-joins-and-reconciliation/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p06-joins-and-reconciliation/lesson.py)
#
# # Where did the extra sales come from?
#
# **P06 · Joins and data quality**
#
# The café reports more sales after attaching prices to receipts. Reconstruct the ledger, isolate a duplicated key and recover a missing price without changing the original tickets.
#
# **Simulated data** · One order line. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/ledger.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#ledger). The setup recreates these rows offline.

# %%
# ## Why a lookup can change your totals
#
# The order ledger records events, while the catalogue describes products. A good product code identifies one catalogue entry for the date of sale. Many receipt lines can refer to that one product. A join pairs rows that share a key. If two matching records exist in each table, you get four pairs.
#
# | Join | Rows retained | Audit question |
# |---|---|---|
# | Left | Every ledger row and all matches | Did every sale find a price? |
# | Inner | Only matching keys | Which sales would disappear? |
# | Outer | Everything from both sources | Are there products without sales? |
#
# A missing price is an absence of information. A zero price asserts that the customer paid nothing. Substituting zero can make a broken system appear to reconcile. Look at missing counts before aggregation and quarantine unresolved sales.
#
# ### Read the dates and signs
#
# A date stored as text can sort alphabetically. Converting to a date makes comparisons chronological and allows you to calculate elapsed days. Here the day number is padded so day 2 becomes 02 before conversion. For an ambiguous date such as 04/05/2026, request the source convention and give pandas an explicit format.
#
# A refund has a negative unit count. When item B sells once and is returned once, the net quantity is zero. Both events still matter to the returns team. Keep gross sales and refund totals alongside net totals if you are diagnosing customer dissatisfaction.
#
# **Check yourself.** Six source lines become six output lines. Does this prove the join worked? No. A left join without any duplicate matches can still leave prices missing. Check both uniqueness on the right and completeness of the matches.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.DataFrame({"ticket":[11,11,12,13,14,15], "day":[2,2,2,3,3,4],
                   "sku":list("ABACBA"), "units":[2,1,3,2,-1,1]})
print(df.head().to_string(index=False))

# %%
# ## 01 / Identify the grain
# Each ticket can contain multiple products. Each product should have exactly one price for this period. A negative quantity reverses a previous sale. Treating it as positive invents revenue.

# %%
df["date"] = pd.to_datetime("2026-01-" + df.day.astype(str).str.zfill(2))
prices = pd.DataFrame({"sku":["A","A","B"],"price":[30,30,100]})
print(df)
print(prices[prices.duplicated("sku",keep=False)])

# %%
# ### Trace a single receipt
#
# |Stage|A units on receipt 11|Line value (₹)|
# |---|---|---|
# |Original|2|60|
# |Two matches|4|120|
# |Validated join|2|60|
#
# The second match adds a fictitious ₹60 without adding a customer. Draw one arrow per match to see why.

# %%
# ## 02 / Watch one row multiply
# A left join retains each receipt line. It produces one result per matching price, including duplicates. Product C has no match and receives a missing value. The default sum can silently skip that line.

# %%
bad = df.merge(prices,on="sku",how="left",indicator=True)
print(bad[["ticket","sku","units","price","_merge"]])
print(len(df),len(bad), (bad.units*bad.price).sum())

# %%
# Each A line has two matches. The six A units are counted twice. B sales cancel out and C is missing. ₹360 is a subtotal of a broken join.
# ## 03 / Repair and reconcile
# The price owner confirms that both A rows describe the same offer and C costs ₹50. Remove only exact copies. A conflicting price needs investigation. The many-to-one validation prevents a repeated key on the right.

# %%
catalogue = pd.concat([prices.drop_duplicates(),pd.DataFrame({"sku":["C"],"price":[50]})])
clean = df.merge(catalogue,on="sku",how="left",validate="many_to_one")
assert clean.price.notna().all() and len(clean)==len(df)
clean["net"] = clean.units * clean.price
print(clean.groupby("date").net.sum())
print("Net INR",clean.net.sum())
plt.bar(["Broken subtotal","Reconciled"],[(bad.units*bad.price).sum(),clean.net.sum()],
        color=["#D55E00","#006B62"])
plt.ylabel("Recorded sales (INR)")
plt.title("Duplicate prices and a missing match mask each other")
plt.show()

# %%
# Correct sales are 6 × 30 + 2 × 50 = ₹280. The ₹80 difference combines ₹180 of duplication with ₹100 omitted. Checking the final difference alone hides both causes.

# %%
# ## In class · 15 minutes
# Introduce two different prices for A and leave C absent. Produce separate exception reports for duplicate keys and unmatched sales. Explain what evidence would allow a historical price change.
#
# **Exit question** · Which check detects missing matches? Choose between “Check price.isna()” and “Only compare row counts”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p06-joins-and-reconciliation/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
