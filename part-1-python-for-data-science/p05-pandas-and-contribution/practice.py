# Python cell script · P05 · Pandas from first table to business decision
# https://businessanalyticslab.github.io/mlpa/guides/P05.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/P05.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p05-pandas-and-contribution/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p05-pandas-and-contribution/practice.ipynb)
#
# **Running this notebook** · In Colab, save a copy in Drive and run from the top. GitHub shows saved results. Follow the interactive lab link to experiment without Python.
# **Data** · [Download the simulated cafe ledger](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/cafe.csv). The setup below recreates the data offline. To load the published version instead, replace the setup for this table with the following line after importing pandas.
#
# ```python
# sales = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/cafe.csv")
# ```
# # Practice · A queue with limited demand
#
# **15 min · Individual**. Run the setup below. Only eight chai, three cold brews and four wraps can be sold. You have 12 minutes and must feature a single product.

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
sales["revenue"] = sales["qty"] * sales["price"]
sales["expense"] = sales["qty"] * sales["cost"]
sales["contribution"] = sales["revenue"] - sales["expense"]
print(sales.loc[:2, ["item", "qty", "revenue", "expense", "contribution"]].to_string(index=False))

# ## 1 / Check the order
#
# How many tickets and how many lines? Explain the difference. Then calculate the demand-limited units for each item using the smaller of capacity and demand.

# %%
limits = {"Chai":8, "Cold brew":3, "Wrap":4}
minutes = 12
products = sales.drop_duplicates("item").set_index("item")
products["demand"] = pd.Series(limits)
products["capacity"] = minutes // products.minutes
print(products[["capacity","demand"]])
# TODO use products[["capacity","demand"]].min(axis=1) for units sold

# ## 2 / Challenge your choice
#
# Create a column for contribution and rank products. Change cold brew cost to ₹55 and repeat. Can relaxing the time constraint alone restore the original winner?

# %%
# TODO retain the original cost column and add a scenario column
# Check that no quantity exceeds demand or kitchen capacity.

# **Hand in** both rankings, your calculations and one sentence on the binding constraint. Score out of 5 for correct quantities (2), two cost scenarios (2) and interpretation (1).
# [Review the lesson in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p05-pandas-and-contribution/lesson.ipynb) · [Return to the case](https://businessanalyticslab.github.io/mlpa/#P05)
