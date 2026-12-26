# Python cell script · P06 · Data preparation and joins
# https://businessanalyticslab.github.io/mlpa/guides/P06.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/P06.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p06-joins-and-reconciliation/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p06-joins-and-reconciliation/practice.ipynb)
#
# # Practice · Where did the extra sales come from?
#
# **P06 · Joins and data quality**
#
# Introduce two different prices for A and leave C absent. Produce separate exception reports for duplicate keys and unmatched sales. Explain what evidence would allow a historical price change.
#
# **Simulated data** · One order line. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/ledger.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#ledger). The setup recreates these rows offline.
#
# Start from a fresh session. Run the setup and complete the investigation below. Keep your calculations visible.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.DataFrame({"ticket":[11,11,12,13,14,15], "day":[2,2,2,3,3,4],
                   "sku":list("ABACBA"), "units":[2,1,3,2,-1,1]})
print(df.head().to_string(index=False))

# ## Your analysis
# Change the starter code. Use a small hand calculation or an assertion to check the result.

# %%
prices = pd.DataFrame({"sku":["A","A","B"],"price":[30,35,100]})
# Inspect duplicated keys and use a left join with indicator=True.

# ## Decision note
# Replace the prompts in the next cell. Swap with a partner and ask them to reproduce your result from a clean session.

# %%
claim = ""  # What would you do?
evidence = ""  # Include a number and its unit.
limitation = ""  # What could reverse your decision?
print(claim, evidence, limitation)

# **Submit** the completed notebook or script, a table or figure and your decision note. Five marks for correct calculations (2), a reproducible check (1), evidence (1) and a limitation (1).
# [Revisit lesson](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p06-joins-and-reconciliation/lesson.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
