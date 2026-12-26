# Python cell script · P08 · Visual reasoning and fair comparisons
# https://businessanalyticslab.github.io/mlpa/guides/P08.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/P08.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p08-visualisation-and-confounding/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p08-visualisation-and-confounding/practice.ipynb)
#
# # Practice · Which branch is really faster?
#
# **P08 · Visualisation and confounding**
#
# Design a fair bonus policy for an airport outlet with 90% pickup orders. Contrast observed and standardised rates in a single chart. Annotate the denominator, channel mix and one limitation.
#
# **Simulated data** · One branch and service channel. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/service.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#service). The setup recreates these rows offline.
#
# Start from a fresh session. Run the setup and complete the investigation below. Keep your calculations visible.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.DataFrame({"branch":["East","East","West","West"],
                   "channel":["Pickup","Dine-in"]*2,
                   "total":[20,80,80,20], "fast":[19,48,72,10]})
print(df.head().to_string(index=False))

# ## Your analysis
# Change the starter code. Use a small hand calculation or an assertion to check the result.

# %%
df["rate"] = df.fast / df.total
weights = {"Dine-in":.1,"Pickup":.9}
# Map channel to weight, multiply by rate and sum by branch.

# ## Decision note
# Replace the prompts in the next cell. Swap with a partner and ask them to reproduce your result from a clean session.

# %%
claim = ""  # What would you do?
evidence = ""  # Include a number and its unit.
limitation = ""  # What could reverse your decision?
print(claim, evidence, limitation)

# **Submit** the completed notebook or script, a table or figure and your decision note. Five marks for correct calculations (2), a reproducible check (1), evidence (1) and a limitation (1).
# [Revisit lesson](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p08-visualisation-and-confounding/lesson.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
