# Python cell script · P07 · Statistics and uncertainty
# https://businessanalyticslab.github.io/mlpa/guides/P07.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/P07.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p07-distributions-and-sampling/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p07-distributions-and-sampling/practice.ipynb)
#
# # Practice · Did delivery actually get faster?
#
# **P07 · Distributions and uncertainty**
#
# Compare late-order rates at 30, 40 and 55 minutes. Test how the result changes when the 80-minute record is flagged as a possible recording error. Keep both versions and state your preferred policy.
#
# **Simulated data** · One delivery. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/couriers.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#couriers). The setup recreates these rows offline.
#
# Start from a fresh session. Run the setup and complete the investigation below. Keep your calculations visible.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.DataFrame({"period":["Old"]*20+["New"]*20,
    "minutes":[21,22,25,26,27,27,28,29,30,30,31,31,32,32,33,34,35,37,39,43,
               16,17,18,19,19,20,21,22,22,23,23,24,24,25,26,27,28,51,60,80]})
print(df.head().to_string(index=False))

# ## Your analysis
# Change the starter code. Use a small hand calculation or an assertion to check the result.

# %%
for limit in [30,40,55]:
    late = df.minutes > limit
    # Group late by df.period and report counts and proportions.

# ## Decision note
# Replace the prompts in the next cell. Swap with a partner and ask them to reproduce your result from a clean session.

# %%
claim = ""  # What would you do?
evidence = ""  # Include a number and its unit.
limitation = ""  # What could reverse your decision?
print(claim, evidence, limitation)

# **Submit** the completed notebook or script, a table or figure and your decision note. Five marks for correct calculations (2), a reproducible check (1), evidence (1) and a limitation (1).
# [Revisit lesson](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p07-distributions-and-sampling/lesson.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
