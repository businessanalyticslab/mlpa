# Python cell script · M11 · Time series and inventory
# https://businessanalyticslab.github.io/mlpa/guides/M11.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/M11.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m11-forecasting-and-inventory/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m11-forecasting-and-inventory/practice.ipynb)
#
# # Practice · How many lunches should we prepare?
#
# **M11 · Time series and inventory**
#
# Play four rounds of seven trading days. Freeze a rule on the development window and change waste to ₹50. Record waste, unmet demand, cost and coverage on the last 28 days. Compare with always ordering last week’s demand.
#
# **Simulated data** · One trading day. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/demand.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#demand). The setup recreates these rows offline.
#
# Start from a fresh session. Run the setup and complete the investigation below. Keep your calculations visible.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(41)
dates = pd.date_range("2026-01-05",periods=140)
meals = np.array([74,80,84,82,95,48,38])[dates.day_of_week] + rng.normal(0,7,140)
df = pd.DataFrame(dict(date=dates, meals=meals.round().astype(int)))
print(df.head().to_string(index=False))

# ## Your analysis
# Change the starter code. Use a small hand calculation or an assertion to check the result.

# %%
df["last_week"] = df.meals.shift(7)
dev, final = df.iloc[28:112], df.iloc[112:]
# Derive the new quantile using only development errors.

# ## Decision note
# Replace the prompts in the next cell. Swap with a partner and ask them to reproduce your result from a clean session.

# %%
claim = ""  # What would you do?
evidence = ""  # Include a number and its unit.
limitation = ""  # What could reverse your decision?
print(claim, evidence, limitation)

# **Submit** the completed notebook or script, a table or figure and your decision note. Five marks for correct calculations (2), a reproducible check (1), evidence (1) and a limitation (1).
# [Revisit lesson](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m11-forecasting-and-inventory/lesson.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
