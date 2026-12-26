# Python cell script · M14 · Monitoring and drift
# https://businessanalyticslab.github.io/mlpa/guides/M14.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/M14.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m14-model-monitoring/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m14-model-monitoring/practice.ipynb)
#
# # Practice · Would you launch next month?
#
# **M14 · Monitoring and drift**
#
# Write a launch memo with separate old and new MAE, signed bias, alert volume, the responsible role and a recovery condition. Compare thresholds of four and eight minutes. Specify what happens while outcome labels are delayed.
#
# **Simulated data** · One completed order in sequence. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/delivery.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#delivery). The setup recreates these rows offline.
#
# Start from a fresh session. Run the setup and complete the investigation below. Keep your calculations visible.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(27)
n = 600
km = rng.uniform(1,12,n).round(1)
rain = rng.binomial(1,.22,n)
zone = rng.choice(["Central","Outer"],n)
later = np.arange(n)>=450
minutes = np.round(9+3*km+6*rain+rng.normal(0,3,n)+later*(zone=="Outer")*11,1)
df = pd.DataFrame(dict(km=km,rain=rain,zone=zone,minutes=minutes,
                       support=(minutes>40).astype(int),batch=np.where(later,"New","Old")))
print(df.head().to_string(index=False))

# ## Your analysis
# Change the starter code. Use a small hand calculation or an assertion to check the result.

# %%
from sklearn.linear_model import LinearRegression
features = ["km","rain"]
# Fit on rows before 300. Inspect zones on rows 300:450 and 450 onward.

# ## Decision note
# Replace the prompts in the next cell. Swap with a partner and ask them to reproduce your result from a clean session.

# %%
claim = ""  # What would you do?
evidence = ""  # Include a number and its unit.
limitation = ""  # What could reverse your decision?
print(claim, evidence, limitation)

# **Submit** the completed notebook or script, a table or figure and your decision note. Five marks for correct calculations (2), a reproducible check (1), evidence (1) and a limitation (1).
# [Revisit lesson](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m14-model-monitoring/lesson.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
