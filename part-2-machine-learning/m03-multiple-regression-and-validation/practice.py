# Python cell script · M03 · Multiple regression and validation
# https://businessanalyticslab.github.io/mlpa/guides/M03.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/M03.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m03-multiple-regression-and-validation/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m03-multiple-regression-and-validation/practice.ipynb)
#
# # Practice · What is a fair used-bike listing price?
#
# **M03 · Multiple regression and validation**
#
# Use only the 200 development rows. Compare age alone with age plus type using the same five folds. Quote a City and a Road bicycle of equal age. Explain why the estimated difference cannot establish a causal premium.
#
# **Simulated data** · One used bicycle listing. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bikes.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#bikes). The setup recreates these rows offline.
#
# Start from a fresh session. Run the setup and complete the investigation below. Keep your calculations visible.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(36)
age = rng.integers(1,9,240)
km = np.maximum(100,age*550+rng.normal(0,550,240)).round()
kind = rng.choice(["Road","City","Trail"],240)
price = 17000-900*age-.6*km+3800*(kind=="Road")+2000*(kind=="Trail")+rng.normal(0,850,240)
km[::11] = np.nan
df = pd.DataFrame(dict(age=age,km=km,type=kind,price=price.round()))
print(df.head().to_string(index=False))

# ## Your analysis
# Change the starter code. Use a small hand calculation or an assertion to check the result.

# %%
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import Ridge
dev = df.iloc[:200]
# Try pd.get_dummies for known types. Keep the score in INR.

# ## Decision note
# Replace the prompts in the next cell. Swap with a partner and ask them to reproduce your result from a clean session.

# %%
claim = ""  # What would you do?
evidence = ""  # Include a number and its unit.
limitation = ""  # What could reverse your decision?
print(claim, evidence, limitation)

# **Submit** the completed notebook or script, a table or figure and your decision note. Five marks for correct calculations (2), a reproducible check (1), evidence (1) and a limitation (1).
# [Revisit lesson](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m03-multiple-regression-and-validation/lesson.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
