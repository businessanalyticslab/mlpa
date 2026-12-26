# Python cell script · M08 · Forests, boosting and importance
# https://businessanalyticslab.github.io/mlpa/guides/M08.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/M08.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m08-ensembles-and-explanations/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m08-ensembles-and-explanations/practice.ipynb)
#
# # Practice · Are more trees worth the wait?
#
# **M08 · Forests, boosting and importance**
#
# Repeat cross-validation on the development rows for 10, 40 and 100 trees. Compare the same folds and report the extra seconds per ₹100 of cost reduction where an improvement exists. Leave the final batch alone.
#
# **Simulated data** · One booking known at reservation time. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#bookings). The setup recreates these rows offline.
#
# Start from a fresh session. Run the setup and complete the investigation below. Keep your calculations visible.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(85)
lead = rng.integers(1,121,1000)
prepaid = rng.binomial(1,.46,1000)
nights = rng.integers(1,9,1000)
z = -2.4 + .029*lead - 1.2*prepaid + .7*(nights>5)
df = pd.DataFrame(dict(lead=lead,prepaid=prepaid,nights=nights,
                       cancelled=rng.binomial(1,1/(1+np.exp(-z)))))
print(df.head().to_string(index=False))

# ## Your analysis
# Change the starter code. Use a small hand calculation or an assertion to check the result.

# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
train = df.iloc[:800]
# Create a fixed split list once. Compare FP and FN across forest sizes.

# ## Decision note
# Replace the prompts in the next cell. Swap with a partner and ask them to reproduce your result from a clean session.

# %%
claim = ""  # What would you do?
evidence = ""  # Include a number and its unit.
limitation = ""  # What could reverse your decision?
print(claim, evidence, limitation)

# **Submit** the completed notebook or script, a table or figure and your decision note. Five marks for correct calculations (2), a reproducible check (1), evidence (1) and a limitation (1).
# [Revisit lesson](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m08-ensembles-and-explanations/lesson.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
