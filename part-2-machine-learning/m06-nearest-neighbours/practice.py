# Python cell script · M06 · Nearest neighbours
# https://businessanalyticslab.github.io/mlpa/guides/M06.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/M06.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m06-nearest-neighbours/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m06-nearest-neighbours/practice.ipynb)
#
# # Practice · Can classmates act as a classifier?
#
# **M06 · Nearest neighbours**
#
# Act as five bookings. Hold a vote using k = 1, 3 and 5. Then test these values on the validation set with and without scaling. Identify a prediction that switches.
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
X = df[["lead","nights"]].to_numpy()
y = df.cancelled.to_numpy()
# Fit StandardScaler on X[:600] only. Compare predictions on rows 600:800.

# ## Decision note
# Replace the prompts in the next cell. Swap with a partner and ask them to reproduce your result from a clean session.

# %%
claim = ""  # What would you do?
evidence = ""  # Include a number and its unit.
limitation = ""  # What could reverse your decision?
print(claim, evidence, limitation)

# **Submit** the completed notebook or script, a table or figure and your decision note. Five marks for correct calculations (2), a reproducible check (1), evidence (1) and a limitation (1).
# [Revisit lesson](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m06-nearest-neighbours/lesson.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
