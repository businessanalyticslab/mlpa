# Python cell script · M15 · Capstone and peer audit
# https://businessanalyticslab.github.io/mlpa/guides/M15.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/M15.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m15-capstone-and-peer-audit/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m15-capstone-and-peer-audit/practice.ipynb)
#
# # Practice · Would another team make the same decision?
#
# **M15 · Capstone and peer audit**
#
# Choose one of the three briefs. Write the decision, deadline, target, available fields and error costs first. Compare a simple policy and a challenger. Have another team rerun the code, change one constraint and record whether the decision survives.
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
from pathlib import Path
# The hotel data above support a rehearsal. Use your chosen brief for the submission.
# Record dataset version, split, random seed, packages and one check.
assert len(df)==1000

# ## Decision note
# Replace the prompts in the next cell. Swap with a partner and ask them to reproduce your result from a clean session.

# %%
claim = ""  # What would you do?
evidence = ""  # Include a number and its unit.
limitation = ""  # What could reverse your decision?
print(claim, evidence, limitation)

# **Submit** the completed notebook or script, a table or figure and your decision note. Five marks for correct calculations (2), a reproducible check (1), evidence (1) and a limitation (1).
# [Revisit lesson](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m15-capstone-and-peer-audit/lesson.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
