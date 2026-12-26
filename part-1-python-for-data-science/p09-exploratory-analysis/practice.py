# Python cell script · P09 · Exploratory data analysis
# https://businessanalyticslab.github.io/mlpa/guides/P09.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/P09.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p09-exploratory-analysis/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p09-exploratory-analysis/practice.ipynb)
#
# # Practice · Should we add a second counter?
#
# **P09 · Exploratory investigation**
#
# Prepare a one-page memo. Repeat the comparison in two different overlapping demand bands. Include a chart, group sizes, the break-even threshold, a randomised trial and a reason to stop early for service quality.
#
# **Simulated data** · One lunch period. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/queues.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#queues). The setup recreates these rows offline.
#
# Start from a fresh session. Run the setup and complete the investigation below. Keep your calculations visible.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(9)
arrivals = rng.integers(35,111,100)
counters = np.where(arrivals+rng.normal(0,14,100)>77,2,1)
lost = np.maximum(0, np.rint(.25*(arrivals-45)-4*(counters-1)+rng.normal(0,2,100))).astype(int)
df = pd.DataFrame(dict(day=range(1,101), arrivals=arrivals, counters=counters, lost=lost))
print(df.head().to_string(index=False))

# ## Your analysis
# Change the starter code. Use a small hand calculation or an assertion to check the result.

# %%
for lo,hi in [(60,80),(70,90)]:
    group = df[df.arrivals.between(lo,hi)]
    # Compare means, inspect support, then value one recovered order at ₹35 and ₹55.

# ## Decision note
# Replace the prompts in the next cell. Swap with a partner and ask them to reproduce your result from a clean session.

# %%
claim = ""  # What would you do?
evidence = ""  # Include a number and its unit.
limitation = ""  # What could reverse your decision?
print(claim, evidence, limitation)

# **Submit** the completed notebook or script, a table or figure and your decision note. Five marks for correct calculations (2), a reproducible check (1), evidence (1) and a limitation (1).
# [Revisit lesson](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p09-exploratory-analysis/lesson.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
