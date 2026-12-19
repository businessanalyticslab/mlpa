# Python cell script · V02 · Statistical graphics with Seaborn
# https://businessanalyticslab.github.io/mlpa/guides/V02.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/V02.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v02-seaborn/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v02-seaborn/practice.ipynb)
# # V02 · Practice
#
# The dispatch team has hundreds of records and a new operating pattern. Can you show where delays concentrate without hiding sample sizes behind an attractive plot?
#
# Run the setup, then complete the tasks in your own words. Use the matching guide to check your work.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(27)
n = 600
km = rng.uniform(1, 12, n).round(1)
rain = rng.binomial(1, 0.22, n)
zone = rng.choice(["Central", "Outer"], n)
later = np.arange(n) >= 450
minutes = np.round(
    9
    + 3 * km
    + 6 * rain
    + rng.normal(0, 3, n)
    + later * (zone == "Outer") * 11,
    1,
)
df = pd.DataFrame(
    dict(
        km=km,
        rain=rain,
        zone=zone,
        minutes=minutes,
        support=(minutes > 40).astype(int),
        batch=np.where(later, "New", "Old"),
    )
)
print(df.head().to_string(index=False))


# %%
import seaborn as sns

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="colorblind",
    rc={"figure.figsize": (7, 3.6), "figure.dpi": 95},
)
print(df.shape, df.dtypes)

# ## Compare unequal populations
#
# Recreate the example from section 6, including any preparation it needs.
#
# When should the groups keep their original sizes?

# %%
# Add your calculation or figure here.

# ## Show individual observations
#
# Recreate the example from section 12, including any preparation it needs.
#
# Why set a random seed for jitter?

# %%
# Add your calculation or figure here.

# ## Facet for a fair view
#
# Recreate the example from section 18, including any preparation it needs.
#
# Can you supply an existing ax to relplot?

# %%
# Add your calculation or figure here.

# ## Publish the evidence
#
# Recreate the example from section 24, including any preparation it needs.
#
# Which comparison should guide a follow-up?

# %%
# Add your calculation or figure here.

# ## Independent task
#
# Examine recent trips at distances between four and eight kilometres. Show a count table, the median duration and individual points by weather and zone. Explain why a smooth density might be inappropriate in a small subgroup.

# %%
# Test your recommendation here.
