# Python cell script · V03 · Interactive visualisation with Plotly
# https://businessanalyticslab.github.io/mlpa/guides/V03.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/V03.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v03-plotly/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v03-plotly/practice.ipynb)
# # V03 · Practice
#
# A supervisor wants to filter a route report in a browser, inspect individual trips and send the result to a colleague. How can you keep every displayed state tied to a verified number?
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
import plotly.express as px
import plotly.graph_objects as go

df["weather"] = df.rain.map({0: "Dry", 1: "Rain"})
df["trip"] = np.arange(1, len(df) + 1)
print(df.groupby("zone").minutes.agg(["size", "mean"]))

# ## Add a promise line
#
# Recreate the example from section 6, including any preparation it needs.
#
# How would you show a target band?

# %%
# Add your calculation or figure here.

# ## Create comparable panels
#
# Recreate the example from section 12, including any preparation it needs.
#
# Why might a grid outperform a menu?

# %%
# Add your calculation or figure here.

# ## Navigate a three-dimensional view
#
# Recreate the example from section 18, including any preparation it needs.
#
# Why might one axis visually dominate?

# %%
# Add your calculation or figure here.

# ## Write an operational handover
#
# Recreate the example from section 24, including any preparation it needs.
#
# What would you ask a colleague to reproduce?

# %%
# Add your calculation or figure here.

# ## Independent task
#
# Build a report comparing recent journeys at 35, 40 and 45 minutes. Supply exact counts for both zones and a figure whose legend allows either zone to be hidden. Check that every group retains the same denominator across settings.

# %%
# Test your recommendation here.
