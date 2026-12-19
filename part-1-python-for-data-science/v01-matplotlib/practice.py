# Python cell script · V01 · Matplotlib from first marks to figures
# https://businessanalyticslab.github.io/mlpa/guides/V01.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/V01.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v01-matplotlib/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v01-matplotlib/practice.ipynb)
# # V01 · Practice
#
# The café has eight hourly counts, a staffing target and room for one figure in the meeting. How can a chart reveal exactly when capacity runs out?
#
# Run the setup, then complete the tasks in your own words. Use the matching guide to check your work.

# %%
import numpy as np
import matplotlib.pyplot as plt

hours = np.arange(9, 17)
orders = np.array([12, 18, 32, 58, 72, 49, 31, 20])
print(list(zip(hours, orders)))


# %%
print(hours[orders.argmax()], orders.max(), orders.sum())

# ## Annotate a decision
#
# Recreate the example from section 6, including any preparation it needs.
#
# What if two hours tie?

# %%
# Add your calculation or figure here.

# ## Stack parts of a whole
#
# Recreate the example from section 12, including any preparation it needs.
#
# What does a 100% stack hide?

# %%
# Add your calculation or figure here.

# ## Show uncertainty honestly
#
# Recreate the example from section 18, including any preparation it needs.
#
# Can you infer statistical significance from these bars?

# %%
# Add your calculation or figure here.

# ## Build a management figure
#
# Recreate the example from section 24, including any preparation it needs.
#
# How would you challenge the recommendation?

# %%
# Add your calculation or figure here.

# ## Independent task
#
# Staff estimate capacity is 50 orders per hour. Rebuild the two-panel report with that reference. Compare the operating shortfall with the original 45 and a stretch capacity of 60. Mark the hours still overloaded at 60.

# %%
# Test your recommendation here.
