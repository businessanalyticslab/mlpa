# Python cell script · X02 · Anomaly detection
# https://businessanalyticslab.github.io/mlpa/guides/X02.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/X02.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x02-returns-anomaly-detection/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x02-returns-anomaly-detection/practice.ipynb)
#
# # Practice · Which returns deserve a second look?
#
# **X02 · Anomaly detection**
#
# The retail team can inspect twelve invoices this afternoon. Use the M09 ledger to separate unusual behaviour from evidence of a mistake. Start after M09.
#
# Run the setup below to create the self-contained simulated sample. No account or API key is needed for the data.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(42)
rows = []
for customer in range(1001, 1241):
    visits = 1 + rng.poisson(rng.lognormal(1.5, .85))
    basket = rng.lognormal(6.8, .65)
    for day in rng.integers(0, 365, visits):
        amount = round(basket * rng.uniform(.5, 1.5))
        rows.append((customer, len(rows)+1, day, amount, rng.random() < .07))
ledger = pd.DataFrame(rows, columns=["id", "invoice", "day", "inr", "returned"])

accounts = ledger.groupby("id").agg(orders=("invoice","size"),value=("inr","sum"),
                                      refunds=("returned","sum"))
print(accounts.describe().round(1))

# ## Your assignment
# Allocate nine places to unusual accounts and three to random checks. Refit with a second seed, measure top-nine overlap and show how the list changes if you exclude single-order accounts. Give a neutral reason for each review.
# ### Change one assumption
# Save your original result and compare against it.

# %%
# Calculate rate and mean basket. Sample controls only from the remaining accounts.
assert accounts.index.is_unique

# **Submit** a comparison table, a supporting figure and a decision in 100 words. Award two marks for correct implementation, one for using the same evaluation cases, one for interpretation and one for recognising a limitation.
# [Open lesson in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x02-returns-anomaly-detection/lesson.ipynb) · [More workshops](https://businessanalyticslab.github.io/mlpa/#advanced)
