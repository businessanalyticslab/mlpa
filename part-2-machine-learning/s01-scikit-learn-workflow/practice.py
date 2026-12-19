# Python cell script · S01 · The scikit-learn workflow
# https://businessanalyticslab.github.io/mlpa/guides/S01.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/S01.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s01-scikit-learn-workflow/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s01-scikit-learn-workflow/practice.ipynb)
# # The scikit-learn workflow · Practice
#
# Your analyst goes on leave on Friday. On Saturday a new reservation plan appears and one booking arrives without lead time. Can the duty manager score it safely without rebuilding the model?

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display


def load_table(name):
    filename = name + ".csv"
    for folder in (Path("data"), Path("../../data")):
        if (folder / filename).exists():
            return pd.read_csv(folder / filename)
    return pd.read_csv(
        "https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/"
        + filename
    )


df = load_table("bookings")
print(df.shape)
display(df.iloc[:4, :8])

# ## Build a contract for one booking
#
# Think of the model as a station on the reservation desk. Each arriving row must have the same fields, units and meanings. X is a rectangular table of inputs. The target y is a separate sequence with one answer per row. A double pair of brackets keeps one feature two-dimensional. A single pair selects a Series. Passing an outcome into X would let the desk read the answer during training.
#
# Why keep a row as X.iloc[[0]]?
#
# Prepare the supporting calculation and a labelled figure. The full guide includes a worked example in section 3.

# %%
# Add your solution

# ## Connect the steps
#
# A Pipeline carries a row through preparation and a final estimator. Calling fit learns both from the supplied training rows. Calling predict_proba applies the stored preparation and returns one probability column per class. Read classes_ before assuming which column is cancellation. Predict converts evidence to a class under the estimator’s decision rule. It has no access to the number of people working the phones.
#
# Which method should a ranking team request?
#
# Prepare the supporting calculation and a labelled figure. The full guide includes a worked example in section 5.

# %%
# Add your solution

# ## Choose settings before the final test
#
# A coefficient is learned during fitting. A hyperparameter is a choice made outside that fitting step. In logistic regression C controls how freely coefficients can grow. A smaller C applies stronger shrinkage. GridSearchCV tries each candidate on the same validation folds, averages its scores and refits the selected recipe. The double underscore separates the pipeline step from its parameter.
#
# Can the best validation score be optimistic?
#
# Prepare the supporting calculation and a labelled figure. The full guide includes a worked example in section 7.

# %%
# Add your solution

# ## Hand the model to another shift
#
# Inference is the act of applying a fitted recipe to a new row. The future booking has no cancellation label. An unseen plan can be encoded as zeros by the configured encoder, which prevents a crash but supplies no evidence that the model understands a new product. Flag this situation for manual review. A successful function call establishes technical compatibility only.
#
# What should an acceptance test contain?
#
# Prepare the supporting calculation and a labelled figure. The full guide includes a worked example in section 8.

# %%
# Add your solution

# ## Hand in your recommendation
#
# Design an acceptance sheet with four bookings. Include a routine prepaid guest, a missing lead time, a novel plan and an impossible length of stay. Specify which rows may proceed and who signs off.

# %%
# Include a test that would catch a bad input
