# Python cell script · S02 · Naive Bayes and support vectors
# https://businessanalyticslab.github.io/mlpa/guides/S02.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/S02.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s02-bayes-and-support-vectors/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s02-bayes-and-support-vectors/practice.ipynb)
# # Naive Bayes and support vectors · Practice
#
# The recipe app labels a family dish incorrectly. A cook asks whether the program recognised a spice combination or simply guessed the most common shelf. Make the app’s reasoning inspectable.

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


df = load_table("cuisines")
print(df.shape)
display(df.iloc[:4, :8])

# ## A recipe is a row of switches
#
# Imagine sorting recipe cards after the cuisine labels have fallen off. Each ingredient is present or absent. A cuisine label describes the original collection, with all its sampling and cultural limitations. Use a suggestion to aid search and leave room for multiple traditions. Exact repeats in the original prepared collection have been removed before this exercise to reduce memorisation.
#
# What is a reasonable first comparison?
#
# Prepare the supporting calculation and a labelled figure. The full guide includes a worked example in section 3.

# %%
# Add your solution

# ## The naive assumption
#
# Bernoulli Naive Bayes treats ingredients as independent once cuisine is known. It multiplies probabilities for present ingredients and complementary probabilities for absent ones. Logs turn long products into sums. Ingredients often come in pairs, so the model can count related evidence twice. Additive smoothing puts a small allowance in both present and absent counts to avoid a zero wiping out the entire score.
#
# Why worry about two strongly paired spices?
#
# Prepare the supporting calculation and a labelled figure. The full guide includes a worked example in section 5.

# %%
# Add your solution

# ## When a straight boundary fails
#
# A kernel measures similarity between cases. The radial basis kernel gives high similarity to nearby ingredient patterns and less to distant ones. Gamma controls how quickly that influence decays. Very high gamma can make a recipe recognise only itself. The SVC implementation trains pairwise comparisons for multiple classes. More classes mean more pairs.
#
# How many pairwise contests arise for five cuisines?
#
# Prepare the supporting calculation and a labelled figure. The full guide includes a worked example in section 7.

# %%
# Add your solution

# ## Audit who loses visibility
#
# Freeze two simple benchmarks and report recall for each cuisine on held-out recipes. For a true Thai card the relevant question is whether Thai was suggested. Overall accuracy can improve while a smaller collection loses visibility. A search product may prefer offering three plausible shelves or allowing the cook to edit the label.
#
# What should the app do for a mixed recipe?
#
# Prepare the supporting calculation and a labelled figure. The full guide includes a worked example in section 8.

# %%
# Add your solution

# ## Hand in your recommendation
#
# Choose two overlapping cuisines. Identify a common ingredient and a rare one. Show how one ingredient changes the prior and compare Bayes with a support vector boundary on the same remaining rows.

# %%
# Include a test that would catch a bad input
