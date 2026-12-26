# Python cell script · P04 · NumPy for data science
# https://businessanalyticslab.github.io/mlpa/guides/P04.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/P04.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p04-numpy-and-pixels/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p04-numpy-and-pixels/practice.ipynb)
#
# # Practice · Can you recognise 64 numbers?
#
# **P04 · NumPy arrays and masks**
#
# Hide the left two columns and then the top two rows of ten images. Compare mean ink loss. Have a partner guess five altered images before seeing labels. Report one case where ink loss and readability disagree.
#
# Start from a fresh session. Run the setup and complete the investigation below. Keep your calculations visible.
# ## Your analysis
# Change the starter code. Use a small hand calculation or an assertion to check the result.

# %%
from sklearn.datasets import load_digits
images = load_digits().images[:10] / 16
left = images.copy()
left[:, :, :2] = 0
# Build a second copy and compare sums along axes (1,2).

# ## Decision note
# Replace the prompts in the next cell. Swap with a partner and ask them to reproduce your result from a clean session.

# %%
claim = ""  # What would you do?
evidence = ""  # Include a number and its unit.
limitation = ""  # What could reverse your decision?
print(claim, evidence, limitation)

# **Submit** the completed notebook or script, a table or figure and your decision note. Five marks for correct calculations (2), a reproducible check (1), evidence (1) and a limitation (1).
# [Revisit lesson](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p04-numpy-and-pixels/lesson.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
