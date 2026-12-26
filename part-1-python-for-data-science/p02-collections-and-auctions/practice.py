# Python cell script · P02 · Collections and text
# https://businessanalyticslab.github.io/mlpa/guides/P02.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/P02.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p02-collections-and-auctions/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p02-collections-and-auctions/practice.ipynb)
#
# # Practice · Who won the auction?
#
# **P02 · Lists, sets and dictionaries**
#
# Add a ₹700 bid from Ravi followed by ₹550 from Asha. Return all tied winners. Propose a fair tie rule and show that reversing the input leaves the winning amount unchanged.
#
# Start from a fresh session. Run the setup and complete the investigation below. Keep your calculations visible.
# ## Your analysis
# Change the starter code. Use a small hand calculation or an assertion to check the result.

# %%
bids = [(" Asha",500),("Neel",620),("asha",700),("Ravi",650),("Ravi",700),("Asha",550)]
# Build a dictionary, then compare the results for bids and bids[::-1].

# ## Decision note
# Replace the prompts in the next cell. Swap with a partner and ask them to reproduce your result from a clean session.

# %%
claim = ""  # What would you do?
evidence = ""  # Include a number and its unit.
limitation = ""  # What could reverse your decision?
print(claim, evidence, limitation)

# **Submit** the completed notebook or script, a table or figure and your decision note. Five marks for correct calculations (2), a reproducible check (1), evidence (1) and a limitation (1).
# [Revisit lesson](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p02-collections-and-auctions/lesson.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
