# Python cell script · M10 · Principal component analysis
# https://businessanalyticslab.github.io/mlpa/guides/M10.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/M10.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m10-principal-component-analysis/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m10-principal-component-analysis/practice.ipynb)
#
# # Practice · Which songs belong together?
#
# **M10 · Principal component analysis**
#
# Build maps with one, two and three components. Compare nearest-neighbour agreement with all five features and identify a track whose recommendation changes. Explain one mismatch using the original features.
#
# **Simulated data** · One fictional audio track. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/tracks.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#tracks). The setup recreates these rows offline.
#
# Start from a fresh session. Run the setup and complete the investigation below. Keep your calculations visible.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(18)
beat = rng.uniform(0,1,90)
df = pd.DataFrame(dict(bpm=(80+80*beat).round(),energy=beat,
    dance=(.7*beat+rng.uniform(0,.3,90)),acoustic=1-beat,
    vocal=rng.uniform(0,1,90))).round(3)
print(df.head().to_string(index=False))

# ## Your analysis
# Change the starter code. Use a small hand calculation or an assertion to check the result.

# %%
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
X = StandardScaler().fit_transform(df)
# Compare pairwise distances. Mask the diagonal before selecting neighbours.

# ## Decision note
# Replace the prompts in the next cell. Swap with a partner and ask them to reproduce your result from a clean session.

# %%
claim = ""  # What would you do?
evidence = ""  # Include a number and its unit.
limitation = ""  # What could reverse your decision?
print(claim, evidence, limitation)

# **Submit** the completed notebook or script, a table or figure and your decision note. Five marks for correct calculations (2), a reproducible check (1), evidence (1) and a limitation (1).
# [Revisit lesson](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m10-principal-component-analysis/lesson.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
