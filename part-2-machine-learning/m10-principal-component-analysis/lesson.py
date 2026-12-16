# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#M10) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m10-principal-component-analysis/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m10-principal-component-analysis/lesson.py)
#
# # Which songs belong together?
#
# **M10 · Principal component analysis**
#
# Your music app has space for a two-dimensional map. Will neighbouring dots really sound alike? Test a projection against distances in all five original audio features.
#
# **Simulated data** · One fictional audio track. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/tracks.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#tracks). The setup recreates these rows offline.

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

# %%
# ## 01 / Give every feature a fair scale
# Track IDs are row numbers. The audio descriptors are fictional. Standardise each column so the large tempo values cannot dominate simply because of their units. Correlated features may still describe the same property repeatedly.

# %%
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
X = StandardScaler().fit_transform(df)
print(df.corr().round(2))

# %%
# ### Project a point onto a direction
#
# |Point|First coordinate (x+y)/√2|Second (x−y)/√2|
# |---|---|---|
# |(1, 1)|1.414|0|
# |(1, −1)|0|1.414|
# |(0, 0)|0|0|
#
# Keeping only the first direction collapses the last two points to one location. This is the geometric price of compression even when the discarded coordinate carries little overall variance.

# %%
# ## 02 / Rotate, then discard
# A principal component is a weighted sum of centred features. The first direction captures the largest variance. Each subsequent direction is perpendicular to the earlier ones and captures as much remaining variance as possible. Keeping just two coordinates discards variation along the other directions.

# %%
pca = PCA().fit(X)
coords = pca.transform(X)[:,:2]
print("Component directions")
print(pd.DataFrame(pca.components_[:2].T,index=df.columns,columns=["PC1","PC2"]).round(2))
print("Variance retained",pca.explained_variance_ratio_[:2].sum())
plt.scatter(*coords.T,c=df.vocal,cmap="viridis")
plt.colorbar(label="Vocal fraction")
plt.xlabel("PC 1")
plt.ylabel("PC 2")
plt.title("Track positions after projection")
plt.show()

# %%
# Compare signs and magnitudes. Opposite signs for energy and acoustic indicate a contrast. Flipping every sign of a component mirrors the map without changing distances.
# ## 03 / Challenge a recommendation
# Exclude the zero distance from each song to itself. Find the most distorted neighbour by measuring how much farther away the map’s pick is than the true nearest track.

# %%
def distances(values):
    result = pairwise_distances(values)
    np.fill_diagonal(result,np.inf)
    return result
full = distances(X)
flat = distances(coords)
pick = flat.argmin(axis=1)
original = full.argmin(axis=1)
gap = full[np.arange(len(X)),pick]-full.min(axis=1)
i = gap.argmax()
print("Changed matches",sum(pick!=original))
print("Query, map pick, full pick")
print(df.iloc[[i,pick[i],original[i]]])

# %%
# High retained variance can coexist with bad local matches. Use the map for browsing and rerank candidates with full features. Whether anyone enjoys the result needs listener feedback.

# %%
# ## Reading the result
# Two components retain 97.5% of variation, yet only 52.2% of tracks keep their nearest neighbour.

# %%
# ## In class · 15 minutes
# Build maps with one, two and three components. Compare nearest-neighbour agreement with all five features and identify a track whose recommendation changes. Explain one mismatch using the original features.
#
# **Exit question** · What does high retained variance guarantee? Choose between “Much global variation remains” and “Every nearest neighbour survives”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m10-principal-component-analysis/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
