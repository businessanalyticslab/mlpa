# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#M06) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m06-nearest-neighbours/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m06-nearest-neighbours/lesson.py)
#
# # Can classmates act as a classifier?
#
# **M06 · Nearest neighbours**
#
# Stand beside a classmate with a similar booking. Does a difference of one night matter as much as one day of advance notice? Use two variables to make distance visible.
#
# **Simulated data** · One booking known at reservation time. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#bookings). The setup recreates these rows offline.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M06.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m06)

# %%
# ## Classification by resemblance
#
# A reservation arrives with 30 days of advance notice and four nights booked. Ask the team to find similar past guests. Each similar guest supplies an observed result. K-nearest neighbours turns this intuition into a procedure. Store the training rows, measure the distance from the new row to each one, rank the distances, select the first k and take a vote. Most work happens at prediction time, so storing many guests can make live predictions slow.
#
# ### Construct the neighbourhood
#
# Imagine plotting advance notice horizontally and nights vertically. To reach a booking at (33, 8) from (30, 4), walk three units across and four up. The straight-line distance is the square root of 3² + 4², or five. Manhattan distance adds the absolute moves, giving seven. Both depend on units. Treating one day as equivalent to one night is a decision about what similarity means.
#
# Standardisation subtracts each training mean and divides by its training standard deviation. When calculating a difference, the means cancel. If the training spread is 30 days and two nights, a change of ten days contributes a third of a standard deviation and a change of four nights contributes two. That can reverse the nearest neighbour. Reuse the same scale for future guests.
#
# ### Why the map has boundaries
#
# Imagine sliding a new booking across the map. As long as its nearest neighbours remain the same, its vote stays unchanged. When a different point enters the neighbourhood, the vote can jump. With k = 1 every training point owns a region. This flexibility can follow noise. With k equal to all bookings, every guest receives the same majority prediction. Between these extremes, select k on validation data.
#
# A vote of four cancellations among five neighbours gives 0.8 for that neighbourhood. The result can be unstable when there are few examples. An alternative gives closer guests more weight. If several identical records carry different labels, distance alone cannot separate them. Investigate omitted drivers such as prepaid status.
#
# **Test your intuition.** Add a random customer ID as a numerical input. Large ID differences can overwhelm the legitimate distance. Scaling the ID still adds meaningless variation. Choose useful features before standardising. In many dimensions it also becomes harder to find genuinely close examples. M10 explores feature compression.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(85)
lead = rng.integers(1,121,1000)
prepaid = rng.binomial(1,.46,1000)
nights = rng.integers(1,9,1000)
z = -2.4 + .029*lead - 1.2*prepaid + .7*(nights>5)
df = pd.DataFrame(dict(lead=lead,prepaid=prepaid,nights=nights,
                       cancelled=rng.binomial(1,1/(1+np.exp(-z)))))
print(df.head().to_string(index=False))

# %%
# ## 01 / Vote by distance
# For two features, Euclidean distance is the square root of the sum of squared differences. Each of the k closest labelled examples votes. The largest vote wins. Compare a query at 30 days and four nights with two alternatives.

# %%
query = np.array([30,4])
others = np.array([[31,8],[40,4]])
print("Raw distances",np.linalg.norm(others-query,axis=1))
print("In months",np.linalg.norm((others-query)/[30,1],axis=1))

# %%
# A change of units flips the nearest booking. Dividing differences by the training standard deviations makes both dimensions comparable. Equal scale still leaves a modelling choice about relevance.

# %%
# ### Count a neighbourhood vote
#
# |Neighbour rank|Class|Votes for cancellation so far|
# |---|---|---|
# |1|Stay|0 of 1|
# |2|Cancel|1 of 2|
# |3|Cancel|2 of 3|
#
# This illustrative guest changes from Stay at k = 1 to Cancel at k = 3. For an even k, ties need a rule. Larger k can also blend dissimilar guests.

# %%
# ## 02 / Plot the regions
# Fit to 600 bookings. The background approximates the predicted probability of cancellation over a grid. Horizontal position represents lead time. Small k can follow individual labels too closely.

# %%
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
X = df[["lead","nights"]].to_numpy()
y = df.cancelled.to_numpy()
a,b = np.meshgrid(np.arange(1,121),np.arange(1,9))
grid = np.c_[a.ravel(),b.ravel()]
fig,axes = plt.subplots(1,3,figsize=(11,3))
for ax,label,clf in zip(axes,["Raw 9","Scaled 9","Scaled 51"],
    [KNeighborsClassifier(9),make_pipeline(StandardScaler(),KNeighborsClassifier(9)),
     make_pipeline(StandardScaler(),KNeighborsClassifier(51))]):
    clf.fit(X[:600],y[:600])
    p = clf.predict_proba(grid)[:,1].reshape(a.shape)
    im = ax.pcolormesh(a,b,p,cmap="Blues",vmin=0,vmax=1,shading="nearest")
    ax.set(title=label,xlabel="Lead days")
    print(label,round(clf.score(X[600:800],y[600:800]),3))
axes[0].set_ylabel("Nights")
fig.colorbar(im,ax=axes,label="Cancellation vote share")
plt.show()

# %%
# ## 03 / Inspect an individual vote

# %%
dist,indices = clf[-1].kneighbors(clf[0].transform([query]))
print(df.iloc[indices[0][:5]][["lead","nights","cancelled"]])
print("Full vote",y[indices[0]].mean())

# %%
# The last model uses 51 votes, even though the preview displays five. Smoother regions can hide local patterns. Compare against the majority baseline before arguing for extra complexity.

# %%
# ## In class · 15 minutes
# Act as five bookings. Hold a vote using k = 1, 3 and 5. Then test these values on the validation set with and without scaling. Identify a prediction that switches.
#
# **Exit question** · What changes when days become months? Choose between “Raw distance weights” and “The observed outcome”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m06-nearest-neighbours/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
