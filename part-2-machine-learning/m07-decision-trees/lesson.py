# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#M07) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m07-decision-trees/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m07-decision-trees/lesson.py)
#
# # Can you beat a decision tree?
#
# **M07 · Decision trees and overfitting**
#
# Write a cancellation rule a receptionist could use. Give the model the same three inputs and ask how much accuracy each extra question buys.
#
# **Simulated data** · One booking known at reservation time. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#bookings). The setup recreates these rows offline.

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
# ## 01 / Commit to a human rule
# If a guest booked more than 60 days ahead without paying a deposit, predict cancellation. Save that score before inspecting a tree.

# %%
X, y = df[["lead","prepaid","nights"]],df.cancelled
valid = X.iloc[600:800]
truth = y.iloc[600:800]
human = (valid.lead>60)&(valid.prepaid==0)
print("Human accuracy",(human==truth).mean())

# %%
# ### Calculate impurity reduction
#
# |Node|Cancel|Stay|Gini|
# |---|---|---|---|
# |Parent|5|5|0.50|
# |Prepaid|1|4|0.32|
# |Unpaid|4|1|0.32|
#
# For these ten illustrative bookings the weighted impurity is 0.5 × 0.32 + 0.5 × 0.32. The split reduces impurity by 0.18. Compare that gain against another possible question.

# %%
# ## 02 / Choose a split
# At each node the tree seeks a question that reduces weighted child impurity. For two classes, Gini impurity is 2p(1−p), where p is the cancellation fraction. A pure group has zero impurity and an even split gives 0.5. Weight by child size so a tiny pure leaf cannot dominate.

# %%
from sklearn.tree import DecisionTreeClassifier, export_text
tree = DecisionTreeClassifier(max_depth=2,random_state=7)
tree.fit(X.iloc[:600],y.iloc[:600])
print(export_text(tree,feature_names=list(X.columns)))
print("Root impurity",tree.tree_.impurity[0])
print("Leaf",tree.apply(valid.iloc[:1]),"Risk",tree.predict_proba(valid.iloc[:1])[0,1])

# %%
# ## 03 / Stop before memorisation
# An overly shallow tree can miss structure, a form of bias. A deep tree can move its boundaries substantially when a few observations change, a form of variance.

# %%
scores = []
for depth in range(1,16):
    t = DecisionTreeClassifier(max_depth=depth,random_state=7).fit(X.iloc[:600],y.iloc[:600])
    scores.append([depth,t.score(X.iloc[:600],y.iloc[:600]),t.score(valid,truth)])
curve = pd.DataFrame(scores,columns=["depth","train","validation"])
print(curve.loc[curve.validation.idxmax()])
curve.plot(x="depth",marker="o",ylabel="Accuracy",ylim=(0,1))
plt.axhline((human==truth).mean(),ls="--",color="grey",label="Human")
plt.legend()
plt.show()

# %%
# The first validation maximum favours the shallower tree in a tie. Repeatedly choosing a depth on the same validation rows makes that score optimistic. Save the untouched batch for the final model.

# %%
# ## Reading the result
# Depth two reaches 74.5% validation accuracy. Additional splits need evidence of improvement outside training.

# %%
# ## In class · 15 minutes
# Compare minimum leaf sizes of 1, 10 and 40 at depth eight. Trace a decision for a prepaid seven-night booking made 80 days ahead. Report the leaf size, estimated risk and a reason to distrust a tiny leaf.
#
# **Exit question** · What impurity does a pure node have? Choose between “Zero” and “One half”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m07-decision-trees/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
