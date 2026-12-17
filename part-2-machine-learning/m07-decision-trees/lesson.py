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
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M07.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m07)

# %%
# ## How a machine writes a rule book
#
# Picture the receptionist asking one question at a time. The first question sits at the **root**. Each answer takes a branch to another question or a **leaf**. At the leaf we have a group of training reservations. The fraction cancelled supplies the risk estimate. Following one path is enough to explain a prediction.
#
# ### Where do the questions come from?
#
# Sort the observed lead times. Between adjacent distinct values consider candidate thresholds. A threshold of 60.5 sends integer lead times up to 60 left and those of 61 or more right. For a binary prepaid indicator, 0.5 separates zero from one. Repeat for each available feature. Compare how mixed the labels are before and after each proposed split.
#
# Gini impurity can be understood by randomly assigning a label according to the proportions in the leaf and comparing it with another independent draw. If the cancellation fraction is p, a disagreement happens as cancel then stay, or stay then cancel. Together their probability is 2p(1−p). A half-and-half node gives 0.5. At p = 0.9 it gives 0.18.
#
# A split producing a pure group of one can leave almost everyone else in a mixed group. Weight the child impurities by their shares of the parent before subtracting from the parent impurity. This protects against giving a tiny pure node equal influence. Entropy is another criterion that rewards reducing uncertainty. The selected criterion changes how the algorithm values a split.
#
# ### Why a rule can look convincing and still fail
#
# The standard tree makes the best immediate split it can find, then repeats separately inside each child. This greedy procedure does not search every possible final tree. It can discover an interaction by asking about lead time only among unpaid guests. It can also create a path that describes one unusual person.
#
# **Depth** limits how many questions a guest faces. **Minimum leaf size** requires a minimum evidence base at the end of each path. **Pruning** removes branches when the improvement is too small to justify their complexity. Choose these settings with validation data. A leaf with one cancellation out of one reports the same fraction as a leaf with 100 cancellations out of 100, with very different uncertainty.
#
# **Check yourself.** A leaf contains 7 cancellations and 13 stays. Its risk is 0.35. A majority vote predicts stay, but a hotel using a 0.30 action threshold would call. The policy can change while the tree stays exactly the same.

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
