# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#M01) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m01-prediction-and-leakage/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m01-prediction-and-leakage/lesson.py)
#
# # What do we know at checkout?
#
# **M01 · ML workflow and leakage**
#
# A checkout screen must warn customers about deliveries over 40 minutes. Decide which information is available when the promise is made. Keep the final 150 orders for the later monitoring lesson.
#
# **Simulated data** · One completed order in sequence. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/delivery.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#delivery). The setup recreates these rows offline.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(27)
n = 600
km = rng.uniform(1,12,n).round(1)
rain = rng.binomial(1,.22,n)
zone = rng.choice(["Central","Outer"],n)
later = np.arange(n)>=450
minutes = np.round(9+3*km+6*rain+rng.normal(0,3,n)+later*(zone=="Outer")*11,1)
df = pd.DataFrame(dict(km=km,rain=rain,zone=zone,minutes=minutes,
                       support=(minutes>40).astype(int),batch=np.where(later,"New","Old")))
print(df.head().to_string(index=False))

# %%
# ## 01 / Write the prediction contract
# A feature is an input available at decision time. The label is the outcome learned later. Predicting minutes is regression. Predicting whether a deadline is missed is classification. Both are supervised because past labels guide learning. Grouping customers without such a label is unsupervised.

# %%
old = df.iloc[:450].copy()
old["late"] = (old.minutes > 40).astype(int)
print(old.head())
print(old.late.value_counts())

# %%
# At checkout the system knows distance, zone and rain. Minutes and the simulated support flag arrive later. Training on information from the future is target leakage.

# %%
# ### Draw the feature timeline
#
# |Moment|Available field|Use at checkout?|
# |---|---|---|
# |Before payment|Delivery distance|Yes|
# |Checkout|Current rain flag|Yes|
# |After arrival|Duration|Target only|
# |After complaint|Support flag|No|
#
# A feature is admissible only if the same value would exist when the live decision is made. A later database export can obscure this timing.

# %%
# ## 02 / Challenge a baseline
# Train on the first 300 orders and validate on the next 150. Keep the validation rows out of fitting. A constant majority decision provides a baseline. Accuracy gives each order one vote, even when missing a late delivery is expensive.

# %%
from sklearn.tree import DecisionTreeClassifier
train, valid = old.iloc[:300],old.iloc[300:]
def predict(cols):
    tree = DecisionTreeClassifier(max_depth=3,random_state=4)
    tree.fit(train[cols],train.late)
    return tree.predict(valid[cols])
pred = {"Majority":np.repeat(train.late.mode()[0],len(valid)),
        "Checkout":predict(["km","rain"]),"Leaked":predict(["km","rain","support"])}
scores = {}
for name,p in pred.items():
    scores[name] = (p==valid.late).mean()
    print(name,round(scores[name],3),"missed late",((p==0)&(valid.late==1)).sum())

# %%
# ## 03 / Find the shortcut

# %%
print(pd.crosstab(old.support,old.late))
plt.bar(scores.keys(), scores.values(),color=["grey","#0072B2","#D55E00"])
plt.ylim(0,1)
plt.ylabel("Validation accuracy")
plt.title("A perfect score from a future field")
plt.show()

# %%
# In this simulation every late order generates a support flag. Even a correct chronological split cannot rescue an unavailable feature. Reserve a final test batch for one evaluation after the workflow is fixed.

# %%
# ## Reading the result
# The majority rule misses 34 late orders. The checkout tree misses 12. The perfect model relies on a later field.

# %%
# ## In class · 15 minutes
# Draw a checkout → arrival → complaint timeline. Create a 35-minute target, compare distance alone with distance plus rain, and count missed late orders. Explain why support is still invalid even if it no longer perfectly matches.
#
# **Exit question** · Which field leaks the future? Choose between “Complaint after delivery” and “Rain at checkout”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m01-prediction-and-leakage/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
