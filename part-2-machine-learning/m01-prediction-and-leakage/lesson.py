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
#
# ![A courier navigates a rainy route between the café and a hotel.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/illustrations/dispatch.png)
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M01.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m01)

# %%
# ## What does a machine actually learn?
#
# A dispatcher can write a rule such as “warn the customer when the route exceeds nine kilometres.” A learning algorithm takes historical examples, compares candidate rules and chooses one according to a numerical criterion. The **algorithm** is the procedure for finding the rule. The **model** is what remains after fitting, ready to accept a new order. The **policy** decides how to act on its output. You can change the warning threshold without teaching the model anything new.
#
# ### Turn the business question into rows
#
# Picture one order placed at 12:10. The route is eight kilometres and it is raining. It arrives at 12:54. The input row is a set of features available at 12:10. Its later label is 44 minutes. If the service promise is 40 minutes, we could instead label this order 1 for late. The same order supports two different models.
#
# | Question | Target or feedback | Form of learning |
# |---|---|---|
# | When will lunch arrive? | Observed minutes | Supervised regression |
# | Will it exceed 40 minutes? | Late or on time | Supervised classification |
# | Which customers behave similarly? | No assigned group | Unsupervised clustering |
# | Which offer should we try next? | Response to the offer actually shown | Sequential learning from rewards |
#
# **Features** are commonly written as X, with one row per order and one column per attribute. The letter y denotes the target values in the same row order. A single order can have multiple inputs and just one target. Shuffling X separately from y destroys that connection.
#
# ### Learning, choosing and examining
#
# Consider three rules predicting a duration of 30, 40 and 50 minutes for our 44-minute trip. Their absolute errors are 14, 4 and 6. If every error minute costs the same, the middle rule does best here. Across a fleet we need a summary over many trips. The quantity used to penalise an error is called a **loss**. Fitting searches for parameters that make training loss small. Even perfect recall of yesterday’s orders would be useless if tomorrow’s orders are different.
#
# Use **training** data to learn, **validation** data to choose settings and **test** data to estimate performance after your choices are frozen. Think of exercises, a mock exam and an unseen exam. Repeatedly revising the model in response to the final score turns the exam into another practice set. Here the most recent period also lets us ask whether the operating environment changed.
#
# ### Read the lab without knowing decision trees yet
#
# The tree asks questions such as “Is the trip longer than nine kilometres?” It uses historical labels to decide which questions help most. A depth limit restricts how many successive questions it can ask. In the lab, `fit` learns from old orders and `predict` applies the learned questions to unseen inputs. M07 opens the tree and explains how it selects questions.
#
# **Pause.** The platform records its final refund amount perfectly. Can you use it to forecast late orders at checkout? No. Availability at the moment of action matters more than its correlation with the outcome.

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
