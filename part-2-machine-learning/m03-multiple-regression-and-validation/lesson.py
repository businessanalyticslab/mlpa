# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#M03) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m03-multiple-regression-and-validation/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m03-multiple-regression-and-validation/lesson.py)
#
# # What is a fair used-bike listing price?
#
# **M03 · Multiple regression and validation**
#
# A resale market needs a guide price for a three-year-old road bicycle. Handle missing mileage, represent frame type and decide when to withhold an estimate.
#
# **Simulated data** · One used bicycle listing. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bikes.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#bikes). The setup recreates these rows offline.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
rng = np.random.default_rng(36)
age = rng.integers(1,9,240)
km = np.maximum(100,age*550+rng.normal(0,550,240)).round()
kind = rng.choice(["Road","City","Trail"],240)
price = 17000-900*age-.6*km+3800*(kind=="Road")+2000*(kind=="Trail")+rng.normal(0,850,240)
km[::11] = np.nan
df = pd.DataFrame(dict(age=age,km=km,type=kind,price=price.round()))
print(df.head().to_string(index=False))

# %%
# ## 01 / Inspect before fitting
# Use the first 200 listings for development. Reserve 40 for a final check. Missing distance is unknown, so filling it with zero would imply a brand-new bicycle.

# %%
X = df[["age","km","type"]]
y = df.price
print(X.iloc[:200].isna().sum())
print(df.iloc[:200].groupby("type").price.median())

# %%
# ### Encode a frame type
#
# |Frame|City|Road|Trail|
# |---|---|---|---|
# |City|1|0|0|
# |Road|0|1|0|
# |Trail|0|0|1|
#
# Giving City, Road and Trail scalar IDs of 1, 2 and 3 imposes an arbitrary order. Indicators let the model learn a separate contribution. With an intercept and all indicators, ridge regularisation stabilises the redundant representation.

# %%
# ## 02 / Build a pipeline
# Multiple regression adds weighted terms for several features. One-hot encoding gives each type its own indicator. Standardisation puts numeric predictors on comparable scales. Ridge adds a penalty proportional to the sum of squared coefficients. Large alpha shrinks coefficients more strongly.
#
# A pipeline refits the median, scale and category vocabulary inside each training fold. Otherwise the validation data could influence preparation.

# %%
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
numbers = make_pipeline(SimpleImputer(strategy="median"),StandardScaler())
prep = ColumnTransformer([("num",numbers,["age","km"]),
                          ("cat",OneHotEncoder(handle_unknown="ignore"),["type"])])
search = GridSearchCV(make_pipeline(prep,Ridge()),{"ridge__alpha":[.1,1,10,100]},
                      scoring="neg_mean_absolute_error",cv=5)
search.fit(X.iloc[:200],y.iloc[:200])
print(search.best_params_)
print("CV MAE INR",(-search.cv_results_["mean_test_score"]).round())

# %%
# Five-fold validation trains on four fifths and scores the remainder, rotating through every fold. Scikit-learn maximises scores, so we reverse the sign to read errors in rupees.
# ## 03 / Quote with limits

# %%
actual = y.iloc[200:]
pred = search.predict(X.iloc[200:])
print("Holdout MAE",round((actual-pred).abs().mean()))
print("Median baseline",round((actual-y.iloc[:200].median()).abs().mean()))
query = pd.DataFrame({"age":[3,14],"km":[1500,9000],"type":["Road","Road"]})
print(query.assign(estimate=search.predict(query).round()))
print(X.iloc[:200][["age","km"]].agg(["min","max"]))
plt.scatter(actual,pred)
limits = [actual.min(),actual.max()]
plt.plot(limits,limits,"--",color="grey")
plt.xlabel("Listed INR")
plt.ylabel("Predicted INR")
plt.title("Above the diagonal means a higher suggested price")
plt.show()

# %%
# Reject the 14-year estimate because it extrapolates well beyond the observed age range. Even the supported quote estimates asking prices. A completed-sale price would need a different target.

# %%
# ## Reading the result
# The holdout MAE drops from ₹2,634 to ₹617. The 14-year query exceeds both training limits, eight years and 5,627 km.

# %%
# ## In class · 15 minutes
# Use only the 200 development rows. Compare age alone with age plus type using the same five folds. Quote a City and a Road bicycle of equal age. Explain why the estimated difference cannot establish a causal premium.
#
# **Exit question** · Where should the imputer learn the median? Choose between “Within each training fold” and “On the entire dataset”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m03-multiple-regression-and-validation/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
