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
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M03.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m03)

# %%
# ## How several inputs become one price
#
# A road bicycle and a city bicycle may have the same age and different asking prices. A single line through age averages over those differences. Multiple regression assigns a weight to each input and adds the contributions. With two numerical inputs, picture a tilted plane above a floor whose axes are age and mileage. More predictors extend the same calculation into dimensions we cannot draw.
#
# Consider an illustrative rule in raw units. Start at ₹17,000. Deduct ₹900 per year and ₹0.60 per kilometre. Add ₹3,800 for a Road frame or ₹2,000 for a Trail frame, using City as the reference. A three-year-old Road bicycle with 1,500 km gives 17,000 − 2,700 − 900 + 3,800 = ₹17,200. This is a worked example. The fitted pipeline below estimates its own coefficients.
#
# ### What does holding other inputs fixed mean?
#
# A weight describes a comparison at the same values of the other features. Holding mileage and type fixed, an extra year reduces the example estimate by ₹900. Comparing an old, heavily used City bike with a newer Road bike changes three inputs together. The price gap between them cannot be assigned to age alone.
#
# The additive rule also assumes the same depreciation for every frame. If Road frames lose value more slowly, multiply age by a Road indicator and include that product as an **interaction**. Its coefficient changes the age slope only for Road bikes. Validate this extra flexibility on held-out examples.
#
# ### Why shrink coefficients?
#
# Age and mileage often rise together. A model can assign a large negative weight to age and compensate with a mileage weight while barely changing predictions for typical listings. In another sample the weights may swing. This is multicollinearity. Ridge asks how well a model fits **and** how large its weights are. Its objective is the sum of squared misses plus alpha times the sum of squared weights, excluding the intercept.
#
# For two standardised candidate models, suppose the first has error 100 and squared-weight sum 20. The second has error 106 and squared-weight sum 4. At alpha = 1 the scores are 120 and 110. The smaller score wins. At alpha = 0 the first wins. Standardisation prevents the choice of kilometres versus metres from silently changing that penalty. Lasso instead penalises absolute weights and can set some exactly to zero.
#
# ### Follow one fold
#
# Split the 200 development rows into five groups of 40. For each turn, 160 rows determine the median, scale, categories and regression weights. Transform the other 40 using those learned quantities. Repeat for each alpha. After selecting alpha, the search refits on all 200. The final 40 test listings have never voted on that choice.
#
# **Check yourself.** What if a new frame type arrives? The encoder can return zeros for its indicators. That avoids a software error but supplies no evidence about the new category’s premium. Route it for manual pricing.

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
