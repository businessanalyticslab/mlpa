# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#M02) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m02-linear-regression/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m02-linear-regression/lesson.py)
#
# # How long will this order take?
#
# **M02 · Simple linear regression**
#
# Dispatch proposes 10 minutes plus three minutes per kilometre. Fit a rival line, compare errors and check if rainy days expose a systematic blind spot.
#
# **Simulated data** · One completed order in sequence. [CSV](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/delivery.csv) · [Field guide](https://github.com/businessanalyticslab/mlpa/tree/main/data#delivery). The setup recreates these rows offline.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M02.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m02)

# %%
# ## Why a straight line is a useful first model
#
# Imagine standing beside dispatch with a ruler and a map. An order needs time for preparation before anyone travels. Each extra kilometre then adds travel time. A line expresses these two parts separately. Write **predicted minutes = b + w × kilometres**. The intercept b sets the starting level and the weight w sets the increase per kilometre. At b = 10 and w = 3, a five-kilometre order takes 25 predicted minutes. Increasing the slope to four adds five minutes on this route but ten minutes on a ten-kilometre route.
#
# The model makes a simplifying assumption. A kilometre has the same incremental effect at both distances. This may fail when long routes enter faster roads or cross a congested bridge. A good fit is evidence about prediction in these data. It does not isolate the causal effect of moving the destination.
#
# ### How training chooses a line
#
# Start with three illustrative orders. Distances are 1, 2 and 3 km. Times are 13, 17 and 18 minutes. For a candidate line calculate an error at every point, square each one, then add. The squares make a miss of four minutes count as much as four misses of two minutes. Positive and negative mistakes cannot cancel.
#
# | Candidate | Predicted minutes | Residuals | Sum of squares |
# |---|---|---|---:|
# | Always 16 | 16, 16, 16 | −3, 1, 2 | 14 |
# | 10 + 3x | 13, 16, 19 | 0, 1, −1 | 2 |
# | 11 + 2.5x | 13.5, 16, 18.5 | −0.5, 1, −0.5 | 1.5 |
#
# The last line goes through the point of averages, (2,16). The centred distances are −1, 0, 1. The centred times are −3, 1, 2. Their paired products sum to 5. Divide by the sum of squared centred distances, 2, to get a slope of 2.5. Subtract 2.5 × 2 from 16 to get the intercept 11. The full lab performs exactly these operations on 300 orders.
#
# ### What should the manager report?
#
# For the last line, mean squared error is 1.5/3 = 0.5 squared minutes. Taking its square root gives an RMSE of about 0.71 minutes. Mean absolute error is 1/3 minute. An R² compares squared errors with always predicting the observed mean. Here 1 − 1.5/14 is about 0.893. That is a relative reduction in squared error on this tiny sample, not an 89.3% probability of getting an order right. On new data R² can be negative.
#
# **Diagnostic.** A curved pattern in residuals suggests missing curvature. A widening fan warns that the range of plausible arrival times grows with distance. If rain separates the residuals into two bands, try a rain indicator as a second input. This is the transition from simple to multiple regression.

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
# ## 01 / Draw a line by hand
# Write predicted time as intercept + slope × distance. The intercept is the fitted time at zero km. The slope is extra minutes per kilometre. A residual is actual minus predicted. Positive means the promise was too short.

# %%
train, valid = df.iloc[:300], df.iloc[300:450]
hand = 10 + 3*valid.km
print(pd.DataFrame({"actual":valid.minutes,"hand":hand,"residual":valid.minutes-hand}).head())

# %%
# ### Calculate a loss by hand
#
# |Distance (km)|Observed (min)|Predicted (min)|Residual|
# |---|---|---|---|
# |2|18|16|+2|
# |5|21|25|−4|
# |8|36|34|+2|
#
# For these illustrative orders the mean signed residual is zero. MAE is 8/3 minutes and mean squared error is 24/3 squared minutes. Squaring makes the four-minute miss count four times as much as either two-minute miss.

# %%
# ## 02 / Fit by least squares
# Squaring avoids cancellation of early and late arrivals. The least-squares slope divides the sum of centred distance-time products by the sum of squared centred distances. The intercept forces the line through the training means.

# %%
x,y = train.km,train.minutes
slope = ((x-x.mean())*(y-y.mean())).sum()/((x-x.mean())**2).sum()
intercept = y.mean()-slope*x.mean()
fit = intercept + slope*valid.km
print("Intercept and slope",round(intercept,2),round(slope,2))
for name,p in [("Median",train.minutes.median()),("Hand",hand),("Fit",fit)]:
    print(name,"MAE (min)",round((valid.minutes-p).abs().mean(),2))

# %%
# Mean absolute error averages the size of mistakes in minutes. The fitted line minimises squared training errors. A lower validation MAE is possible but never guaranteed.
# ## 03 / Read the residuals

# %%
err = valid.minutes-fit
fig, axes = plt.subplots(1,2,figsize=(10,4))
axes[0].scatter(valid.km,valid.minutes,alpha=.5)
line = np.array([1,12])
axes[0].plot(line,intercept+slope*line,color="#D55E00",label="Fit")
axes[0].plot(line,10+3*line,ls="--",color="black",label="Hand")
axes[0].set(xlabel="km",ylabel="Minutes")
axes[0].legend()
for flag in [0,1]:
    mask = valid.rain==flag
    axes[1].scatter(valid.km[mask],err[mask],label=["Dry","Rain"][flag],alpha=.6)
axes[1].axhline(0,color="grey")
axes[1].set(xlabel="km",ylabel="Residual (minutes)")
axes[1].legend()
plt.tight_layout()
plt.show()
print(err.groupby(valid.rain).mean())

# %%
# Rainy deliveries sit higher. A positive mean residual indicates underestimation. Try a separate rain term before adding complicated distance curves. Avoid interpreting the intercept as measured packing time because the sample starts at one kilometre.

# %%
# ## Reading the result
# Both lines round to 3.04 minutes of MAE. The fitted line underestimates rainy trips by 5.41 minutes on average and overestimates dry trips by 0.94 minutes.

# %%
# ## In class · 15 minutes
# The app wants to limit underestimates over five minutes. Add buffers of 0, 2 and 5 minutes to the hand line. Compare MAE and breach rates by weather. Recommend a policy with evidence.
#
# **Exit question** · What does a +7 minute residual mean? Choose between “Seven minutes later than predicted” and “Seven minutes earlier”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m02-linear-regression/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
