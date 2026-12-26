# Python cell script · P07 · Statistics and uncertainty
# https://businessanalyticslab.github.io/mlpa/guides/P07.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/P07.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p07-distributions-and-sampling/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p07-distributions-and-sampling/practice.ipynb)
# # P07 · Statistics and uncertainty
#
# ### Whose wait is typical?
#
# Five deliveries take 20, 21, 22, 23 and 64 minutes. The manager wants to advertise an average wait. What will most customers recognise?

# %%
import numpy as np

wait = np.array([20, 21, 22, 23, 64])
print(np.mean(wait), np.median(wait), sum(wait > 30))

# The mean is 30 minutes and the median is 22. One customer waited over an hour. Report the middle experience and the failure rate separately.
#
# **Check yourself.** What changes if the last trip takes another 20 minutes?
#
# **Reasoning.** The mean rises by four minutes. The median and share above 30 minutes stay the same.
# ![What is the customer asking? Typical — How long is a usual wait?. Risk — Will I miss a deadline?.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/P07.png)
# ### The full case
#
# The median delivery is faster, yet a customer waits eighty minutes. Which measure belongs on a service promise and how certain can the team be with twenty trips in each period?
#
# ### Before you begin
#
# Know how to filter arrays and calculate a mean. We use simulated deliveries and additional small probability examples. Every random experiment uses a specified sampling plan.
#
# Use the interactive guide to read, search and try the experiments without an account. For editable code, open the lesson in Colab, save a copy and run the first cell with Shift + Enter. The output belongs to the code directly above it. A saved result can remain visible after you disconnect. Run from the beginning whenever you reopen the notebook so that the names in memory match the examples.
#
# In Spyder, open the lesson script, place the cursor in the first block and use Run cell. Work down the file. Compare the console or Plots pane with the illustrated guide. For a local installation use the [course requirements](https://github.com/businessanalyticslab/mlpa/blob/main/requirements.txt). If a module cannot be found, check which Python interpreter your editor uses.
#
# ### Study plan
#
# | Session | Sections | Focus |
# |---|---|---|
# |1|01–06|Describe a sample|
# |2|07–12|Explore spread|
# |3|13–18|Model uncertainty|
# |4|19–24|Evaluate policies|
#
# Finish each session by explaining one output to a classmate without showing the code. After the four sessions, use sections 25–30 to test assumptions and the final assignment to make your own recommendation. In a short class, complete one session and one experiment, then use the worked answers for revision.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 25–31 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p07-distributions-and-sampling/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p07-distributions-and-sampling/lesson.py)
# ## 01 · Begin with the population
#
# A dispatcher has twenty journey times before a change and twenty afterwards. A population is the set we want to describe, such as all future deliveries in a service zone. A sample is what we observed. A statistic summarises the sample. A parameter describes the population. The gap between the two matters when promising a delivery time.

# %%
import numpy as np
import pandas as pd

old = np.array(
    [
        21,
        22,
        25,
        26,
        27,
        27,
        28,
        29,
        30,
        30,
        31,
        31,
        32,
        32,
        33,
        34,
        35,
        37,
        39,
        43,
    ]
)
print(old)

# ### Read the code
#
# **`import`**  An import makes another module available in the running process. An alias such as np is just a shorter local name. Run the import cell after every restart. If the module is missing, install the package in the environment used by this notebook.
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.
#
# **`print`**  A print call displays each argument from left to right. A comma separates arguments in the call. Python normally puts a space between displayed values and a newline after the last one. To reuse a calculation, give its value a name before printing it.

# %%
new = np.array(
    [
        16,
        17,
        18,
        19,
        19,
        20,
        21,
        22,
        22,
        23,
        23,
        24,
        24,
        25,
        26,
        27,
        28,
        51,
        60,
        80,
    ]
)
print(new)


# %%
print(old.size, new.size, np.unique(new).size)

# Repeated times are legitimate observations. Removing repeats would change the relative frequency of ordinary trips. The values are sorted for inspection. Their positions provide no evidence about the time of day or the identity of a courier.
#
# **Check yourself.** Can we generalise to busy weekends?
#
# **Reasoning.** Only if the sampling design supports that comparison. Ask when journeys were recorded and whether cancelled or uncompleted trips were excluded.
# ## 02 · Measurement scales
#
# A branch name identifies a category. A satisfaction rating has an order but its adjacent gaps may not be comparable. Elapsed minutes have a meaningful zero, so forty minutes really is twice twenty. Numeric storage alone cannot tell us which summaries make sense.

# %%
codes = pd.Series([1, 1, 2, 3, 3])
print(codes.value_counts().sort_index())

# ### Read the code
#
# **`Series`**  A Series combines a one-dimensional sequence with an index. A comparison returns a labelled Boolean Series. Use matching row labels when applying it to another object or explicitly check the alignment first.
#
# **`value_counts`**  A frequency table counts observed occurrences, normally in descending frequency order. Pass dropna=False to expose missing entries. With normalize=True the denominator depends on which records survived the selection.

# %%
rating = pd.Categorical(
    ["good", "poor", "good", "fair"],
    categories=["poor", "fair", "good"],
    ordered=True,
)
print(rating.min(), rating.max())

# ### Read the code
#
# **`min`**  For several inputs this returns the smallest. For an iterable it can also choose the element with the smallest value of a supplied key function. That distinction lets you retrieve a decision such as production quantity rather than its cost.
#
# **`max`**  When applied to a sequence this retrieves its largest element under the chosen ordering. Matched maxima can be important even though one result is returned. Check for a tie before assigning a single winner.

# %%
print(new.min(), new.max(), new.max() / new.min())

# A frequency table describes branch codes without inventing an average branch. The ordered rating can be sorted according to meaning. The slowest observed new trip takes five times as long as the fastest.
#
# **Check yourself.** Would the same ratio interpretation work for degrees Celsius?
#
# **Reasoning.** Its zero is conventional. Differences in temperature can be meaningful even when ratios of readings are misleading.
# ## 03 · Frequency and relative frequency
#
# A distribution tells us which values occur and how often. For a small sample show individual times alongside counts. A relative frequency divides a count by the number of observations. A cumulative frequency adds all counts up to a boundary.

# %%
values, counts = np.unique(new, return_counts=True)
print(values, counts)


# %%
print(pd.Series(new).value_counts(normalize=True).sort_index().round(2))


# %%
print(np.cumsum(counts) / len(new))

# ### Read the code
#
# **`len`**  Length counts the outermost entries. For text it counts characters, for a list it counts items, for a DataFrame it counts rows and for a dictionary it counts distinct keys. Decide which unit of observation the result represents.
# A time observed twice contributes ten percent of twenty trips. The final cumulative proportion reaches one. Cumulative values answer questions about a deadline directly when the service promise includes the deadline itself.
#
# **Check yourself.** How many new journeys finish within 28 minutes?
#
# **Reasoning.** Seventeen of twenty. The next observed time is 51 minutes. A five-minute increase to a 28-minute promise would cover no additional observed trips.
# ## 04 · Arithmetic and weighted means
#
# Imagine pooling all minutes and distributing them evenly among deliveries. That equal share is the arithmetic mean. It is useful for total workload because multiplying it by the number of deliveries returns total minutes. Averages from different-sized groups require weights.

# %%
print(new.sum(), new.sum() / len(new), new.mean())

# ### Read the code
#
# **`sum`**  Adding a collection is meaningful when its entries share a unit and refer to nonoverlapping contributions. For a table or array specify the direction if there is any ambiguity. For incomplete data inspect the missing-value policy.
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.

# %%
print(old.mean(), new.mean(), new.mean() - old.mean())


# %%
print(np.average([20, 40], weights=[90, 10]), np.mean([20, 40]))

# ### Read the code
#
# **`average`**  A weighted average divides the sum of weighted values by the sum of weights. The inputs and weights need a shared ordering. Interpret a zero weight as exclusion from the target, and never divide by a zero total weight.
# Two routes averaging 20 and 40 minutes have an equal-route average of 30. With ninety trips on the first and ten on the second the experience of the average trip is 22 minutes. Always identify what receives equal weight.
#
# **Check yourself.** Why might a manager deliberately give routes equal influence?
#
# **Reasoning.** They may be assessing the average route manager or ensuring a small region receives attention. That target differs from a customer-weighted service measure.
# ## 05 · Median and mode
#
# The median divides ordered observations in half. For an even count, average the two central observations. The mode describes the most frequent recorded value. Several values can be tied, particularly when continuous times are rounded to whole minutes.

# %%
print(new[9:11], np.median(new), np.median(old))

# ### Read the code
#
# **`median`**  Sort the measurements first. For an odd count the middle observation determines the result. For an even count average the central pair. The median can resist an extreme value while still changing when many observations move together.

# %%
print(pd.Series(new).mode().tolist())


# %%
print(np.median(new[:-1]), np.mean(new[:-1]))

# The new median is 23 minutes. Removing the longest trip still leaves the centre near 23 but affects the mean more strongly. This sensitivity can be useful for planning total labour. A robust statistic can conceal an expensive delay.
#
# **Check yourself.** Which number would you put beside the median?
#
# **Reasoning.** Show a high percentile or the share exceeding a promised time. Two distributions with similar centres can have very different tails.
# ## 06 · Quantiles and interpolation
#
# A p-quantile marks a position in sorted data. With a common linear interpolation convention the zero-based position is (n−1) × p. At the 90th percentile of twenty times the position is 17.1. Interpolate one tenth of the way between positions 17 and 18.

# %%
p = 0.90
pos = (len(new) - 1) * p
print(pos, new[17:19])


# %%
print(new[17] + 0.1 * (new[18] - new[17]), np.quantile(new, p))

# ### Read the code
#
# **`quantile`**  The probability argument is a fraction between zero and one. With linear interpolation the result can lie between observations. Keep the chosen interpolation method consistent across groups and report how many measurements support the estimate.

# %%
print(
    np.quantile(new, p, method="higher"), np.quantile(new, p, method="lower")
)

# The linear estimate is 51.9 minutes. The two adjacent observed values are 51 and 60. A reporting convention can change a percentile substantially when the gap is large and the sample small. Specify the method when comparing dashboards.
#
# **Check yourself.** Did any recorded customer necessarily wait 51.9 minutes?
#
# **Reasoning.** No. A quantile can interpolate between observed times. For a contractual threshold count actual breaches directly.
# ## 07 · Range and interquartile range
#
# Spread describes how different the observations are. The range uses the two extremes. The interquartile range subtracts the lower quartile from the upper quartile, concentrating on the middle half of the distribution. Compare them before and after the dispatch change.

# %%
print(np.ptp(old), np.ptp(new))


# %%
lo, hi = np.quantile(new, [0.25, 0.75])
spread = hi - lo
print(lo, hi, spread)


# %%
print(np.diff(np.quantile(old, [0.25, 0.75])))

# ### Read the code
#
# **`diff`**  A first difference compares adjacent values in their current order. A sequence of differences therefore depends on sorting. A pandas result keeps the initial position with a missing value, while a NumPy difference normally shortens that axis.
# The new range stretches from sixteen to eighty minutes. The middle half occupies a much smaller span. A change that improves ordinary trips can coexist with extreme delays. The distance between quartiles uses the original unit, which makes it easy to explain.
#
# **Check yourself.** Would adding one exceptionally long trip double the IQR?
#
# **Reasoning.** It can change quartile positions but the magnitude of the extreme value alone does not determine the middle half. Recalculate with the additional observation.
# ## 08 · Variance and standard deviation
#
# Departures from the mean add to zero. Squaring prevents cancellation and gives greater influence to larger departures. The mean squared departure describes population variance for a complete finite set. For a usual sample estimate of population variance, divide by n−1 because the sample mean was estimated from these data.

# %%
deviations = new - new.mean()
print(deviations.sum().round(8), deviations[:4])


# %%
print((deviations**2).sum() / (len(new) - 1), new.var(ddof=1))

# ### Read the code
#
# **`var`**  Variance collects squared departures from a centre. It grows with the square of a unit conversion. A minutes-to-seconds change multiplies the variance by 3,600 while multiplying standard deviation by 60.

# %%
print(new.std(ddof=0), new.std(ddof=1), old.std(ddof=1))

# ### Read the code
#
# **`std`**  Specify the divisor convention through ddof. NumPy typically divides by n by default while pandas commonly uses n−1. The result is in the units of the measurement and describes the spread of observations.
# Variance is measured in squared minutes. Taking its square root returns to minutes. Pandas Series standard deviation and NumPy array standard deviation can use different default divisors. Specify ddof to make the comparison reproducible.
#
# **Check yourself.** Is standard deviation the average absolute error?
#
# **Reasoning.** No. Mean absolute deviation averages absolute departures directly. Squaring gives distant values extra influence before taking the square root.
# ## 09 · Flag possible outliers
#
# The conventional boxplot rule places fences 1.5 interquartile ranges beyond the quartiles. The whiskers extend to observed values within those fences. A flagged point is a prompt to investigate an unusual observation. It is not a licence to erase an unhappy customer.

# %%
lower = lo - 1.5 * spread
upper = hi + 1.5 * spread
print(lower, upper)


# %%
flag = (new < lower) | (new > upper)
print(new[flag])


# %%
print(new.mean(), new[~flag].mean())

# The three longest journeys trigger the rule. Excluding all three changes the population to the faster trips and removes the very failures the service manager cares about. Compare the original records with GPS times and operational notes.
#
# **Check yourself.** What if the longest time is a verified transcription mistake?
#
# **Reasoning.** Preserve the original field, record the correct value and source, and publish the reason for correction. Keep a sensitivity comparison when the evidence is incomplete.
# ## 10 · Visualise the distribution
#
# A histogram groups observations into intervals. Its appearance depends on interval width and boundaries. A common set of boundaries makes two periods comparable. An empirical cumulative distribution instead asks what share falls at or below every possible cutoff.

# %%
edges = np.arange(10, 91, 10)
print(np.histogram(new, bins=edges)[0])

# ### Read the code
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`histogram`**  The numerical histogram returns counts and bin boundaries. There is one more boundary than count. Check that all observations lie inside the chosen range before using the returned total as the denominator.

# %%
print(np.histogram(old, bins=edges)[0])


# %%
print([(t, (new <= t).mean()) for t in [20, 25, 30, 45, 60]])

# All intervals except the last exclude their right edge in this histogram. A trip at sixty enters the interval starting at sixty. In contrast a within-sixty promise includes a journey lasting exactly sixty. The endpoint convention changes the answer at a boundary.
#
# **Check yourself.** Why show a dot plot as well?
#
# **Reasoning.** With only twenty trips, each point can remain visible. A broad bin can merge several operationally distinct delays.
# ## 11 · Events and complements
#
# A probability lies between zero and one. The observed fraction of late deliveries estimates a future probability only under assumptions about representativeness and stability. Define late as strictly longer than 45 minutes. A trip completed at 45 fulfils the promise.

# %%
late = new > 45
print(late.sum(), late.mean())


# %%
print((new <= 45).mean(), 1 - late.mean())


# %%
print((old > 45).mean(), (new > 45).mean() - (old > 45).mean())

# Three new trips are late. The observed rate rises by fifteen percentage points from zero. A relative percentage increase from zero is undefined. An observed zero in twenty old trips does not establish that future old-policy failures are impossible.
#
# **Check yourself.** How much does one extra breach change a fixed twenty-trip rate?
#
# **Reasoning.** Five percentage points. Small samples produce coarse changes even when the process itself moves smoothly.
# ## 12 · Conditional probability
#
# A conditional probability restricts the denominator before counting the event. Imagine ten journeys. Four occur in rain, three are late and two satisfy both conditions. The probability of lateness given rain answers a different question from the probability of rain given a late delivery.

# %%
rain = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
delay = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0], bool)
print((rain & delay).mean())


# %%
print(delay[rain].mean(), rain[delay].mean())


# %%
print(
    (rain | delay).mean(), rain.mean() + delay.mean() - (rain & delay).mean()
)

# The joint probability is 2/10. Restricting to rainy trips gives 2/4, while restricting to late trips gives 2/3. Adding both event rates double-counts the overlap, so subtract the joint rate to get the union.
#
# **Check yourself.** Are rain and lateness independent in this empirical table?
#
# **Reasoning.** The conditional rate of one half differs from the overall rate of three tenths. A larger sample would be needed to judge whether that pattern generalises.
# ## 13 · Base rates and alerts
#
# Suppose ten of one hundred shipments are genuinely late. A warning catches eight and also flags eighteen on-time deliveries. Managers hear “we catch eighty percent” and expect most alerts to be correct. Reconstruct the actual queue of people receiving the warning.

# %%
tp, fn, fp, tn = 8, 2, 18, 72
print(tp / (tp + fn), fp / (fp + tn))


# %%
print(tp / (tp + fp), (tp + fp) / 100)


# %%
print(0.8 * 0.10 / (0.8 * 0.10 + 0.2 * 0.90))

# Eight of twenty-six alerts are correct, about 31%. The final calculation reconstructs that fraction from the detection rate, false-alarm rate and population prevalence. This is Bayes’ rule applied to two possible sources of an alert.
#
# **Check yourself.** What happens when genuine lateness becomes rarer?
#
# **Reasoning.** With stable detection and false-alarm rates, genuine alerts form a smaller fraction of the review queue. Recheck precision when a model moves to another population.
# ## 14 · Expected value and loss
#
# Expected value weights each possible outcome by its probability. A dispatch extension costs ₹20 and prevents a ₹100 compensation payment whenever a delay would otherwise trigger it. Assume for now that prevention is certain and there are no other effects.

# %%
risk = 0.15
print(100 * risk, 20)


# %%
print([(p, 100 * p - 20) for p in [0.10, 0.20, 0.35]])


# %%
print(20 / (100 * 0.5))

# Without intervention the expected payment at fifteen percent risk is ₹15. At twenty percent the costs tie. If only half the payments are preventable, the threshold rises to forty percent. A forecast of delay alone cannot identify the preventable share.
#
# **Check yourself.** Would you recommend extending all deliveries?
#
# **Reasoning.** Compare expected costs and customer effects by group. The example assumes a specific intervention effect and ignores trust, missed sales and the ability to distinguish higher-risk orders.
# ## 15 · Model binary outcomes
#
# A Bernoulli trial has two outcomes. A binomial count adds a fixed number of independent trials with the same success probability. Let a success mean a late delivery for counting purposes. Simulate many twenty-order days at a constant assumed probability of 0.15.

# %%
rng = np.random.default_rng(42)
late_counts = rng.binomial(20, 0.15, 10000)
print(late_counts[:10])

# ### Read the code
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.

# %%
print(late_counts.mean(), 20 * 0.15, np.sqrt(20 * 0.15 * 0.85))

# ### Read the code
#
# **`sqrt`**  The nonnegative square root returns a squared scale to its original units. It also appears in standard error calculations. Distinguish the spread among observations from uncertainty in the sample average.

# %%
print((late_counts == 0).mean(), 0.85**20)

# The expected count is three. Some simulated days have no late trips. The theoretical probability of zero is the product of twenty independent on-time probabilities. The simulated fraction should lie near that value with ordinary simulation variation.
#
# **Check yourself.** Why might real days show more extremes?
#
# **Reasoning.** A citywide storm creates dependence between deliveries and changes the probability for many trips together. Independent draws can understate that shared exposure.
# ## 16 · Sample from a population
#
# Choose a sample without replacement when one delivery can appear only once in an audit. Sampling with replacement permits repeated selections and is central to the bootstrap. A fixed seed makes a demonstration repeatable. It cannot correct an unrepresentative frame.

# %%
rng = np.random.default_rng(9)
print(rng.choice(new, 5, replace=False))

# ### Read the code
#
# **`choice`**  Random draws come from a sequence or an integer range. A size tuple specifies the output shape. Replacement permits repeated positions, an essential feature in ordinary bootstrap resampling.

# %%
ids = rng.choice(len(new), size=20, replace=True)
print(ids, len(np.unique(ids)))


# %%
print(new[ids].mean(), new.mean())

# Sampling positions reveals repeated records even when measurements tie naturally. Distinct times are not the same as distinct deliveries. The resampled mean is one possible estimate under the assumption that the observed records represent the population.
#
# **Check yourself.** What if the data includes completed orders only?
#
# **Reasoning.** A random sample of that file cannot reveal failed orders that never entered it. First reconcile the recorded frame with the operational target.
# ## 17 · Sampling distributions
#
# A statistic varies across samples. Its sampling distribution describes which estimates we might get if we repeatedly followed the same sampling plan. Use the observed twenty times as a small artificial population and compare means from samples of five and fifty independent draws.

# %%
r = np.random.default_rng(12)
small = r.choice(new, (5000, 5)).mean(axis=1)
print(small[:6])


# %%
large = r.choice(new, (5000, 50)).mean(axis=1)
print(small.std(), large.std())


# %%
print(new.std() / np.sqrt(5), new.std() / np.sqrt(50))

# The standard deviation of the sample mean is its standard error. For independent draws with finite variance, its size falls with the square root of the sample count. A distribution of averages can become more symmetric even when individual observations remain skewed.
#
# **Check yourself.** Do fifty resampled observations provide fifty real deliveries?
#
# **Reasoning.** The exercise illustrates a sampling law for a chosen population. It cannot create information missing from the original twenty cases.
# ## 18 · Bootstrap a difference
#
# Compare new minus old so a negative difference favours shorter journeys. Draw twenty observations with replacement independently from each period, compute a median for each draw and subtract corresponding estimates. Repeat several thousand times. Keep the original effect estimate visible.

# %%
r = np.random.default_rng(41)
print(np.median(new) - np.median(old))


# %%
def resample_medians(x):
    return np.median(r.choice(x, (5000, len(x))), axis=1)


gaps = resample_medians(new) - resample_medians(old)
print(gaps[:8])


# %%
print(np.quantile(gaps, [0.025, 0.5, 0.975]))

# The middle 95% of resampled differences forms a percentile bootstrap interval. It describes uncertainty under independent representative resampling. It is not a range containing 95% of individual trip times. Medians in small samples can give coarse interval endpoints.
#
# **Check yourself.** What if a driver contributed ten trips in one shift?
#
# **Reasoning.** Resample independent drivers or shifts when appropriate, keeping their trips together. Treating correlated journeys as independent can make the interval appear too narrow.
# ## 19 · Test a null explanation
#
# A randomisation test asks how surprising a difference would be if the two group labels could be exchanged. Pool the observations, shuffle the labels and calculate the same difference each time. Use the absolute magnitude when both directions would be surprising.

# %%
pool = np.r_[old, new]
observed = np.median(new) - np.median(old)
print(observed)


# %%
r = np.random.default_rng(18)
draws = np.array([r.permutation(pool) for i in range(3000)])
null = np.median(draws[:, 20:], 1) - np.median(draws[:, :20], 1)
print(null[:6])

# ### Read the code
#
# **`permutation`**  A shuffled copy retains the original values and their frequencies. Reallocating them to groups destroys the original association. This makes a useful null comparison only when the labels can be exchanged under the proposed explanation.
#
# **`range`**  A range represents integer values from the included start to the excluded stop in increments of the given step. It can represent a large test population without storing a separate list of all those values.

# %%
print((1 + (np.abs(null) >= abs(observed)).sum()) / (len(null) + 1))

# The printed fraction is a simulated two-sided tail probability with a small finite-simulation correction. It measures extremeness under the proposed exchangeability assumption. It is not the probability that the null explanation is true. Historical periods may differ in weather or customer mix.
#
# **Check yourself.** Why report the difference in minutes as well?
#
# **Reasoning.** A small probability does not tell a dispatcher whether the change covers its cost. Show practical size, uncertainty and limitations alongside the test.
# ## 20 · Association and dependence
#
# Covariance measures whether paired values tend to move together. Dividing by both standard deviations gives Pearson correlation. The result is unitless and measures linear association. A strong non-linear pattern can still have correlation near zero.

# %%
x = np.arange(-3, 4)
y = x**2
print(list(zip(x, y)))

# ### Read the code
#
# **`list`**  Converting an iterator into a list consumes it and saves the resulting elements. This is handy when inspecting a small sequence twice. It may allocate substantial memory when the source is large.
#
# **`zip`**  The first result contains the first element of each supplied iterable, and so on. Ordinary pairing ends at the shortest input. A strict check is useful when missing entries would silently exclude a transaction.

# %%
print(np.cov(x, y), np.corrcoef(x, y)[0, 1])

# ### Read the code
#
# **`corrcoef`**  The off-diagonal entry of a two-variable correlation matrix describes their paired linear association. Each diagonal is one for a nonconstant variable. A constant variable has zero spread and cannot yield an ordinary correlation coefficient.

# %%
print(np.corrcoef(np.abs(x), y)[0, 1])

# The values form a symmetric U. Positive and negative contributions cancel in the linear measure. Taking absolute distance from the centre reveals a strong increasing relationship. That transformation requires a substantive explanation to avoid manufacturing a convenient association.
#
# **Check yourself.** Would converting kilometres to metres change Pearson correlation?
#
# **Reasoning.** Multiplication by a positive constant changes covariance and standard deviation together. The correlation remains unchanged unless a column has no variation.
# ## 21 · Check sensitivity to a record
#
# The dispatcher questions the longest journey. Keep the original evidence intact and create a documented comparison excluding just that record. Distinguish the effect on the mean, median and service violation fraction. A useful measure depends on which decision it supports.

# %%
def assess(x):
    return [len(x), x.mean(), np.median(x), np.mean(x > 45)]


print(assess(new))


# %%
trimmed = np.delete(new, new.argmax())
print(assess(trimmed))

# ### Read the code
#
# **`argmax`**  An index of a maximum is useful for locating the associated observation. If several positions share that value, the first can be returned. On a multidimensional array a flattened position needs conversion back to coordinates.

# %%
print(assess(old))

# Removing 80 minutes leaves two breaches among nineteen trips. The typical trip still looks faster under the new policy. The service guarantee remains a concern. Selective deletion to make a headline attractive would obscure the experiences of real customers.
#
# **Check yourself.** Which estimate belongs in the main report?
#
# **Reasoning.** Use all verified records, explain the disputed observation and give the sensitivity analysis separately until the source is resolved.
# ## 22 · Transfer to café inventory
#
# A lunch stall loses ₹60 for each missed sale and ₹25 for each leftover portion. When demand exceeds production, one extra portion saves ₹60. When demand is already covered, it costs ₹25. An asymmetric decision can require a forecast above the median.

# %%
demand = np.array([42, 45, 45, 47, 48, 50, 52, 55, 62, 70])
level = 60 / (60 + 25)
print(level, np.quantile(demand, level))


# %%
def loss(q):
    return np.mean(
        25 * np.maximum(q - demand, 0) + 60 * np.maximum(demand - q, 0)
    )


print([(q, loss(q)) for q in [48, 50, 55, 60]])


# %%
print(min(range(40, 76), key=loss))

# At the optimum the probability of a surplus balances the relative costs. The empirical cost search can differ from a linearly interpolated quantile, particularly for a small sample of discrete counts. Compare achievable integer decisions directly.
#
# **Check yourself.** What if waste becomes as expensive as a missed sale?
#
# **Reasoning.** The target moves to the median. For an even number of observations, several integer quantities between the middle observations may tie.
# ## 23 · Communicate a decision
#
# A service report should connect an estimate to a policy and a monitoring rule. Evaluate the threshold explicitly at several deadlines. Display both an absolute count and its denominator. A recommendation can acknowledge an improvement in typical time while still calling for a separate response to severe failures.

# %%
limits = np.array([30, 40, 45, 55])
print(limits)


# %%
report = pd.DataFrame(
    {
        "limit": limits,
        "old": (old[:, None] > limits).sum(0),
        "new": (new[:, None] > limits).sum(0),
    }
)
print(report)

# ### Read the code
#
# **`DataFrame`**  A dictionary of same-length columns builds one row per position. Check that values in corresponding positions actually describe the same event. A Series inside the dictionary can align by its own index, which is useful when keys are reliable.

# %%
print(report.assign(change_pp=100 * (report.new - report.old) / 20))

# At a strict thirty-minute deadline the conclusion differs from the forty-five-minute promise. Preselect the service metric based on customer expectations. Searching many cutoffs and reporting only the most flattering one understates uncertainty.
#
# **Check yourself.** How would you design a stronger follow-up?
#
# **Reasoning.** Randomly assign comparable dispatch periods when feasible, record all orders, predefine typical and tail outcomes, and choose a sample size that can detect a business-relevant difference.
# ## 24 · Plan a precision target
#
# A larger sample helps when random variation dominates. For an approximate planning calculation, suppose delivery failures are independent and the underlying rate is near 15%. The standard error of an observed proportion is approximately the square root of p times one minus p divided by the sample count. A normal approximation uses roughly 1.96 standard errors on each side for a 95% target.

# %%
p = 0.15
print(np.sqrt(p * (1 - p) / 20))


# %%
print(np.ceil(1.96**2 * p * (1 - p) / 0.05**2))

# ### Read the code
#
# **`ceil`**  The ceiling is the smallest integer at least as large as the input. An exact multiple stays unchanged. Test a value just above a whole boundary when a single missing unit could make a plan infeasible.

# %%
print(np.ceil(1.96**2 * 0.5 * 0.5 / 0.05**2))

# For a desired half-width of five percentage points the first planning assumption suggests 196 observations. The conservative half-probability assumption gives 385. These are approximate targets for one proportion, not a powered comparison between two policies. A rare event and a small count need more careful interval methods.
#
# **Check yourself.** Why could 385 trips still be misleading?
#
# **Reasoning.** All 385 could come from a single unusual day or courier. Sample across independent operating periods, allow for clustering and specify the eligible population.
# ## 25 · Move one exceptionally late trip
#
# Keep the first nineteen new journeys fixed and replace the longest journey with a hypothetical verified value. Observe the arithmetic mean and median in minutes. This investigation changes one input with the sample size fixed, so any change in the mean can be traced exactly.
#
# ### How to run the six experiments
#
# Start with the question and make a prediction on paper. In the reader, drag the slider to test it. For a keyboard alternative, focus the slider and press an arrow key. The Python version gives you the full calculation and the data behind the picture.
#
# Each block defines a small calculator called compare. The number in its name identifies the experiment. The input x stands for one proposed setting. The two expressions after return give the two results for that setting, in the same order as the table headings. Try calling the function with one number before reading the diagram.
#
# The supplied plotting code repeats this calculation over a list of settings. The range ends just before its upper bound. Zip gathers the first answers into one series and the second answers into another. The vertical dotted line marks the starting choice. Use the three printed rows to check the low, starting and high settings. The table below includes nearby points so you can spot a sudden change.
#
# **Predict first.** Set longest duration to 80. Estimate mean minutes and median minutes before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_1(x):
    return (new[:-1].sum() + x) / 20, float(np.median(np.r_[new[:-1], x]))


settings = list(range(60, 181, 5))
results = [compare_1(v) for v in settings]
first_series, second_series = zip(*results)
for v in [60, 80, 180]:
    amount_a, amount_b = compare_1(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Mean minutes", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Median minutes",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(80, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Longest duration", title="Move one exceptionally late trip")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Longest duration | Mean minutes | Median minutes |
# |---:|---:|---:|
# | 60 | 27.25 | 23 |
# | 75 | 28 | 23 |
# | 80 | 28.25 | 23 |
# | 85 | 28.5 | 23 |
# | 120 | 30.25 | 23 |
# | 180 | 33.25 | 23 |
#
# Between settings 75 and 85, **mean minutes** changes by +0.500 and **median minutes** by +0.000.
#
# Each twenty additional minutes adds one minute to the mean. The middle observations never move because the changed journey stays at the upper end. A stable median reassures us about an ordinary trip while saying little about the staff time consumed by a severe incident.
#
# **Check yourself.** Why plot both measures for the operations team?
#
# **Reasoning.** The median describes a typical position. The mean multiplied by the number of jobs reconstructs the total workload, including the cost of very long trips.
# ## 26 · Select a percentile
#
# A customer asks how long they should allow if being late is particularly costly. Compare the same percentile in both periods. A high value focuses on the slow end. At the median, two nearby observations usually determine the answer in this sample.
#
# **Predict first.** Set percentile to 90. Estimate old minutes and new minutes before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_2(x):
    return float(np.percentile(old, x)), float(np.percentile(new, x))


settings = list(range(50, 101, 1))
results = [compare_2(v) for v in settings]
first_series, second_series = zip(*results)
for v in [50, 90, 100]:
    amount_a, amount_b = compare_2(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Old minutes", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="New minutes",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(90, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Percentile", title="Select a percentile")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Percentile | Old minutes | New minutes |
# |---:|---:|---:|
# | 50 | 30.5 | 23 |
# | 75 | 33.25 | 26.25 |
# | 89 | 36.82 | 48.93 |
# | 90 | 37.2 | 51.9 |
# | 91 | 37.58 | 53.61 |
# | 100 | 43 | 80 |
#
# Between settings 89 and 91, **old minutes** changes by +0.760 and **new minutes** by +4.680.
#
# The new policy looks attractive near the middle and troublesome near the slow end. Interpolation connects neighbouring positions and can move rapidly where there is a large gap. A percentile selected after seeing the results can favour whichever policy the analyst already prefers.
#
# **Check yourself.** Does a 90th percentile below sixty guarantee every order within an hour?
#
# **Reasoning.** No. The statistic explicitly leaves a tail of slow deliveries. A guarantee requires a separate operational policy for those failures.
# ## 27 · Renegotiate the promise
#
# Compare the percentage of journeys taking longer than an announced deadline. A trip exactly at the deadline is counted as on time. Each sample contains twenty records, so the smallest possible change from one record is five percentage points.
#
# **Predict first.** Set minutes promised to 45. Estimate old late (%) and new late (%) before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_3(x):
    return 100 * (old > x).mean(), 100 * (new > x).mean()


settings = list(range(20, 66, 1))
results = [compare_3(v) for v in settings]
first_series, second_series = zip(*results)
for v in [20, 45, 65]:
    amount_a, amount_b = compare_3(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Old late (%)", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="New late (%)",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(45, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Minutes promised", title="Renegotiate the promise")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Minutes promised | Old late (%) | New late (%) |
# |---:|---:|---:|
# | 20 | 100 | 70 |
# | 43 | 0 | 15 |
# | 44 | 0 | 15 |
# | 45 | 0 | 15 |
# | 46 | 0 | 15 |
# | 65 | 0 | 5 |
#
# Between settings 44 and 46, **old late (%)** changes by +0.000 and **new late (%)** by +0.000.
#
# Both curves descend in steps because no journey becomes late when more time is allowed. At thirty minutes the new method has seven fewer breaches. At forty-five it has three more. A threshold is a substantive part of the question and must be justified by customer needs.
#
# **Check yourself.** Can a change in wording improve the measured rate?
#
# **Reasoning.** Yes. A longer promise changes who qualifies as late while the actual times remain fixed. Monitor duration and compliance separately.
# ## 28 · Base rates in a warning system
#
# A warning catches 80% of genuinely delayed deliveries. It also alerts on 20% of deliveries that will arrive on time. Consider one hundred upcoming shipments. As the underlying rate of lateness changes, compare expected correct and incorrect alerts before contacting customers.
#
# **Predict first.** Set delayed shipments per 100 to 10. Estimate true alerts and false alerts before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_4(x):
    return 0.8 * x, 0.2 * (100 - x)


settings = list(range(0, 101, 5))
results = [compare_4(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 10, 100]:
    amount_a, amount_b = compare_4(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="True alerts", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="False alerts",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(10, color="#a24a11", lw=1, ls=":")
ax.set(
    xlabel="Delayed shipments per 100",
    title="Base rates in a warning system",
)
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Delayed shipments per 100 | True alerts | False alerts |
# |---:|---:|---:|
# | 0 | 0 | 20 |
# | 5 | 4 | 19 |
# | 10 | 8 | 18 |
# | 15 | 12 | 17 |
# | 50 | 40 | 10 |
# | 100 | 80 | 0 |
#
# Between settings 5 and 15, **true alerts** changes by +8.000 and **false alerts** by -2.000.
#
# Correct alerts increase with the number of genuinely delayed orders. False alerts decrease because fewer shipments remain eligible to generate them. At ten late shipments we expect eight genuine warnings against eighteen false alarms. The alert precision is eight divided by twenty-six.
#
# **Check yourself.** When do genuine alerts first equal false ones?
#
# **Reasoning.** At twenty late shipments both expected counts are sixteen. In a lower-risk population most alerts will be false even with the same conditional detection rates.
# ## 29 · Pay for prevention
#
# An intervention costs ₹20. An unprevented failure costs ₹100. Assume a chosen order has a known risk and that the intervention prevents half of otherwise expected failures. Include the cost of remaining failures when calculating the intervention policy.
#
# **Predict first.** Set risk in percent to 40. Estimate no action (inr) and intervene (inr) before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_5(x):
    return x, 20 + 0.5 * x


settings = list(range(0, 101, 5))
results = [compare_5(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 40, 100]:
    amount_a, amount_b = compare_5(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="No action (INR)", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Intervene (INR)",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(40, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Risk in percent", title="Pay for prevention")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Risk in percent | No action (INR) | Intervene (INR) |
# |---:|---:|---:|
# | 0 | 0 | 20 |
# | 35 | 35 | 37.5 |
# | 40 | 40 | 40 |
# | 45 | 45 | 42.5 |
# | 50 | 50 | 45 |
# | 100 | 100 | 70 |
#
# Between settings 35 and 45, **no action (inr)** changes by +10.000 and **intervene (inr)** by +5.000.
#
# The expected loss without action is numerically equal to the displayed percentage because failure costs ₹100. At forty percent the cost of prevented failures offsets the intervention. Above that risk the lower line belongs to the intervention. These are expected amounts across comparable orders.
#
# **Check yourself.** What if prevention works only one time in four?
#
# **Reasoning.** The policy would then save one quarter of the expected loss. Covering ₹20 requires an underlying risk of 80%. The decision depends on effectiveness as well as prediction.
# ## 30 · Balance leftovers and shortages
#
# Production must be fixed before lunch. Ten plausible demand levels are equally weighted. Price a leftover at ₹25 and a missed sale at ₹60. Compute average cost under each production level and compare with a policy where the two mistakes each cost ₹25.
#
# **Predict first.** Set portions prepared to 55. Estimate unequal cost and equal cost before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_6(x):
    return float(loss(x)), float(np.mean(25 * np.abs(demand - x)))


settings = list(range(40, 73, 1))
results = [compare_6(v) for v in settings]
first_series, second_series = zip(*results)
for v in [40, 55, 72]:
    amount_a, amount_b = compare_6(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Unequal cost", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Equal cost",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(55, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Portions prepared", title="Balance leftovers and shortages")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Portions prepared | Unequal cost | Equal cost |
# |---:|---:|---:|
# | 40 | 696 | 290 |
# | 54 | 272.5 | 185 |
# | 55 | 272 | 195 |
# | 56 | 280 | 210 |
# | 72 | 510 | 510 |
#
# Between settings 54 and 56, **unequal cost** changes by +7.500 and **equal cost** by +25.000.
#
# The equal-cost curve is lowest around the middle of the demand sample. Greater shortage cost shifts the preferred quantity upward. Evaluate integer quantities because a kitchen prepares whole portions. Both curves exclude fixed labour and assume yesterday’s sample represents tomorrow.
#
# **Check yourself.** How should you assess the selected quantity in practice?
#
# **Reasoning.** Freeze the rule, record demand on later days and charge the same unit costs. Unrecorded demand during stockouts could make observed sales a poor proxy for true demand.
# ## 31 · Classroom case
#
# Did delivery actually get faster?
# ### What does the customer experience?
#
# Order the times from fastest to slowest. The median describes the centre by position. The arithmetic mean spreads all minutes equally across orders. A single very long wait changes the mean even if most customers see no change. A percentile gives a boundary in the ordered observations. The 90th percentile speaks to the slow tail.
#
# The **interquartile range** is the 75th percentile minus the 25th. It measures the spread of the middle half. A conventional boxplot flags observations more than 1.5 interquartile ranges beyond either quartile. The flag starts a conversation. A storm, an incorrect timestamp and an ordinary but rare delay require different treatment.
#
# ### Why resample?
#
# Twenty deliveries give one median. Imagine repeating the day with another twenty. The result would vary. Bootstrapping approximates that variability by drawing repeatedly from the observations we have, allowing a delivery to appear more than once. Sampling all twenty without replacement would only change their order and return exactly the same median.
#
# The interval below describes variation under the resampling assumptions. It cannot repair a biased sample. If all new deliveries came from one unusually quiet afternoon, sampling that afternoon again would preserve the bias. When orders share a driver or a day, consider resampling whole drivers or days.
#
# **Check yourself.** In a service with 100 identical 20-minute deliveries except one that takes 120 minutes, that single replacement raises the mean by one minute. The median remains 20. Which measure should drive a refund policy for individual waits over 45 minutes? Count breaches directly.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.DataFrame({"period":["Old"]*20+["New"]*20,
    "minutes":[21,22,25,26,27,27,28,29,30,30,31,31,32,32,33,34,35,37,39,43,
               16,17,18,19,19,20,21,22,22,23,23,24,24,25,26,27,28,51,60,80]})
print(df.head().to_string(index=False))

# ### Separate centre from tail
# The mean divides total minutes by orders. The median splits sorted observations in half. A 90th percentile is a boundary near the slowest tenth. Pandas interpolates between adjacent values when needed.

# %%
g = df.groupby("period").minutes
print(g.agg(["size","mean","median","max"]))
print(g.quantile(.90))

# The new median falls to 23 minutes while the new 90th percentile rises above 50. A promise to deliver within 45 minutes needs a direct breach count.
# ### Locate the quantile
#
# |Percentile|Position in 20 sorted rows|New minutes|
# |---|---|---|
# |50th|Between 10 and 11|23|
# |90th|10% from row 18 to 19|51.9|
# |100th|Row 20|80|
#
# For linear interpolation the one-based position is 1 + (n − 1)p. At p = 0.9 this gives 18.1. Move one tenth of the way from 51 to 60.
# ### Show the individuals
# A box spans the middle half. Its inner line is the median. Points beyond the whiskers deserve investigation. Do not erase a genuine failure because it looks unusual.

# %%
fig, ax = plt.subplots(figsize=(8,3))
for i,period in enumerate(["Old","New"]):
    a = g.get_group(period).to_numpy()
    ax.scatter(a,i+np.linspace(-.13,.13,len(a)),s=36)
ax.axvline(45,ls="--",color="#D55E00",label="Promise")
ax.set(yticks=[0,1],yticklabels=["Old","New"],xlabel="Delivery minutes")
ax.legend()
plt.show()
print(df.assign(late=df.minutes>45).groupby("period").late.mean())

# ### How repeatable is the difference?
# Resample 20 deliveries with replacement from each group. Compute the new median minus the old median 2,000 times. The middle 95% of these simulated gaps describes sampling variation under an independent, representative sample assumption.

# %%
rng = np.random.default_rng(7)
def medians(period):
    draws = rng.choice(g.get_group(period).to_numpy(),size=(2000,20))
    return np.median(draws,axis=1)
print("Bootstrap gap in minutes",np.quantile(medians("New")-medians("Old"),[.025,.975]))

# Negative gaps favour the new policy for a typical order. The sample cannot tell us if traffic, zone mix or staffing changed. With only twenty cases per period, a tail estimate is particularly fragile.
# ### In class · 15 minutes
# Compare late-order rates at 30, 40 and 55 minutes. Test how the result changes when the 80-minute record is flagged as a possible recording error. Keep both versions and state your preferred policy.
#
# **Exit question** · Which summary directly tests a 45-minute promise? Choose between “Share above 45 minutes” and “Mean time”. Defend your answer before checking the interactive reader.
# ## 32 · Independent assignment
#
# Compare both periods under deadlines of 30, 40 and 55 minutes. Flag the longest journey as disputed and repeat with the remaining nineteen. Keep the original result visible and describe exactly what evidence would allow its removal.
#
# Include your code, a small evidence table and a two-sentence decision. State the assumption that would most change your answer.
#
# **Discussion.** Which statistic would be insensitive to a large deterioration in a single exceptionally long journey?
# ### Worked solution

# %%
for limit in [30, 40, 55]:
    for name, a in [
        ("Before", old),
        ("After", new),
        ("Flagged scenario", np.delete(new, new.argmax())),
    ]:
        print(limit, name, len(a), round(100 * (a > limit).mean(), 1))

# When the deadline is thirty minutes, ten old and three new trips miss it. At forty the old policy has only one breach and the new policy has three. Even after dropping the longest journey the new group still has two failures above forty. A service decision requires a predetermined target.
# ### Method index
#
# |Name|First explained in|
# |---|---|
# |`arange`|10 · Visualise the distribution|
# |`argmax`|21 · Check sensitivity to a record|
# |`array`|01 · Begin with the population|
# |`average`|04 · Arithmetic and weighted means|
# |`binomial`|15 · Model binary outcomes|
# |`ceil`|24 · Plan a precision target|
# |`choice`|16 · Sample from a population|
# |`corrcoef`|20 · Association and dependence|
# |`DataFrame`|23 · Communicate a decision|
# |`default_rng`|15 · Model binary outcomes|
# |`diff`|07 · Range and interquartile range|
# |`histogram`|10 · Visualise the distribution|
# |`import`|01 · Begin with the population|
# |`len`|03 · Frequency and relative frequency|
# |`list`|20 · Association and dependence|
# |`max`|02 · Measurement scales|
# |`mean`|04 · Arithmetic and weighted means|
# |`median`|05 · Median and mode|
# |`min`|02 · Measurement scales|
# |`permutation`|19 · Test a null explanation|
# |`print`|01 · Begin with the population|
# |`quantile`|06 · Quantiles and interpolation|
# |`range`|19 · Test a null explanation|
# |`Series`|02 · Measurement scales|
# |`sqrt`|15 · Model binary outcomes|
# |`std`|08 · Variance and standard deviation|
# |`sum`|04 · Arithmetic and weighted means|
# |`value_counts`|02 · Measurement scales|
# |`var`|08 · Variance and standard deviation|
# |`zip`|20 · Association and dependence|
