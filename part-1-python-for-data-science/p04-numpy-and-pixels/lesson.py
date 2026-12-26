# Python cell script · P04 · NumPy for data science
# https://businessanalyticslab.github.io/mlpa/guides/P04.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/P04.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p04-numpy-and-pixels/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p04-numpy-and-pixels/practice.ipynb)
# # P04 · NumPy for data science
#
# ### Which axis answers the question?
#
# Two cafés report 12 and 18 cups on Monday, then 20 and 10 on Tuesday. Which day was busier, and which branch sold more?

# %%
import numpy as np

cups = np.array([[12, 18], [20, 10]])
print("Days", cups.sum(axis=1))
print("Branches", cups.sum(axis=0))

# Both days total 30. The first branch sold 32 and the second sold 28. Axis 1 collapses the columns within each day. Axis 0 collapses the days for each branch.
#
# **Check yourself.** What if we transpose the table?
#
# **Reasoning.** The same four values move to different positions. Swap the reduction axes to recover the original answers.
# ![Which totals do we need? Days — Sum across each row. Branches — Sum down each column.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/P04.png)
# ### The full case
#
# A parcel reader receives 64 numbers per image. Can you predict which measurements change when the top of a label is hidden, and protect the original scan while testing?
#
# ### Before you begin
#
# Review zero-based indexing, lists and arithmetic. A shape is a tuple of dimension lengths. The final images come from the UCI Optical Recognition of Handwritten Digits dataset included with scikit-learn.
#
# Use the interactive guide to read, search and try the experiments without an account. For editable code, open the lesson in Colab, save a copy and run the first cell with Shift + Enter. The output belongs to the code directly above it. A saved result can remain visible after you disconnect. Run from the beginning whenever you reopen the notebook so that the names in memory match the examples.
#
# In Spyder, open the lesson script, place the cursor in the first block and use Run cell. Work down the file. Compare the console or Plots pane with the illustrated guide. For a local installation use the [course requirements](https://github.com/businessanalyticslab/mlpa/blob/main/requirements.txt). If a module cannot be found, check which Python interpreter your editor uses.
#
# ### Study plan
#
# | Session | Sections | Focus |
# |---|---|---|
# |1|01–06|Create and locate|
# |2|07–12|Select and broadcast|
# |3|13–18|Reshape and calculate|
# |4|19–24|Test a scanner|
#
# Finish each session by explaining one output to a classmate without showing the code. After the four sessions, use sections 25–30 to test assumptions and the final assignment to make your own recommendation. In a short class, complete one session and one experiment, then use the worked answers for revision.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 25–31 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p04-numpy-and-pixels/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p04-numpy-and-pixels/lesson.py)
# ## 01 · Why an array changes arithmetic
#
# A three-branch chain sells 12, 18 and 24 sandwiches. Doubling demand means multiplying each number by two. In a Python list the multiplication operator repeats the sequence. A NumPy array interprets the same expression element by element. Select the representation according to what the numbers mean.

# %%
import numpy as np

units = [12, 18, 24]
print(units * 2)

# ### Read the code
#
# **`import`**  An import makes another module available in the running process. An alias such as np is just a shorter local name. Run the import cell after every restart. If the module is missing, install the package in the environment used by this notebook.
#
# **`print`**  A print call displays each argument from left to right. A comma separates arguments in the call. Python normally puts a space between displayed values and a newline after the last one. To reuse a calculation, give its value a name before printing it.

# %%
x = np.array(units)
print(x * 2)

# ### Read the code
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.

# %%
print(x + 3, x / 6, x**2)

# The array stores values with one data type and a defined shape. The scalar two can be applied to every element without a visible loop. This style of describing operations on entire arrays is called vectorisation. It often lets compiled routines do the repetitive work.
#
# **Check yourself.** What happens if you add two lists of branch counts?
#
# **Reasoning.** Plus joins lists end to end. Adding compatible numeric arrays adds corresponding counts. Confirm that the branch order agrees before pairing values.
# ## 02 · Dimensions and shape
#
# Write yesterday’s and today’s branch counts as two rows. An axis is a direction along which a position can vary. Shape lists how many positions are available along each axis. One dimension is sufficient for a single series of counts. Two dimensions let us locate a count by day and branch.

# %%
a = np.array([[12, 18, 24], [15, 16, 29]])
print(a)


# %%
print(a.ndim, a.shape, a.size, a.dtype)


# %%
print(x.shape, x.reshape(1, 3).shape, x.reshape(3, 1).shape)

# ### Read the code
#
# **`reshape`**  The new dimensions must multiply to the original number of entries. The single inferred dimension is written as −1. A successful reshape proves a size constraint, but only the source order can establish the meaning of the new coordinates.
# The rectangle has two axes and six entries. A vector with shape (3,) has no separate row or column axis. A one-row matrix has shape (1,3). That distinction changes which directions can be expanded during arithmetic.
#
# **Check yourself.** If a store reports seven days for five counters, which shape is correct?
#
# **Reasoning.** Choose (7,5) when days are rows. The transpose is also possible with an explicit convention. The data dictionary must tell a reader what each dimension means.
# ## 03 · Create arrays with a purpose
#
# Allocate zeros for counts that genuinely start empty, ones for initial multipliers and full for a known common value. A missing observation deserves a different marker. An uninitialised array from empty should be overwritten completely before any calculation.

# %%
print(np.zeros((2, 3), dtype=int))

# ### Read the code
#
# **`zeros`**  A zero-initialised buffer is appropriate for accumulated counts. Keep a separate observation mask if unobserved cells must be distinguished from real zeros. Pass dtype explicitly when integer storage matters.

# %%
print(np.ones_like(a), np.full((2, 2), np.nan))


# %%
print(np.eye(3, dtype=int), np.diag([2, 4, 6]))

# ### Read the code
#
# **`eye`**  An identity matrix has ones along its main diagonal. Use it as a check on the orientation of a matrix product. Multiplying by it element by element has a different effect because it removes off-diagonal entries.
# ones_like borrows the existing shape and usually the data type. The identity matrix has ones along the main diagonal and zeros elsewhere. Multiplication by it using matrix multiplication leaves a compatible vector unchanged. A diagonal of different numbers rescales the coordinates separately.
#
# **Check yourself.** Why avoid reporting a zero for a missing sale?
#
# **Reasoning.** A genuine zero belongs in the denominator of average daily demand. A missing day requires investigation or an explicit treatment before aggregation.
# ## 04 · Generate a grid of values
#
# The planning team wants prices from ₹30 through ₹50. arange takes a start, an excluded stop and a step. linspace takes a start, an end and a number of samples, including both endpoints by default. A geometric progression changes by a common ratio instead of a common difference.

# %%
print(np.arange(30, 51, 5))

# ### Read the code
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.

# %%
print(np.linspace(30, 50, 5), np.linspace(30, 50, 5, endpoint=False))

# ### Read the code
#
# **`linspace`**  The third argument counts samples. With both ends included, n samples make n−1 intervals. Use endpoint=False when adjoining grids must share a boundary without sampling that point twice.

# %%
print(np.geomspace(1, 1000, 4))

# Five points including both ends require four equal gaps. When the end is excluded, five equal gaps span the interval. Prefer linspace for a specific number of floating-point samples because accumulated step error can affect an endpoint.
#
# **Check yourself.** What grid would represent every half rupee from 30 to 50?
#
# **Reasoning.** There are 40 intervals and 41 values. Try np.linspace(30,50,41). Verify the first and last value and the difference between consecutive entries.
# ## 05 · Data types and memory
#
# A scanner stores each pixel as an unsigned byte. That representation can hold values from 0 through 255. Mathematical results may exceed the stored range. dtype specifies how each element is interpreted, while itemsize reports the number of bytes used by one element.

# %%
pixels = np.array([0, 100, 250], dtype=np.uint8)
print(pixels.dtype, pixels.itemsize, pixels.nbytes)


# %%
print(pixels + np.uint8(10))


# %%
print(pixels.astype(np.int32) + 10, pixels.astype(float) / 255)

# ### Read the code
#
# **`astype`**  This conversion asks for a representation, not a cleaning strategy. A narrow integer type may discard fractional detail or overflow. Test both the range before conversion and a small round trip afterwards.
# Adding ten to a byte containing 250 wraps around to 4. Convert to a wider type before the arithmetic. Converting the wrapped result afterwards preserves the wrong value. For image intensities, division by 255 maps this byte scale to zero through one.
#
# **Check yourself.** How many data bytes does a 100 by 100 grayscale byte image need?
#
# **Reasoning.** 10,000 before container overhead. A float64 copy needs eight times as much. Estimates matter when loading thousands of images.
# ## 06 · Locate individual observations
#
# A pair of indices inside one set of square brackets selects a row and column. Positions are zero-based. A colon keeps the whole dimension. Integer indexing removes an axis while a one-element slice preserves it. That difference affects the shape expected by later methods.

# %%
print(a[0, 2], a[-1, -1])


# %%
print(a[1], a[:, 1])


# %%
print(a[:, 1].shape, a[:, 1:2].shape, a[:, 1:2])

# Branch two sold 18 and 16 units. Extracting the column as a vector gives shape (2,). Retaining the column axis gives (2,1). A learning algorithm expecting two observations of one feature usually needs the second form.
#
# **Check yourself.** How would you obtain one observation with three features?
#
# **Reasoning.** Use a[0:1,:]. It yields a rectangle with one row. A single integer on the first axis would drop the row dimension.
# ## 07 · Slice a rectangle
#
# Create a grid whose printed values reveal their order. A slice describes start, stop and step. Assign a separate slice to each dimension. This makes cropping a scanner image or selecting a time window a direct extension of list slicing.

# %%
grid = np.arange(20).reshape(4, 5)
print(grid)


# %%
print(grid[1:3, 2:5])


# %%
print(grid[::-1, ::2], grid[:, ::-1])

# The crop starts in the second row and third column. It includes two rows and three columns. Reversing the first axis flips top and bottom. Reversing the second axis mirrors left and right. A step of two samples alternating columns without averaging.
#
# **Check yourself.** Which slice selects the last two columns of every row?
#
# **Reasoning.** Use grid[:, -2:]. Negative indexing keeps the expression useful if the scanner width changes.
# ## 08 · Views and independent copies
#
# Basic slicing often creates a view, a new way of looking at the same storage. An edit through that view can alter the original. To simulate damage while preserving a reference scan, create an independent copy before assigning new values.

# %%
parent = np.arange(6)
part = parent[1:4]
print(np.shares_memory(parent, part))

# ### Read the code
#
# **`shares_memory`**  This inspects whether arrays overlap in their use of storage. A shared segment means an in-place change can alter another view. Preserve a baseline with a copy before comparing an altered and unaltered image.

# %%
part[0] = 99
print(parent)


# %%
safe = parent[1:4].copy()
safe[:] = 0
print(parent, safe)

# ### Read the code
#
# **`copy`**  Create a separate object before trying a destructive change. The exact sharing rules depend on the object. In particular a copied Python list can still point to the same mutable inner objects. Test independence at the level you plan to edit.
# The value at parent position one changed because the slice points there. The copied slice has its own data. The colon assignment overwrites every selected element. Rebinding the variable with a plain equals sign would point it at a different object.
#
# **Check yourself.** Does a new variable name guarantee separate storage?
#
# **Reasoning.** No. Use shares_memory while investigating and copy explicitly at the point where a destructive experiment begins.
# ## 09 · Integer-array indexing
#
# Some customers arrive in a priority order unrelated to their storage order. Supply a list of integer positions to gather them. Pairing two index arrays selects matching coordinates. Selecting a rectangular cross-product of rows and columns needs a different construction.

# %%
print(grid[[3, 0, 3]])


# %%
print(grid[[0, 2], [1, 4]])


# %%
print(grid[np.ix_([0, 2], [1, 4])])

# ### Read the code
#
# **`ix_`**  Each supplied sequence describes positions along one dimension. The result forms an open grid of indices. Reading with this grid produces every requested intersection, which is different from one coordinate pair per position.
# The middle expression takes two cells, one from each coordinate pair. ix_ constructs the four intersections of the requested rows and columns. Advanced indexing reads into a new array, unlike many basic slices. Repeated positions can deliberately repeat observations.
#
# **Check yourself.** How many rows result from indexing with [3,0,3]?
#
# **Reasoning.** Three, even though only two distinct original positions were used. This is useful for sampling with replacement.
# ## 10 · Masks and thresholds
#
# A mask contains a Boolean decision at each position. Reading an array through a same-shape mask gathers matching elements into a vector. To retain the original rectangle, choose a value for each true and false position with where.

# %%
mask = a >= 18
print(mask)


# %%
print(a[mask], mask.sum(), mask.mean())

# ### Read the code
#
# **`sum`**  Adding a collection is meaningful when its entries share a unit and refer to nonoverlapping contributions. For a table or array specify the direction if there is any ambiguity. For incomplete data inspect the missing-value policy.
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.

# %%
print(np.where(mask, a, 0), np.argwhere(mask))

# ### Read the code
#
# **`where`**  With a condition and two alternatives, the result uses the first alternative at true positions and the second elsewhere. Both argument expressions can be evaluated before selection. Use a guarded numerical operation when an invalid division is possible.
#
# **`argwhere`**  A coordinate is returned for every true position. The result is a table with one column per input axis. A coordinate such as [2, 5] refers to the third row and sixth column of a two-dimensional input.
# Three of six counts reach 18. The sum counts True entries and their mean gives the fraction. argwhere returns coordinates so we can locate an unusual cell. A strict greater-than test would exclude the count exactly at 18.
#
# **Check yourself.** How do you select the range 15 through 24?
#
# **Reasoning.** Combine (a >= 15) and (a <= 24) with the elementwise ampersand operator. Parenthesise each comparison. The result should contain four entries.
# ## 11 · Reduce along an axis
#
# Summing collapses the chosen axis. For a day-by-branch table, axis zero runs through days. Removing it leaves one total per branch. Axis one runs through branches, leaving one total per day. Label the surviving dimension before interpreting a result.

# %%
print(a.sum(), a.sum(axis=0))


# %%
print(a.sum(axis=1), a.mean(axis=1, keepdims=True))


# %%
print(a / a.sum(axis=1, keepdims=True))

# The daily totals are 54 and 60. Keeping the collapsed axis as length one lets each row divide by its own total. Check that every row of the resulting proportions sums to one. A zero-total day requires an explicit denominator rule.
#
# **Check yourself.** Why would division by a vector of two row totals fail here?
#
# **Reasoning.** NumPy compares trailing dimensions first. A final length of two cannot align with the three branch columns. Retain the singleton column.
# ## 12 · Broadcasting by shape
#
# Broadcasting lets compatible shapes interact without manually copying a price into every row. Compare dimensions from the right. Equal lengths work and a length of one can expand. Missing leading axes are treated as length one. Try both branch prices and daily adjustment factors.

# %%
price = np.array([20, 30, 40])
print(a * price)


# %%
factor = np.array([1, 0.8])
print(a * factor[:, None])


# %%
print((a * price * factor[:, None]).sum(axis=1))

# The three prices pair with the final axis. Adding None turns two daily factors into a column. The first day earns ₹1,740 and the second earns ₹1,552 after adjustment. The array does not know which number belongs to which branch.
#
# **Check yourself.** What makes a square array more dangerous here?
#
# **Reasoning.** A vector can fit the last dimension even when you intended row adjustments. The calculation succeeds with the wrong meaning. Trace one off-diagonal entry by hand.
# ## 13 · Reshape and flatten
#
# A stream of sensor values can be organised into images only when we know the scan order. reshape preserves the element count. One inferred dimension written as negative one lets NumPy calculate the missing length. Flattening again produces a vector for models that expect one row per example.

# %%
stream = np.arange(12)
frame = stream.reshape(3, -1)
print(frame)


# %%
print(frame.reshape(2, 6), frame.T)


# %%
print(frame.ravel(), frame.flatten(), frame.ravel(order="F"))

# ### Read the code
#
# **`ravel`**  A flattened array can be a view. The default traversal reads across the last axis first. Keep the original shape and traversal convention with saved features so a future reader can reconstruct the image.
# Reshaping into two rows follows the existing sequence. Transposing exchanges axes and changes which entries share a row. ravel can share storage while flatten returns a copy. Column-major traversal reads down columns first.
#
# **Check yourself.** Can twelve pixels become a three by five image directly?
#
# **Reasoning.** That would require fifteen entries. Decide whether to pad or reject an incomplete scan before reshaping it.
# ## 14 · Join and split arrays
#
# Two days of readings arrive separately. Concatenating extends an existing axis. Stacking inserts a new one. The distinction tells us whether the next axis represents additional observations or another feature measured on the same observations.

# %%
print(np.concatenate([a, a], axis=0).shape, np.hstack([a, a]).shape)

# ### Read the code
#
# **`concatenate`**  This operation extends an existing axis. All the other dimensions must already agree. Concatenating a batch of five scans with a batch of three along their sample axis should produce eight scans, each with its original dimensions.

# %%
cube = np.stack([a, a + 1], axis=0)
print(cube.shape, cube[1, 0])

# ### Read the code
#
# **`stack`**  NumPy stacking creates a new axis and requires matching input shapes. Pandas stacking instead moves a column level to the index. Inspect the shape and labels after the operation to see what has become a row.

# %%
print([v.tolist() for v in np.array_split(np.arange(7), 3)])

# The cube has two scenarios, two days and three branches. Each scenario shares an identical day and branch layout. split expects equally sized partitions when given a count. array_split permits the first partition to contain one extra item.
#
# **Check yourself.** How would you separate a cube back into individual scenarios?
#
# **Reasoning.** Index its first axis with cube[0] and cube[1]. Check whether the returned arrays share memory before editing them.
# ## 15 · Three-dimensional reasoning
#
# An analyst often receives a cube rather than a single table. Write the axis order above your notebook before taking means. Suppose we want branch totals for each scenario, then the increase between corresponding days and finally a store-first view.

# %%
print(cube.sum(axis=1))


# %%
print(cube[1] - cube[0])


# %%
store_first = np.moveaxis(cube, 2, 0)
print(store_first.shape, store_first[0])

# ### Read the code
#
# **`moveaxis`**  Choose the source dimension and its destination. All other dimensions keep their relative order. This rearranges the coordinate convention without combining measurements, which is useful when a library expects features on another axis.
# Summing days leaves scenarios by branches. The second scenario added one sale to every cell, so the complete difference is a rectangle of ones. Moving the branch axis first keeps all observations while changing how a reader indexes them.
#
# **Check yourself.** Which pair of axes would you sum for one total per scenario?
#
# **Reasoning.** Use axis=(1,2). The results are 114 and 120. The six-unit difference matches six cells increasing by one.
# ## 16 · Universal functions
#
# NumPy supplies functions that act on every element and preserve shape where appropriate. A retailer might cap equipment load, compare absolute forecast errors or dampen a highly skewed spend variable. Keep the original measurements so transformations can be interpreted later.

# %%
errors = np.array([-8, 0, 3, 12])
print(np.abs(errors), np.square(errors))


# %%
print(np.clip(errors, -5, 5), np.maximum(errors, 0))

# ### Read the code
#
# **`clip`**  A value outside the supplied bounds is replaced by the nearest allowed boundary. Preserve an indicator for the values that changed. Capping implausible values can otherwise hide a source error or a genuinely important case.

# %%
spend = np.array([0, 10, 100, 1000])
print(np.log1p(spend).round(2))

# ### Read the code
#
# **`log1p`**  This computes the natural logarithm of one plus each input and is accurate for very small inputs. Zero stays zero. A change on the resulting scale has a different interpretation from a change measured in the original currency.
# Squaring gives large errors more influence. Clipping constrains values to a chosen interval and can hide real failures. log1p takes the natural logarithm of one plus each value. Equal differences on this transformed scale no longer represent equal rupee differences.
#
# **Check yourself.** How can you return to the original spend scale?
#
# **Reasoning.** Use np.expm1 on the full-precision transformed values. Check with np.allclose because floating-point arithmetic can introduce tiny differences.
# ## 17 · Missing values and guarded division
#
# A missing sensor reading should not be confused with darkness. NaN is a special floating value that propagates through many operations. Functions beginning with nan can skip missing entries. Always count how many readings remain before trusting the result.

# %%
readings = np.array([12.0, np.nan, 18.0, 0.0])
print(np.isnan(readings), np.isfinite(readings).sum())

# ### Read the code
#
# **`isfinite`**  This test rejects NaN and both positive and negative infinity. A valid finite number can still be out of range for the application. Combine the check with a domain constraint such as nonnegative distance.

# %%
print(readings.mean(), np.nanmean(readings))


# %%
den = np.array([2.0, 0.0, 3.0])
print(np.divide([6, 10, 12], den, out=np.full(3, np.nan), where=den != 0))

# ### Read the code
#
# **`divide`**  An output array can supply deliberate values wherever a where mask prevents division. Set the output dtype to accommodate fractions and missing results. Check the number of invalid denominators independently.
# The observed zero contributes to the mean of ten. The missing reading does not. Guarded divide writes into a prepared array only where denominators permit it. A simple conditional wrapper around an already calculated quotient can still trigger a warning.
#
# **Check yourself.** What if a branch has no valid readings?
#
# **Reasoning.** Report the missing group and its count. Even a function that skips NaNs cannot estimate the mean of an empty sample.
# ## 18 · Sorting and order statistics
#
# A manager wants the busiest branches while retaining branch identity. sort produces ordered values. argsort gives positions that can reorder related labels and measurements together. For tied values define a stable secondary rule before making an award.

# %%
totals = a.sum(axis=0)
labels = np.array(["East", "West", "South"])
print(np.sort(totals))

# ### Read the code
#
# **`sort`**  A Python list’s sort method changes the list in place. The NumPy function np.sort returns a sorted copy. Check the form of the call before expecting an unchanged source or a returned sequence.

# %%
order = np.argsort(-totals, kind="stable")
print(labels[order], totals[order])

# ### Read the code
#
# **`argsort`**  The result contains the original positions in sorted order. Use it as a shared ordering for measurements, labels and other aligned fields. This avoids losing the link between a high numerical value and its owner.

# %%
print(np.percentile(totals, [25, 50, 75]), labels[totals.argmax()])

# ### Read the code
#
# **`percentile`**  The percentile scale runs from zero through one hundred. A 90 here corresponds to 0.90 for a quantile. Values near an endpoint depend on very few measurements in small datasets.
#
# **`argmax`**  An index of a maximum is useful for locating the associated observation. If several positions share that value, the first can be returned. On a multidimensional array a flattened position needs conversion back to coordinates.
# The rank order is South, West, East. Taking the negative of signed totals before sorting puts larger counts first while preserving ties. argmax returns a single first maximum. A full equality mask can report every tied branch.
#
# **Check yourself.** Why avoid sorting sales and labels separately?
#
# **Reasoning.** Two independent orderings can describe different branches. Apply one shared permutation to every aligned field.
# ## 19 · Linear algebra for sales
#
# A weighted sum multiplies corresponding quantities and prices, then adds the products. That operation is a dot product. Matrix multiplication applies it to each row at once. The inner dimensions must agree, which makes shape checks useful before building a predictive model.

# %%
print(a[0] * price, a[0] @ price)


# %%
print(a @ price, (a * price).sum(axis=1))


# %%
weights = np.column_stack([price, price - 5])
print(weights.shape, a @ weights)

# A two-by-three matrix times a three-by-two price matrix produces two days by two scenarios. Each entry combines one row with one price column. Elementwise multiplication preserves individual contributions, which are useful when explaining the total.
#
# **Check yourself.** What is the effect of reducing every price by ₹5?
#
# **Reasoning.** The totals fall by ₹270 and ₹300. Those differences are five times the daily unit counts. A dense neural layer uses a related calculation followed by a bias and activation.
# ## 20 · Simulate a day
#
# Random sampling explores repeated possibilities under stated assumptions. A seeded generator produces a reproducible sequence in the same environment. Calling it again advances its state. A new generator with the same seed restarts the sequence, which can help compare policies on matched cases.

# %%
rng = np.random.default_rng(42)
print(rng.integers(0, 6, size=8))

# ### Read the code
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.

# %%
print(rng.choice(labels, size=5, replace=True))

# ### Read the code
#
# **`choice`**  Random draws come from a sequence or an integer range. A size tuple specifies the output shape. Replacement permits repeated positions, an essential feature in ordinary bootstrap resampling.

# %%
days = rng.poisson([12, 18, 24], size=(2000, 3))
print(days.mean(axis=0), (days.sum(axis=1) > 60).mean())

# The Poisson model describes counts with an assumed average for each branch. Independent sampling here ignores a common surge such as a festival. The last fraction estimates the chance of exceeding sixty total sales under this simplified model.
#
# **Check yourself.** How could the simulation understate risk?
#
# **Reasoning.** If every branch gets busy on the same days, total demand can vary more than under independent draws. Introduce a shared daily multiplier and compare exceedance rates.
# ## 21 · Standardise fairly
#
# A distance calculation can be dominated by a variable with a large numerical range. Centre each feature using its training mean and divide by its training standard deviation. Keep the learned values to transform later rows. A constant column needs a separate handling rule.

# %%
train = np.array([[2, 200], [4, 400], [6, 600]], float)
mu = train.mean(0)
sd = train.std(0)
print(mu, sd)

# ### Read the code
#
# **`std`**  Specify the divisor convention through ddof. NumPy typically divides by n by default while pandas commonly uses n−1. The result is in the units of the measurement and describes the spread of observations.

# %%
z = (train - mu) / sd
print(z.round(3), z.mean(0))


# %%
print(((np.array([8, 500]) - mu) / sd).round(3))

# The second feature is one hundred times larger in raw units. After scaling both training columns have the same pattern. The new observation lies farther above average on the first coordinate. Estimating its own scale from this one row would erase comparability.
#
# **Check yourself.** What if a feature has zero spread?
#
# **Reasoning.** Remove it or use a documented fallback such as scale one. Record the training convention and use it consistently at prediction time.
# ## 22 · Transfer to handwriting
#
# A digit image is an eight-by-eight array. Each value records intensity on a scale from zero to sixteen. The dataset supplies a label separately. First look at the data without using the label to avoid letting the answer guide your visual judgement.

# %%
from sklearn.datasets import load_digits

digits = load_digits()
images = digits.images
print(images.shape, images.min(), images.max())

# ### Read the code
#
# **`min`**  For several inputs this returns the smallest. For an iterable it can also choose the element with the smallest value of a supplied key function. That distinction lets you retrieve a decision such as production quantity rather than its cost.
#
# **`max`**  When applied to a sequence this retrieves its largest element under the chosen ordering. Matched maxima can be important even though one result is returned. Check for a tie before assigning a single winner.

# %%
original = images[9] / 16
print(original.round(2))


# %%
print(np.allclose(original.ravel(), digits.data[9] / 16), digits.target[9])

# ### Read the code
#
# **`allclose`**  A tolerance-based comparison is suitable after floating-point operations. Set absolute and relative tolerances according to the smallest difference that matters. Also compare shapes when broadcasting could hide a missing dimension.
# There are 1,797 examples. Dividing by the known maximum preserves the same scale for every image. The flattened values match the feature row supplied by the library. A model can now take 64 inputs, although the flat representation hides neighbourhoods.
#
# **Check yourself.** Would dividing every image by its own maximum preserve relative brightness?
#
# **Reasoning.** It could make a faint scan and a dark scan appear equally strong. A completely blank scan would also cause division by zero.
# ## 23 · Batch damage experiment
#
# A shipping label scanner covers the top two rows. Simulate this on ten images with a single slice and compare original ink with surviving ink. Keep the image dimension intact so that each loss corresponds to a known digit. A fraction is easier to compare across different amounts of original ink.

# %%
pack = images[:10].copy()
masked = pack.copy()
masked[:, :2, :] = 0
print(masked.shape)


# %%
loss = 1 - masked.sum(axis=(1, 2)) / pack.sum(axis=(1, 2))
print(np.round(loss, 3))


# %%
print(digits.target[:10][loss.argmax()], loss.mean())

# The denominator is specific to each image. Taking a ratio of totals instead would give more weight to darker examples. Lost intensity measures removed information only indirectly. Removing one distinctive stroke can matter more than erasing many redundant pixels.
#
# **Check yourself.** How could you test readability directly?
#
# **Reasoning.** Mix masked and untouched examples, conceal their labels and ask several people to identify each. Record correct guesses by mask location while controlling for repeated exposure.
# ## 24 · Save and verify arrays
#
# A colleague needs the damaged images together with their labels. A named archive preserves shapes and data types. A text file can be inspected easily but needs an explicit convention for reconstructing multiple dimensions. Use an in-memory buffer here to avoid overwriting a project file.

# %%
from io import BytesIO

buf = BytesIO()
np.savez_compressed(buf, pixels=masked, labels=digits.target[:10])
print(buf.tell() > 0)


# %%
buf.seek(0)
restored = np.load(buf, allow_pickle=False)
print(restored.files)


# %%
assert np.array_equal(restored["pixels"], masked)
print(restored["labels"])
restored.close()

# ### Read the code
#
# **`assert`**  An assertion states a condition that should hold if the calculation is correct. A false condition stops the example and points to the failed assumption. Test a known answer independently of the formula and retain explicit checks for invalid user input.
# Rewinding places the next read at the start. Named fields reduce confusion between features and labels. Test exact equality for a lossless numerical round trip. For derived decimal results use a tolerance justified by the measurement unit.
#
# **Check yourself.** Which information remains outside this archive?
#
# **Reasoning.** Document the original intensity scale, mask coordinates, sample selection, source and licence. Arrays alone cannot explain how the simulated damage was generated.
# ## 25 · Count pixels and bytes
#
# A warehouse scanner produces square grayscale images. The incoming file stores an unsigned byte per pixel. The analysis converts each pixel to a 64-bit floating value so it can hold fractional intensities. Estimate the memory of one raw array and one converted array before taking a batch of images.
#
# ### How to run the six experiments
#
# Start with the question and make a prediction on paper. In the reader, drag the slider to test it. For a keyboard alternative, focus the slider and press an arrow key. The Python version gives you the full calculation and the data behind the picture.
#
# Each block defines a small calculator called compare. The number in its name identifies the experiment. The input x stands for one proposed setting. The two expressions after return give the two results for that setting, in the same order as the table headings. Try calling the function with one number before reading the diagram.
#
# The supplied plotting code repeats this calculation over a list of settings. The range ends just before its upper bound. Zip gathers the first answers into one series and the second answers into another. The vertical dotted line marks the starting choice. Use the three printed rows to check the low, starting and high settings. The table below includes nearby points so you can spot a sudden change.
#
# **Predict first.** Set side in pixels to 8. Estimate byte array and float64 array before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_1(x):
    return x * x, 8 * x * x


settings = list(range(4, 33, 2))
results = [compare_1(v) for v in settings]
first_series, second_series = zip(*results)
for v in [4, 8, 32]:
    amount_a, amount_b = compare_1(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Byte array", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="Float64 array",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(8, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Side in pixels", title="Count pixels and bytes")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Side in pixels | Byte array | Float64 array |
# |---:|---:|---:|
# | 4 | 16 | 128 |
# | 6 | 36 | 288 |
# | 8 | 64 | 512 |
# | 10 | 100 | 800 |
# | 18 | 324 | 2,592 |
# | 32 | 1,024 | 8,192 |
#
# Between settings 6 and 10, **byte array** changes by +64.000 and **float64 array** by +512.000.
#
# The curve bends because both dimensions grow. Doubling the side produces four times as many pixels. The ratio between the two representations stays at eight. These counts exclude object overhead, labels and temporary arrays. Memory for a batch also scales with the number of images.
#
# **Check yourself.** How many bytes are required for 100 original eight-by-eight arrays?
#
# **Reasoning.** 6,400 raw data bytes. The converted values require 51,200. If both arrays remain in memory during conversion the combined requirement is larger still.
# ## 26 · Count entries in a crop
#
# A four-column inspection region begins at column two. Compare a slice of the first several rows of this strip with a selection taking those rows across the entire image. The incoming image has eight rows and eight columns. Think of row stops as excluded boundaries.
#
# **Predict first.** Set rows retained to 3. Estimate four-column strip and full width before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_2(x):
    return x * len(range(8)[2:6]), x * 8


settings = list(range(0, 9, 1))
results = [compare_2(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 3, 8]:
    amount_a, amount_b = compare_2(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings,
    first_series,
    label="Four-column strip",
    color="#006b62",
    lw=2.5,
)
ax.plot(
    settings,
    second_series,
    label="Full width",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(3, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Rows retained", title="Count entries in a crop")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Rows retained | Four-column strip | Full width |
# |---:|---:|---:|
# | 0 | 0 | 0 |
# | 2 | 8 | 16 |
# | 3 | 12 | 24 |
# | 4 | 16 | 32 |
# | 8 | 32 | 64 |
#
# Between settings 2 and 4, **four-column strip** changes by +8.000 and **full width** by +16.000.
#
# The narrow crop contains four values per retained row. Changing the row stop from three to four adds a complete row. A slice starting and ending at zero has no rows even though the retained column dimension still has a meaningful length.
#
# **Check yourself.** Which slice yields a shape of (3,4)?
#
# **Reasoning.** Use image[:3,2:6]. The row positions are zero through two and column positions two through five. A single integer row selector would drop the row dimension.
# ## 27 · Make an integer overflow visible
#
# The scanner adds a calibration increment of twenty to a bright pixel. In an eight-bit buffer any result above 255 wraps to the beginning of the scale. A different policy performs the addition using wider integers and clips the result at the physical maximum.
#
# **Predict first.** Set initial intensity to 240. Estimate byte result and clipped result before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_3(x):
    return (x + 20) % 256, min(255, x + 20)


settings = list(range(220, 256, 1))
results = [compare_3(v) for v in settings]
first_series, second_series = zip(*results)
for v in [220, 240, 255]:
    amount_a, amount_b = compare_3(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Byte result", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="Clipped result",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(240, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Initial intensity", title="Make an integer overflow visible")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Initial intensity | Byte result | Clipped result |
# |---:|---:|---:|
# | 220 | 240 | 240 |
# | 238 | 2 | 255 |
# | 239 | 3 | 255 |
# | 240 | 4 | 255 |
# | 241 | 5 | 255 |
# | 255 | 19 | 255 |
#
# Between settings 239 and 241, **byte result** changes by +2.000 and **clipped result** by +0.000.
#
# The discontinuity occurs as soon as the true result reaches 256. A nearly white pixel can become dark because of its representation. Explicit modular arithmetic reproduces the wrap even on systems that warn about a scalar overflow. Clipping discards detail in very bright areas.
#
# **Check yourself.** What should a quality report include?
#
# **Reasoning.** Count the saturated pixels before clipping. A clean-looking image can hide a calibration that made every bright stroke indistinguishable.
# ## 28 · Change a feature weight
#
# Two branches have different product mixes. One sold 12, 18 and 24 units. The other sold 15, 16 and 29. Keep the first and third prices at ₹20 and ₹40 while varying the middle price. Each branch total is a dot product of quantities and prices.
#
# **Predict first.** Set middle price (inr) to 30. Estimate day one and day two before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_4(x):
    return 12 * 20 + 18 * x + 24 * 40, 15 * 20 + 16 * x + 29 * 40


settings = list(range(0, 161, 5))
results = [compare_4(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 30, 160]:
    amount_a, amount_b = compare_4(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Day one", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="Day two",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(30, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Middle price (INR)", title="Change a feature weight")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Middle price (INR) | Day one | Day two |
# |---:|---:|---:|
# | 0 | 1,200 | 1,460 |
# | 25 | 1,650 | 1,860 |
# | 30 | 1,740 | 1,940 |
# | 35 | 1,830 | 2,020 |
# | 80 | 2,640 | 2,740 |
# | 160 | 4,080 | 4,020 |
#
# Between settings 25 and 35, **day one** changes by +180.000 and **day two** by +160.000.
#
# A price increase of one rupee adds eighteen to the first total and sixteen to the second. Comparing slopes explains how a smaller original total catches up. The experiment fixes demand, so it is an arithmetic scenario rather than a prediction of customer behaviour.
#
# **Check yourself.** Where do the two days earn the same amount?
#
# **Reasoning.** The second day starts ₹260 ahead at a zero middle price. Closing two rupees per increment gives a tie at ₹130. You can verify this with matrix multiplication.
# ## 29 · Threshold a handwritten digit
#
# Take the digit at position nine in the supplied dataset. Choose a boundary on its native zero-to-sixteen scale. Compare how many pixels pass a strict test with how many pass an inclusive test. Counting rather than summing removes variation in intensity among retained pixels.
#
# **Predict first.** Set intensity threshold to 8. Estimate strictly above and at least before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_5(x):
    return int((images[9] > x).sum()), int((images[9] >= x).sum())


settings = list(range(0, 17, 1))
results = [compare_5(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 8, 16]:
    amount_a, amount_b = compare_5(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Strictly above", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="At least",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(8, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Intensity threshold", title="Threshold a handwritten digit")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Intensity threshold | Strictly above | At least |
# |---:|---:|---:|
# | 0 | 32 | 64 |
# | 7 | 24 | 24 |
# | 8 | 24 | 24 |
# | 9 | 20 | 24 |
# | 16 | 0 | 6 |
#
# Between settings 7 and 9, **strictly above** changes by -4.000 and **at least** by +0.000.
#
# The gap between the lines is the number of pixels exactly equal to the chosen threshold. At zero the inclusive rule keeps the entire background. At sixteen the strict rule excludes even the brightest stroke. The best threshold for recognition requires a separate accuracy comparison.
#
# **Check yourself.** How do you rebuild the histogram from these two counts?
#
# **Reasoning.** Subtract the strict count from the inclusive count at each integer value. The differences across all seventeen levels sum to the sixty-four cells.
# ## 30 · Test where damage occurs
#
# A scanner can lose rows at the top or columns at the left. Both masks cover the same number of pixels for an eight-by-eight image. Calculate the percentage of the original total intensity removed by each position on the same digit. Check the endpoints before interpreting an intermediate result.
#
# **Predict first.** Set covered rows or columns to 2. Estimate top loss (%) and left loss (%) before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_6(x):
    return (
        100 * images[9, :x, :].sum() / images[9].sum(),
        100 * images[9, :, :x].sum() / images[9].sum(),
    )


settings = list(range(0, 9, 1))
results = [compare_6(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 2, 8]:
    amount_a, amount_b = compare_6(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Top loss (%)", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Left loss (%)",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(2, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Covered rows or columns", title="Test where damage occurs")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Covered rows or columns | Top loss (%) | Left loss (%) |
# |---:|---:|---:|
# | 0 | 0 | 0 |
# | 1 | 6.9909 | 0 |
# | 2 | 26.1398 | 1.8237 |
# | 3 | 42.8571 | 26.4438 |
# | 4 | 56.535 | 48.3283 |
# | 8 | 100 | 100 |
#
# Between settings 1 and 3, **top loss (%)** changes by +35.866 and **left loss (%)** by +26.444.
#
# Equal areas need not contain equal amounts of ink. Flat sections indicate that the next row or column had no recorded intensity. The cumulative values must never decrease as the mask grows. At eight every pixel has been removed in either direction.
#
# **Check yourself.** What would make this a recognition experiment?
#
# **Reasoning.** Apply the same masks across a held-out set. Compare the fraction of correct labels and report which digit pairs become confused. A single example establishes the arithmetic only.
# ## 31 · Classroom case
#
# Can you recognise 64 numbers?
# ### An image is a table of measurements
#
# Place a transparent grid over a handwritten digit. Each square reports how much ink it contains. The result has a row position, a column position and an intensity. For an 8 × 8 image the first row occupies flattened positions 0–7, the second 8–15 and so on. Row 2, column 3 maps to 2 × 8 + 3 = 19 when counting from zero.
#
# A NumPy array applies one instruction to many entries. A Python list multiplied by two repeats the list. A numeric array multiplied by two doubles each measurement. Dividing by 16 expresses intensity on the same zero-to-one scale throughout the course. It leaves the shape untouched.
#
# ### Why shape matters
#
# - A single digit stored as `(64,)` is a vector with one axis.
# - The same numbers in `(8, 8)` restore the positions for display.
# - A batch of ten images in `(10, 8, 8)` has the image index first. In `images[:, :2, :]` the first colon selects every image, the middle slice selects two rows and the last colon selects all columns.
#
# When you sum over axes 1 and 2 of this batch, those two axes disappear. You keep one ink measurement per image. Summing over all axes gives one number for the entire batch, which hides whether one image lost much more than the others.
#
# **Prediction.** Does moving all the ink right by one square change the total? Only when ink is cropped or altered. Even with the same total, many individual input positions change. In M13 you will see why that can change a network’s decision.
# ### Recover the grid
# An array stores values of a common type. Shape gives the length of each axis. The digits collection represents an image as 64 intensities from 0 to 16. Reshape preserves their order while arranging eight rows of eight.

# %%
import numpy as np
from sklearn.datasets import load_digits
digits = load_digits()
grid = digits.data[9].reshape(8,8) / 16
print(grid.shape)
print((grid * 16).astype(int))

# ### Decode four pixels
#
# |Original row|After division by 16|Above 0.5|
# |---|---|---|
# |0 and 4|0 and 0.25|Neither|
# |8 and 16|0.5 and 1|Only 16|
#
# A strict threshold excludes exactly 0.5. Compare > with >= when counting ink.
# ### Simulate a damaged label
# In grid[row, column], the top left is [0,0]. The slice [:3, 2:6] covers three rows and four columns. A slice may share storage with its parent. Copy before changing it.

# %%
damaged = grid.copy()
damaged[:3,2:6] = 0
ink = grid > 0
print("Nonblank pixels", ink.sum())
print("Ink lost", round(100*(1-damaged.sum()/grid.sum()),1), "%")

# Counting nonzero pixels gives equal weight to faint and dark marks. Summing intensity measures their combined strength instead.
# ### Model a fading scanner
# Broadcasting lets a column of eight factors multiply each row by a different number. The added axis changes shape from (8,) to (8,1). Omitting it fades columns instead.

# %%
import matplotlib.pyplot as plt
factors = np.linspace(1,.1,8)[:,None]
faded = grid * factors
fig, axes = plt.subplots(1,3,figsize=(9,3))
for ax, img, name in zip(axes,[grid,damaged,faded],["Original","Covered","Faded"]):
    ax.imshow(img, vmin=0, vmax=1, cmap="Blues")
    ax.set_title(name)
    ax.axis("off")
plt.show()
print("Recorded label", digits.target[9])

# The same colour scale keeps brightness comparable. A mask changes a selected region abruptly, whereas fading retains weak evidence throughout the image.
#
# Source · UCI Optical Recognition of Handwritten Digits via scikit-learn, E. Alpaydin and C. Kaynak. [Dataset record](https://doi.org/10.24432/C50P49).
# ### In class · 15 minutes
# Hide the left two columns and then the top two rows of ten images. Compare mean ink loss. Have a partner guess five altered images before seeing labels. Report one case where ink loss and readability disagree.
#
# **Exit question** · Which slice selects the first two rows? Choose between “grid[:2, :]” and “grid[:, :2]”. Defend your answer before checking the interactive reader.
# ## 32 · Independent assignment
#
# Compare the top two rows and left two columns on the first ten digits. Measure the loss per image and compare the average losses. Identify the image with the largest disagreement and ask another student to read it before showing the answer.
#
# Include your code, a small evidence table and a two-sentence decision. State the assumption that would most change your answer.
#
# **Discussion.** How would you keep the training and evaluation scans separate when selecting a mask?
# ### Worked solution

# %%
from sklearn.datasets import load_digits
import numpy as np

images = load_digits().images[:10]
total = images.sum((1, 2))
top = images[:, :2, :].sum((1, 2)) / total
left = images[:, :, :2].sum((1, 2)) / total
print(np.round(np.column_stack([top, left]), 3))
print(top.mean(), left.mean(), np.argmax(abs(top - left)))

# Each mask covers sixteen pixels. We divide the lost intensity by each image’s own total first so that the darkest sample cannot dominate the mean. The maximum absolute difference identifies the strongest example of location sensitivity. A human recognition trial should conceal the label and vary presentation order.
# ### Method index
#
# |Name|First explained in|
# |---|---|
# |`allclose`|22 · Transfer to handwriting|
# |`arange`|04 · Generate a grid of values|
# |`argmax`|18 · Sorting and order statistics|
# |`argsort`|18 · Sorting and order statistics|
# |`argwhere`|10 · Masks and thresholds|
# |`array`|01 · Why an array changes arithmetic|
# |`assert`|24 · Save and verify arrays|
# |`astype`|05 · Data types and memory|
# |`choice`|20 · Simulate a day|
# |`clip`|16 · Universal functions|
# |`concatenate`|14 · Join and split arrays|
# |`copy`|08 · Views and independent copies|
# |`default_rng`|20 · Simulate a day|
# |`divide`|17 · Missing values and guarded division|
# |`eye`|03 · Create arrays with a purpose|
# |`import`|01 · Why an array changes arithmetic|
# |`isfinite`|17 · Missing values and guarded division|
# |`ix_`|09 · Integer-array indexing|
# |`linspace`|04 · Generate a grid of values|
# |`log1p`|16 · Universal functions|
# |`max`|22 · Transfer to handwriting|
# |`mean`|10 · Masks and thresholds|
# |`min`|22 · Transfer to handwriting|
# |`moveaxis`|15 · Three-dimensional reasoning|
# |`percentile`|18 · Sorting and order statistics|
# |`print`|01 · Why an array changes arithmetic|
# |`ravel`|13 · Reshape and flatten|
# |`reshape`|02 · Dimensions and shape|
# |`shares_memory`|08 · Views and independent copies|
# |`sort`|18 · Sorting and order statistics|
# |`stack`|14 · Join and split arrays|
# |`std`|21 · Standardise fairly|
# |`sum`|10 · Masks and thresholds|
# |`where`|10 · Masks and thresholds|
# |`zeros`|03 · Create arrays with a purpose|
