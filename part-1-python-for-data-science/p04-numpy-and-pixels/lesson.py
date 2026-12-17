# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#P04) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p04-numpy-and-pixels/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p04-numpy-and-pixels/lesson.py)
#
# # Can you recognise 64 numbers?
#
# **P04 · NumPy arrays and masks**
#
# A scanner hides part of a parcel label. Locate the missing pixels, measure how much ink disappears and decide whether you can still read the digit. You will reuse these images in M13.

# %%
# ## An image is a table of measurements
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

# %%
# ## 01 / Recover the grid
# An array stores values of a common type. Shape gives the length of each axis. The digits collection represents an image as 64 intensities from 0 to 16. Reshape preserves their order while arranging eight rows of eight.

# %%
import numpy as np
from sklearn.datasets import load_digits
digits = load_digits()
grid = digits.data[9].reshape(8,8) / 16
print(grid.shape)
print((grid * 16).astype(int))

# %%
# ### Decode four pixels
#
# |Original row|After division by 16|Above 0.5|
# |---|---|---|
# |0 and 4|0 and 0.25|Neither|
# |8 and 16|0.5 and 1|Only 16|
#
# A strict threshold excludes exactly 0.5. Compare > with >= when counting ink.

# %%
# ## 02 / Simulate a damaged label
# In grid[row, column], the top left is [0,0]. The slice [:3, 2:6] covers three rows and four columns. A slice may share storage with its parent. Copy before changing it.

# %%
damaged = grid.copy()
damaged[:3,2:6] = 0
ink = grid > 0
print("Nonblank pixels", ink.sum())
print("Ink lost", round(100*(1-damaged.sum()/grid.sum()),1), "%")

# %%
# Counting nonzero pixels gives equal weight to faint and dark marks. Summing intensity measures their combined strength instead.
# ## 03 / Model a fading scanner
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

# %%
# The same colour scale keeps brightness comparable. A mask changes a selected region abruptly, whereas fading retains weak evidence throughout the image.
#
# Source · UCI Optical Recognition of Handwritten Digits via scikit-learn, E. Alpaydin and C. Kaynak. [Dataset record](https://doi.org/10.24432/C50P49).

# %%
# ## In class · 15 minutes
# Hide the left two columns and then the top two rows of ten images. Compare mean ink loss. Have a partner guess five altered images before seeing labels. Report one case where ink loss and readability disagree.
#
# **Exit question** · Which slice selects the first two rows? Choose between “grid[:2, :]” and “grid[:, :2]”. Defend your answer before checking the interactive reader.

# %%
# [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p04-numpy-and-pixels/practice.ipynb) · [Course index](https://businessanalyticslab.github.io/mlpa/)
