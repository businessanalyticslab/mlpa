# Python cell script · M13 · Neural networks
# https://businessanalyticslab.github.io/mlpa/guides/M13.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M13.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m13-neural-networks-and-vision/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m13-neural-networks-and-vision/practice.ipynb)
# # M13 · Neural networks
#
# A handwritten 9 becomes a 3 when a sticker covers part of a parcel label. The network is very sure of itself. Your team has to decide which parcels can travel without a human check.
#
# ### What you will decide
#
# The model learns weighted evidence from labelled scans. A strong output can still reflect an unfamiliar or damaged input.
#
# |Question|Case definition|
# |---|---|
# |What does one observation represent?|One eight-by-eight scan|
# |What do we want to learn?|Digit from zero to nine|
# |What information must stay outside the inputs?|A later corrected parcel code|
# |What happens after scoring?|Release or request a second reading|
#
# **Make a first call.** Write the action you would authorise today and one piece of evidence that could change it. Keep the note until the final briefing. If you work in a team, ask one person to represent the customer, another to defend the budget and a third to check how the evidence was collected.
#
# ### Choose a path
#
# |Session|Activity|Your output|
# |---|---|---|
# |1 · See the model|Explore the first 10 visual explanations|A sketch and a prediction in your own words|
# |2 · Change the setting|Move the method into the cinema case|A decision with a numerical comparison|
# |3 · Check the reasoning|Run the worked lab and compare with M12|A reproducible test and a limitation|
# |4 · Defend the decision|Complete the independent brief and practice file|A short recommendation for management|
#
# Start with the pictures. Move the controls in the [interactive guide](https://businessanalyticslab.github.io/mlpa/guides/M13.html), inspect a surprising result and try the question before opening its answer. In Colab run the cells from the beginning. Each case starts a fresh analysis and can reuse names from the previous one. In Spyder use the cell markers in the [Python file](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m13-neural-networks-and-vision/lesson.py). The saved tables are a reference for checking your own run. Randomised fits, runtime measurements and small numerical details can vary across installations.
#
# [Open the classroom simulation and quiz](https://businessanalyticslab.github.io/mlpa/#M13/lab)
# ### Pass a signal across the room
#
# Give one student the two input intensities 0.8 and 0.2. Another holds weights 2 and −1. A third holds a −0.5 bias card. A fourth passes positive numbers and blocks negatives. The final student multiplies by 1.2 and subtracts 0.3. Trace the message forward, then send a correction backwards.
#
# **Check yourself.** What should we notice?
#
# **Reasoning.** The first weighted sum is 1.4. The bias brings it to 0.9 and the gate passes that number unchanged. The output score becomes 0.78. Move the hidden bias to −1.5 and repeat. A score of −0.1 now closes the gate. The output still has its own bias, even though the hidden signal is silent.
#
# [Watch the narrated walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M13.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m13)
# ## 01 · Open the case file
# Our working file is [digits.csv](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/digits.csv). One row represents **one eight-by-eight scan**. The loader looks in the course data folder before using the public CSV. Keep the classroom examples separate from real customer data. For an online session with pandas imported as pd, use this one line.
#
# `df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/digits.csv")`
#
# The first number in shape is the number of observations. The second is the number of fields, including any answer column. Look at the first few entries and describe one row in everyday language. The display is deliberately narrow for wide files. The remaining fields stay available to Python.

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

def load_table(name):
    filename = name + ".csv"
    for folder in (Path("data"),Path("../../data")):
        if (folder/filename).exists():
            return pd.read_csv(folder/filename)
    return pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/"+filename)
df=load_table("digits")
print(df.shape)
display(df.iloc[:4,:8])

# ## 02 · Audit before you fit
# ### Check the storage types
#
# Numbers can encode categories, dates or actual measurements. Arithmetic on a room identifier has very different meaning from arithmetic on a room price. Identify which fields can sensibly be averaged. A column of text may need encoding, parsing or exclusion. An input that carries the answer must stay outside the model regardless of its storage type.

# %%
display(df.dtypes.value_counts())

# ### Count incomplete observations
#
# A blank data cell means an observation was not recorded. It does not automatically mean an event failed to happen. Count rows with at least one missing field before deciding what can be salvaged. Ask whether the people with missing records could systematically differ. A complete file can also omit entire transactions that never reached the system.

# %%
print('Rows with missing values',df.isna().any(axis=1).sum())

# ### Investigate apparent duplicates
#
# An exact repeated row is a lead for an audit. Two distinct customers can make identical choices, and repeated observations can reflect real demand. Establish the business key before deleting records. Conversely, two near-identical revisions of the same incident can escape this test and enter both training and evaluation.

# %%
print('Exact repeated rows',df.duplicated().sum())

# ### Check the range of possible answers
#
# Distinct counts expose constants, switches and possible identifiers. Two observed values could mean a genuine binary flag or a feature recorded on only two dates. Nearly one unique value per record can indicate a key that memorises rows. Check its definition before using it as evidence.

# %%
display(df.iloc[:,:7].nunique())

# ### Look for impossible values
#
# Read the minimum, middle and maximum where available. For text columns look at the common value and frequency. A summary can make an impossible value visible but cannot certify every relationship between columns. Ask what the person recording the observation was permitted to enter. Verify a surprising value against the source before changing it.

# %%
display(df.iloc[:,:7].describe(include='all').T.round(2))

# **Review decision.** Reserve a later corrected parcel code for the appropriate later audit. Name a field that would become unreliable if the source software changed. Who should be notified before the next prediction?
# ## 03 · Read a picture as evidence
# A parcel sorter receives sixty-four brightness readings. The expected answer is one digit. A person recognises a loop or stroke. A dense network receives a fixed sequence of numbers. Each row of eight follows the previous row. Keep the same order at training and prediction. A change of orientation can leave the amount of ink identical and destroy the useful pattern.

# %%
X = df.drop(columns="label").to_numpy(dtype=float) / 16
y = df.label.to_numpy()
img = X[9].reshape(8, 8)
fig, axs = plt.subplots(1, 3, figsize=(9, 3))
for ax, pic, name in zip(
    axs, [img, img.T, np.flipud(img)], ["Original", "Swap axes", "Flip rows"]
):
    ax.imshow(pic, cmap="Blues", vmin=0, vmax=1)
    ax.set_title(name)
    ax.axis("off")
    print(pic.sum())
plt.show()
print("Original label", y[9])

# The scanner records intensities from zero to sixteen. Dividing by sixteen gives comparable inputs. A model can react differently to a rotation even when total brightness stays fixed. Ask a classmate to read the pictures before showing the label.
# ### Method notes
#
# **`reshape`**  The new dimensions must multiply to the original number of entries. The single inferred dimension is written as −1. A successful reshape proves a size constraint, but only the source order can establish the meaning of the new coordinates.
# **Check yourself.** Why preserve the original file?
#
# **Reasoning.** It lets the audit distinguish genuine ambiguity from a mistake in preprocessing.
# ## 04 · Teach one detector
# Reduce the image to two pretend inputs, brightness at a loop and brightness in an unwanted gap. Give the loop weight 2 and the gap weight −1. A weight describes how strongly a reading influences a score. The bias is an adjustable starting value. With a bias of −0.5 and readings 0.8 and 0.2 the result is 1.6 − 0.2 − 0.5 = 0.9. This is one neuron before activation.

# %%
x = np.arange(0, 1.01, 0.1)
view = pd.DataFrame(
    {f"Gap {g}": 2 * x - g - 0.5 for g in [0, 0.2, 0.8]}, index=x.round(1)
)
view.index.name = "Loop brightness"
view.columns.name = "Weighted input"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot(
    ax=ax,
    marker="o",
    ms=4,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **1.0** on the loop brightness axis, read **Gap 0** as 1.5 and **Gap 0.2** as 1.3.
#
# The parallel lines differ because the gap offsets the score. Changing the loop weight changes their slope. Bias allows the detector to be quiet until enough evidence arrives. These illustrative weights are chosen by hand. A trained network adjusts them from examples.
# ### Check the calculation
#
# Inspect the range of the displayed values in each column. The minimum and maximum may belong to different rows.

# %%
display(view.agg(['min','max']).round(4))

# ### Method notes
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.
# **Check yourself.** What happens when both inputs are zero?
#
# **Reasoning.** The score equals the bias. The activation decides what reaches the next layer.
# ## 05 · Why activation changes the model
# A linear score followed by another linear score can be collapsed into one multiplication and addition. More layers alone would add no new shapes. ReLU clips negative scores to zero. Sigmoid compresses scores into the interval from zero to one. Tanh ranges from minus one to one. A stack of detectors can combine several bends to create a complicated boundary.

# %%
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


z = np.arange(-4, 4.1, 0.5)
view = pd.DataFrame(
    {"ReLU": np.maximum(z, 0), "Sigmoid": sigmoid(z), "Tanh": np.tanh(z)},
    index=z,
)
view.index.name = "Input score"
view.columns.name = "Activation"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot(
    ax=ax,
    marker="o",
    ms=4,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **4.0** on the input score axis, read **ReLU** as 4 and **Sigmoid** as 0.982.
#
# ReLU passes a positive score unchanged and gives no local gradient on the negative side. Sigmoid changes very little at extreme values. In a deep chain those small slopes can weaken learning. A probability-like number is useful at an output but hidden activations are intermediate features.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# ### Method notes
#
# **`idxmax`**  The result is a label attached to a largest value. On a DataFrame the default searches each column independently. In a tie it chooses the first occurrence. That is a programming convention. A service queue may require a documented tie rule of its own.
# **Check yourself.** Can a ReLU output exceed one?
#
# **Reasoning.** Yes. It represents strength of evidence here. It is not a probability.
# ## 06 · Follow a forward pass
# Keep the detector score of 0.9. ReLU passes it forward. Multiply by an output weight of 1.2 and add an output bias of −0.3. This gives 0.78. The sigmoid turns it into a probability for a simplified yes-or-no label. The forward pass is just this sequence from observed values to the model answer. Nothing learns until the answer is compared with the target.

# %%
def forward(w):
    z = 0.8 * w - 0.2 - 0.5
    h = max(z, 0)
    logit = 1.2 * h - 0.3
    return z, h, logit, sigmoid(logit)


print(forward(2))
weights = np.arange(0, 3.1, 0.25)
view = pd.DataFrame(
    {
        "Hidden response": [forward(w)[1] for w in weights],
        "Output probability": [forward(w)[3] for w in weights],
    },
    index=weights,
)
view.index.name = "First weight"
view.columns.name = "Response on each scale"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot(
    ax=ax,
    marker="o",
    ms=4,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **0.0** on the first weight axis, read **Hidden response** as 0 and **Output probability** as 0.4256.
#
# The early flat part occurs because ReLU blocks the signal. The output bias still produces a probability. Once the hidden unit switches on, its output increases linearly and the probability eventually flattens.
# ### Check the calculation
#
# Inspect the last two rows. These are selected by position. Check how the source table was ordered before treating them as the latest observations.

# %%
display(view.tail(2).round(3))

# **Check yourself.** If the output weight were zero, would this detector matter?
#
# **Reasoning.** It would still compute a response but have no influence through that connection.
# ## 07 · Give the mistake a size
# Assume the correct label is yes. The loss is minus the natural log of the model’s probability for yes. If the correct answer were no, the relevant probability would be one minus the forecast. The same picture can therefore ask for opposite changes depending on its label. Bad labels teach a very capable model the wrong lesson.

# %%
def loss(w):
    return -np.log(forward(w)[-1])


view = pd.DataFrame(
    {
        "Target yes": [loss(w) for w in weights],
        "Target no": [-np.log(1 - forward(w)[-1]) for w in weights],
    },
    index=weights,
)
print(loss(2))
view.index.name = "First weight"
view.columns.name = "Binary log loss"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot(
    ax=ax,
    marker="o",
    ms=4,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **1.5** on the first weight axis, read **Target yes** as 0.5544 and **Target no** as 0.8544.
#
# The vertical height is the penalty. The local slope tells us which small adjustment reduces that penalty. Near a plateau many different weights produce the same mistake. Looking only at classification accuracy can conceal a meaningful probability improvement.
# ### Check the calculation
#
# Read the simple column averages. Each plotted row receives equal weight regardless of how many observations it represents.

# %%
print(view.mean().round(4))

# ### Method notes
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.
# **Check yourself.** Why distinguish loss from misclassification rate?
#
# **Reasoning.** A probability change from 0.55 to 0.85 improves loss for a positive example without changing the predicted class.
# ## 08 · Pass responsibility backwards
# Backpropagation computes how sensitive the loss is to each weight. Begin at the output. For sigmoid with binary log loss the derivative with respect to the output score is predicted probability minus target. Multiply that by the outgoing weight 1.2, the local ReLU slope of one and the input 0.8. Each factor answers how much of a small change reaches the next stage. This multiplication is the chain rule.

# %%
p = forward(2)[-1]
signal = p - 1
grad = signal * 1.2 * 1 * 0.8
print("Gradient", grad)
eps = np.array([0.5, 0.1, 0.01, 0.001, 0.0001])
view = pd.DataFrame(
    {
        "Numerical": [(loss(2 + e) - loss(2 - e)) / (2 * e) for e in eps],
        "Backprop": grad,
    },
    index=list(map(str, eps)),
)
view.index.name = "Probe size"
view.columns.name = "Loss slope"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot.bar(
    ax=ax,
    rot=28,
    width=0.76,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **0.5** on the probe size axis, read **Numerical** as -0.3046 and **Backprop** as -0.3017.
#
# The numerical check nudges one weight in both directions and divides the change in loss by the separation. Agreement builds confidence in the calculation. A real model reuses intermediate derivatives for all parameters. Backpropagation supplies gradients. An optimiser uses them to change weights.
# ### Check the calculation
#
# Look at the last row in isolation and reconstruct its position on the chart.

# %%
print(view.iloc[-1].round(4))

# ### Method notes
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.
#
# **`map`**  A dictionary mapping replaces each known input with its associated output and typically yields a missing value for an absent key. List the unmapped source values before using the result as a grouping variable.
# **Check yourself.** What would happen to this gradient if the hidden score were negative?
#
# **Reasoning.** The ReLU derivative would be zero and this example would send no learning signal to that weight.
# ## 09 · Choose a learning speed
# Gradient descent subtracts learning rate times gradient. A negative gradient therefore increases the weight. A step that helps this one image can hurt others. To see overshooting clearly, imagine a separate bowl-shaped loss equal to the square of the distance from weight three. Its slope is twice that distance. Follow several updates starting from zero.

# %%
print("New detector weight", 2 - 0.1 * grad)


def train(rate):
    w = 0.0
    path = [w]
    for i in range(8):
        w -= rate * 2 * (w - 3)
        path.append(w)
    return path


view = pd.DataFrame({str(r): train(r) for r in [0.1, 0.5, 0.9, 1.05]})
view.index.name = "Update"
view.columns.name = "Weight on the illustrative bowl"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot(
    ax=ax,
    marker="o",
    ms=4,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **8** on the update axis, read **0.1** as 2.4967 and **0.5** as 3.
#
# The half-step happens to solve this simple bowl in one move. The 0.9 path alternates around the optimum. The largest rate swings farther away. Real loss surfaces have many directions and no universal best rate.
# ### Check the calculation
#
# Locate the smallest plotted value in each column. If two rows tie the first one is returned.

# %%
print(view.idxmin())

# ### Method notes
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.
#
# **`idxmin`**  This returns the index label at the smallest observed value per column. Look back at the table to recover the value itself. When several settings perform almost equally, consider simplicity, sampling uncertainty and whether the improvement clears a business hurdle.
# **Check yourself.** Why not simply take tiny steps?
#
# **Reasoning.** Training time increases and the model may stop before learning useful patterns.
# ## 10 · Grow to ten classes
# A hidden layer of sixteen neurons receives 64 inputs each. Add one bias per neuron. The output layer has ten scores and receives sixteen values per score. Its ten biases are separate. Softmax subtracts the largest score for numerical stability, exponentiates and normalises across the ten alternatives. Increasing one score reduces the share available to the others.

# %%
width = np.array([4, 8, 16, 32, 64])
view = pd.DataFrame(
    {"Input to hidden": 65 * width, "Hidden to output": (width + 1) * 10},
    index=width,
)
logits = np.arange(10) / 2
parts = np.exp(logits - logits.max())
print(parts / parts.sum())
print(view.sum(axis=1))
view.index.name = "Hidden units"
view.columns.name = "Trainable parameters"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot.bar(
    ax=ax,
    rot=28,
    width=0.76,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **64** on the hidden units axis, read **Input to hidden** as 4,160 and **Hidden to output** as 650.
#
# At width sixteen there are 1,040 parameters in the first layer and 170 in the second. Softmax forces one shared budget because the task expects one digit. A parcel can have several damage types simultaneously, which would require different output logic.
# ### Check the calculation
#
# Count rows and series before comparing the bars. A summary row may represent many transactions.

# %%
print(view.shape)

# **Check yourself.** Does a high maximum prove the image is a digit?
#
# **Reasoning.** No. Even a blank or unfamiliar pattern receives a distribution over the available classes.
# ## 11 · Decide when to stop
# A mini-batch is a subset used for one update. An epoch is a pass through the training data. With 1,200 images and batches of 60, an epoch has twenty batches. Track performance on separate validation images. Weight regularisation discourages excessively large values. Early stopping keeps an earlier model if validation stops improving. Reserve independent examples for the final audit.

# %%
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

A, B, a, b = train_test_split(
    X, y, train_size=1200, stratify=y, random_state=9
)
net = MLPClassifier(
    hidden_layer_sizes=(16,),
    batch_size=60,
    learning_rate_init=0.01,
    alpha=0.001,
    random_state=3,
)
history = []
for epoch in range(15):
    net.partial_fit(A, a, classes=np.arange(10))
    history.append([net.score(A, a), net.score(B[:300], b[:300])])
view = pd.DataFrame(
    history, index=range(1, 16), columns=["Training", "Validation"]
)
print([w.shape for w in net.coefs_])
view.index.name = "Epoch"
view.columns.name = "Accuracy"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot(
    ax=ax,
    marker="o",
    ms=4,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **1** on the epoch axis, read **Training** as 0.53 and **Validation** as 0.5567.
#
# The two lines reveal whether better memorisation transfers to withheld examples. A fixed split on a small dataset cannot establish performance on new handwriting styles. The final network here is the fifteenth model, without automatic early stopping.
# ### Check the calculation
#
# Place the first and last observations side by side. Check whether looking only at these two would hide a reversal in the middle.

# %%
display(view.iloc[[0,-1]].round(3))

# ### Method notes
#
# **`train_test_split`**  Pass predictors and labels together so the random selection preserves alignment. test_size controls how much to reserve. stratify asks the split to preserve approximate class proportions. It does not protect against repeated people or later dates entering both partitions. Choose the split design before training.
#
# **`MLPClassifier`**  hidden_layer_sizes is a tuple. A trailing comma in (16,) means one layer with sixteen units. The network also creates an output layer suited to the class count. alpha controls a weight penalty. The solver determines how parameters move, so learning-rate options are relevant only to solvers that use them.
#
# **`partial_fit`**  For estimators supporting incremental learning, this method updates an existing fit. An MLP call makes one pass over the supplied observations and preserves optimiser state for the next call. Supply all possible classes on the first call so the output structure can be allocated.
#
# **`score`**  The default score depends on the estimator. Classifiers commonly report fraction correct and regressors commonly report R². Always identify the metric before comparing results. A custom scoring rule can be more appropriate when the decision has a hard capacity limit or unequal costs.
# **Check yourself.** Why split by writer where possible?
#
# **Reasoning.** Repeated handwriting from one person can make the test easier than deployment to unfamiliar writers.
# ## 12 · Send uncertain parcels to a person
# Examine the highest-confidence errors. A model can be confidently wrong about a faint or unusual digit. Set aside a review lane and record both the fraction diverted and the error rate among parcels released automatically. At a fixed staff budget an apparently safer threshold can create a queue that itself delays deliveries.

# %%
test = B[300:]
labels = b[300:]
probs = net.predict_proba(test)
pred = probs.argmax(1)
conf = probs.max(1)
wrong = np.where(pred != labels)[0]
ids = wrong[np.argsort(-conf[wrong])][:6]
fig, axes = plt.subplots(1, 6, figsize=(10, 2.4))
for ax in axes:
    ax.axis("off")
for ax, i in zip(axes, ids):
    ax.imshow(test[i].reshape(8, 8), cmap="Blues")
    ax.set_title(f"{labels[i]} read as {pred[i]}\n{conf[i]:.0%}")
plt.tight_layout()
plt.show()
print("Errors", len(wrong), "of", len(labels))

# Cover the titles and read the samples yourself. Decide which might need a second human opinion. In the linked drawing lab, remove one stroke and watch the class ranking. The browser uses a separately trained network, so compare behaviour rather than expecting identical scores.
# ### Method notes
#
# **`predict_proba`**  One incoming row produces one row of class probabilities. Look up the ordering in classes_. The slice [:, 1] keeps the second column for every row. It represents the positive event here because the classes are ordered zero then one. A score needs calibration evidence before using it to provision rooms or staff.
#
# **`argmax`**  An index of a maximum is useful for locating the associated observation. If several positions share that value, the first can be returned. On a multidimensional array a flattened position needs conversion back to coordinates.
#
# **`where`**  With a condition and two alternatives, the result uses the first alternative at true positions and the second elsewhere. Both argument expressions can be evaluated before selection. Use a guarded numerical operation when an invalid division is possible.
#
# **`argsort`**  The result contains the original positions in sorted order. Use it as a shared ordering for measurements, labels and other aligned fields. This avoids losing the link between a high numerical value and its owner.
# **Check yourself.** What evidence would you collect before automating?
#
# **Reasoning.** Record labels from a representative new scanner, manually check some accepted items and estimate review workload during peak hours.
# ## 13 · Compare the same observations
# Imagine fixing a scanner that shifts the image one column right and crops the edge. Compare that damaged reading with the same unshifted image. Keep the network fixed.
#
# The unit on the report is **misreads per image**. Call the current arrangement A and the proposed alternative B. Lower cost is better. To compare them fairly, retain both outcomes on the same row. An easy case should help both methods, and a difficult case should challenge both. Comparing A on an ordinary Monday and B during a disruption would mix a change of method with a change of workload.
#
# We will subtract B from A. A positive number means the proposed change saves something. A negative number means it makes this case worse. This convention is easy to reverse by accident, so check the first observation by hand before showing the result to a manager.

# %%
d = test.reshape(-1, 8, 8)
damaged = np.zeros_like(d)
damaged[:, :, 1:] = d[:, :, :-1]
changed = net.predict(damaged.reshape(-1, 64))
before_cost = np.asarray((changed != labels).astype(int), dtype=float)
after_cost = np.asarray((pred != labels).astype(int), dtype=float)
print(len(before_cost), len(after_cost))


# %%
paired = pd.DataFrame(
    {"A": before_cost, "B": after_cost, "group": np.asarray(labels)}
)
assert paired.notna().all().all()
display(paired.head())


# %%
paired["saving"] = paired.A - paired.B
display(paired.head(1))


# %%
print(paired[["A", "B", "saving"]].mean())


# %%
print(
    "Reconciled",
    np.isclose(paired.saving.mean(), paired.A.mean() - paired.B.mean()),
)

# The average difference should equal the difference between the averages when every row appears once on each side with equal weight. Passing that identity alone cannot detect a shuffled prediction column. Record order and identifiers matter because every later claim about winners and losers depends on correct pairing.
# ## 14 · Look beyond the average
# Ask five people to share a change worth a total of ten units. Everyone might gain two. Alternatively, one person might gain thirty and the other four lose five each. Both stories have the same mean. Only the second needs an explanation of who carries the loss. Classify rows as improvements, ties or deteriorations. A tiny tolerance stops numerical rounding from turning a tie into an apparent win.
#
# The median describes the middle observation after sorting. A mean well above the median suggests that the largest improvements deserve inspection. When most cases tie, the median can stay at zero even as the total changes. The largest gain and loss are useful starting points for investigation. They are poor estimates of what every customer should expect.

# %%
paired["change"] = np.select(
    [paired.saving > 1e-8, paired.saving < -1e-8],
    ["Better", "Worse"],
    default="Tie",
)
print(paired.change.value_counts())


# %%
display(paired.saving.quantile([0, 0.1, 0.5, 0.9, 1]))


# %%
display(paired.nlargest(3, "saving"))


# %%
display(paired.nsmallest(3, "saving"))


# %%
counts = paired.change.value_counts().reindex(
    ["Better", "Tie", "Worse"], fill_value=0
)
fig, ax = plt.subplots(figsize=(7, 2.6), layout="constrained")
bars = ax.barh(counts.index, counts, color=["#00695c", "#82918f", "#b34b19"])
ax.bar_label(bars)
ax.set_xlabel("Paired observations")
ax.margins(x=0.13)
plt.show()

# A positive saving represents a misread avoided through input correction. The experiment combines displacement and edge loss. Separate those mechanisms with a padded image before blaming only the alignment. Try covering the totals and reading only the three bars. What conclusion would you draw? Now recover the sizes of gains and losses. Explain why a majority vote over cases need not agree with the total saving.
# ## 15 · Who carries the downside?
# A team may accept a small average loss in exchange for more consistent service to a group exposed to larger harms. Another may need a clear minimum improvement in every group before rollout. State the rule before seeing the breakdown. Choose a column already meaningful in the case and check both average and total. They answer different management questions.
#
# An average gives a sense of typical exposure for someone in that group. A total gives an indication of how much that group contributes to the portfolio result. A small group can experience the largest deterioration per person and still leave barely a mark on the total. Keep groups with few examples visible and resist precise claims about them.

# %%
summary = paired.groupby("group").saving.agg(["size", "mean", "sum"])
display(summary)


# %%
print("Rows accounted for", summary["size"].sum() == len(paired))


# %%
print("Equal group weights", summary["mean"].mean())


# %%
print("Observed mix", np.average(summary["mean"], weights=summary["size"]))


# %%
fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
ax.barh(
    summary.index.astype(str),
    summary["mean"],
    color=np.where(summary["mean"] >= 0, "#00695c", "#b34b19"),
)
ax.axvline(0, color="#273847")
ax.set_xlabel("Mean saving in misreads per image")
plt.show()

# The weighted calculation should reproduce the overall mean. The equally weighted calculation describes a hypothetical mix where every group contributes equally. Neither automatically represents next month. Ask operations for a forecast of the incoming mix and test a proposal under both ordinary and difficult conditions.
# ## 16 · Could a few observations change the story?
# Imagine drawing the same number of cases from this file with replacement. Some appear twice, some disappear. Keep the comparison between A and B intact by sampling complete differences. Calculate their average. Repeating this exercise creates a bootstrap distribution. Its spread shows how sensitive this summary is to the particular observations represented in the file.
#
# The fitted models stay fixed. We are not repeating training, choosing new settings or simulating new competitors. A narrow range cannot repair leakage or biased selection. If several rows describe the same person or week, sample those independent units together for a serious analysis. A class demonstration on individual rows is only a first check.
#
# Use the middle ninety percent of simulated means as a descriptive sensitivity range. A range that crosses zero allows reversals under these resampled mixes. A range entirely on one side still leaves the practical question of how large an improvement would justify the change.

# %%
gains = paired.saving.to_numpy()
draw_rng = np.random.default_rng(42)
print(draw_rng.choice(gains, size=5))


# %%
draws = np.array(
    [
        draw_rng.choice(gains, size=len(gains), replace=True).mean()
        for _ in range(1000)
    ]
)
print(draws[:5])


# %%
limits = np.quantile(draws, [0.05, 0.5, 0.95])
print(limits)


# %%
print("Resampled means below zero", sum(draws < 0))


# %%
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
ax.hist(draws, bins=22, color="#00695c")
ax.axvline(0, ls="--", color="#b34b19", label="No improvement")
ax.axvline(gains.mean(), color="#373584", label="Recorded mean")
ax.set(xlabel="Mean paired saving", ylabel="Resamples")
ax.legend(frameon=False)
plt.show()


# %%
print("Largest absolute difference", np.abs(gains).max())


# %%
print(
    "Average without largest absolute case",
    np.delete(gains, np.argmax(abs(gains))).mean(),
)


# %%
print(
    "Reversal check",
    np.sign(gains.mean())
    != np.sign(np.delete(gains, np.argmax(abs(gains))).mean()),
)

# Removing one influential record is a sensitivity question. The original result remains the primary comparison unless the underlying observation is demonstrably wrong. If a sign turns on one example, retrieve that example, document what happened and request another period before making an expensive commitment.
#
# **Brief the room.** Draw a horizontal line at zero and mark the recorded mean and both ends of the resampling range. Explain what uncertainty this drawing leaves out. Name a condition under which you would deliberately choose the method with the higher recorded cost.
# ## 17 · The cinema commission
# Replace image pixels with booking features. A hidden unit can now combine strong advance sales with a weekend indicator. Test whether a wider network helps a small venue. The venue runs one screening of each of three film categories every day. Each auditorium has 160 seats. The manager must plan before the doors open. Advance reservations, posted ticket price, a pre-show rating and weekend status are available. Final occupancy is the answer. The busy flag is calculated from that answer at 110 seats. Both would leak the future if used as predictors.

# %%
cin = load_table("cinema")

features = pd.get_dummies(
    cin[["advance", "price", "rating", "weekend", "film"]], dtype=float
)
truth = cin.busy
build = cin.day <= 126
review = cin.day.between(127, 168)
hold = cin.day > 168
assert not features.columns.isin(["seats", "busy"]).any()
display(cin.head(3))
view = cin[build].groupby("film")[["advance", "seats"]].mean()
view.index.name = "Film"
view.columns.name = "Mean tickets"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot.bar(
    ax=ax,
    rot=28,
    width=0.76,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **Comedy** on the film axis, read **advance** as 32.5 and **seats** as 89.3095.
#
# The distance between advance and final counts is the walk-up audience. A popular show can sell many seats on the day even when the booking screen is quiet. These fictional records include a capacity ceiling. A sellout records seats filled and cannot tell you how many disappointed customers left.
# ### Check the calculation
#
# Identify the tick labels used in this comparison. They describe the groups or settings, not necessarily a continuous timeline.

# %%
print(view.index.tolist())

# ### Method notes
#
# **`get_dummies`**  A text category becomes a collection of indicator columns. The cinema programme is predeclared as Comedy, Family and Thriller throughout the simulation. In a live pipeline fit an encoder on training records and define an explicit response to a category outside the approved catalogue.
#
# **`between`**  The result tests a range of values and includes both boundaries by default. Count observations at the endpoints before changing the inclusion rule. A narrow range can select a surprising number of exact ties in rounded data.
#
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.
# **Check yourself.** Would you group different films shown on the same day into different random partitions?
#
# **Reasoning.** Avoid it. They share a calendar and may share outside shocks. We hold out whole dates in order.
# ## 18 · Agree on a fair comparison
# The first eighteen weeks form a training period. The next six are the rehearsal. The last six are held back for audit. A manager already knows some screenings fall on a weekend. An inexpensive alternative is to look up the average outcome for the same kind of day. Build that lookup with the training period alone. A challenger must improve on something this simple to justify its support costs.

# %%
lookup = truth[build].groupby(cin.weekend[build]).mean()
reference = cin.weekend.map(lookup)
view = (
    pd.DataFrame(
        {"Typical day": reference[review], "Observed": truth[review]}
    )
    .groupby(cin.day[review].sub(127) // 7 + 1)
    .mean()
)
view.index.name = "Rehearsal week"
view.columns.name = "Busy share"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot(
    ax=ax,
    marker="o",
    ms=4,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **6** on the rehearsal week axis, read **Typical day** as 0.2698 and **Observed** as 0.1429.
#
# A quiet line can arise because every week contains the same number of weekend screenings. That tells us the average pattern is fixed. It hides differences between Friday’s thriller and Sunday’s family film. This is why we will also grade individual predictions.
# ### Check the calculation
#
# Switch the rows and columns. The same observations can be easier to inspect across a row than down a long table.

# %%
display(view.round(2).T)

# **Check yourself.** Can the weekly averages agree while every individual forecast is wrong?
#
# **Reasoning.** Yes. High and low errors can offset. Rearranging predictions across shows preserves the weekly mean.
# ## 19 · Rehearse the settings
# Change one choice at a time. Here that choice is hidden width. Each candidate receives the same training examples and the same rehearsal dates. A fresh estimator prevents information from one trial spilling into the next. Square the difference between probability and the zero-or-one busy flag. This Brier score rewards honest probability estimates. A prediction of 0.8 costs 0.04 when the room is busy and 0.64 otherwise.

# %%
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier


def screen(v):
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(v,),
            solver="lbfgs",
            alpha=2,
            max_iter=1500,
            random_state=7,
        ),
    )
    model.fit(features[build], truth[build])
    p = pd.Series(model.predict_proba(features)[:, 1], index=cin.index)
    cost = (truth - p) ** 2
    return model, p, cost


grid = [1, 2, 4, 8, 16, 32]
trials = []
for v in grid:
    fitted, p, errors = screen(v)
    trials.append([errors[build].mean(), errors[review].mean()])
view = pd.DataFrame(
    trials, index=list(map(str, grid)), columns=["Training", "Rehearsal"]
)
print("Lowest rehearsal value", view.Rehearsal.idxmin())
view.index.name = "Hidden width"
view.columns.name = "Mean squared probability error"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot(
    ax=ax,
    marker="o",
    ms=4,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **1** on the hidden width axis, read **Training** as 0.0574 and **Rehearsal** as 0.0761.
#
# A low training value is useful for diagnosing fit. It is a poor reason to prefer a model in isolation. Compare the size of any rehearsal improvement with the cost of another feature, a slower process or an extra staffing commitment. The final block is still sealed.
# ### Check the calculation
#
# Read the highest value in each series. Use the full table to find the observation behind it.

# %%
print(view.max().round(3))

# ### Method notes
#
# **`make_pipeline`**  Follow the arguments from left to right like stations at an airport. Each intermediate station must know how to transform a table. The final station makes the decision or estimate. A validation routine can copy and fit this entire chain in each round, protecting the validation rows from the learning steps.
#
# **`StandardScaler`**  Each column gets its own training mean and scale. A transformed value of two means two fitted standard deviations above that column’s mean. It does not mean twice the original amount. Save these values for later inference. Large outliers can pull both the mean and the scale, so inspect distributions first.
#
# **`fit`**  This is where the estimator learns. Read the arguments before looking at the score. Inputs belong in X, and a supervised estimator also needs the matching targets in y. The fitted object holds learned quantities. Calling fit again usually replaces the previous fit. Give candidates separate objects when comparing them.
# **Check yourself.** Why might the top two settings change places next month?
#
# **Reasoning.** Each is being judged on a limited number of programme weeks. A holiday or a surprise success can change their ranking.
# ## 20 · Put one forecast on the desk
# The venue proposes hidden width of 8 as a fixed demonstration policy. It was specified before ranking the candidates and need not win the rehearsal. Keep that proposal unchanged for the audit. First read six consecutive shows. Identify the largest disagreement and explain what a manager would have seen at the time. A record number is an identifier here. It carries no legitimate information about popularity.

# %%
v = 8
candidate, p, errors = screen(v)
display(
    cin.loc[review, ["day", "film", "advance", "rating", "price"]].head(6)
)
view = pd.DataFrame(
    {
        "Chance of a crowd": p[review],
        "Observed": truth[review],
        "Simple rule": reference[review],
    }
).iloc[:6]
view.index.name = "Record"
view.columns.name = "Busy share"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot.bar(
    ax=ax,
    rot=28,
    width=0.76,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **383** on the record axis, read **Chance of a crowd** as 0.0001 and **Observed** as 0.
#
# A single interesting row can expose a unit error or a missing factor. It cannot determine aggregate quality. Read examples where the simple rule is closer as carefully as the ones where the proposed model excels. For live use the observed column would be blank until after the show.
# ### Check the calculation
#
# Locate the first observation by position. Check the units before interpreting its values.

# %%
print(view.iloc[0].round(4))

# **Check yourself.** What should a supervisor record when overriding the forecast?
#
# **Reasoning.** Keep the original number, revised decision, timestamp and reason. Later outcomes can then inform both policies.
# ## 21 · Open the final six weeks
# Keep the previous model and the simple rule frozen. Group their losses by programme. An attractive venue-wide result might conceal an unworkable service for families. Conversely, an expensive intervention across all auditoriums might be unnecessary if the problem is confined to one audience. Use the same loss rule for the reference and challenger.

# %%
baseline_loss = (truth - reference) ** 2
audit_loss = pd.DataFrame(
    {"Simple": baseline_loss[hold], "Candidate": errors[hold]}
)
display(audit_loss.mean())
view = audit_loss.groupby(cin.film[hold]).mean()
print("Counts", cin.film[hold].value_counts())
view.index.name = "Programme"
view.columns.name = "Mean squared probability error"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot.bar(
    ax=ax,
    rot=28,
    width=0.76,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **Family** on the programme axis, read **Simple** as 0.1563 and **Candidate** as 0.0829.
#
# A lower bar is preferable under the stated measure. Check the count before giving a subgroup veto power. A film festival or unusual run of weather could dominate a short test. Ask for operational records from the same dates to investigate causes.
# ### Check the calculation
#
# Inspect the range of the displayed values in each column. The minimum and maximum may belong to different rows.

# %%
display(view.agg(['min','max']).round(4))

# ### Method notes
#
# **`value_counts`**  A frequency table counts observed occurrences, normally in descending frequency order. Pass dropna=False to expose missing entries. With normalize=True the denominator depends on which records survived the selection.
# **Check yourself.** Can a poor result be deleted because the rival cinema opened?
#
# **Reasoning.** It describes exactly the environment the business now faces. Report it and define a new trial if conditions warrant a change.
# ## 22 · Stress the business case
# Imagine a manager who can absorb idle capacity but faces escalating complaints when too few resources are available. Keep the forecasts fixed. Increase the charge for underestimating demand. The comparison is about the consequences of the policy. Changing a price in this calculation does not change the history of the screenings.

# %%
def penalty(est, mult):
    flag = est[hold] >= 0.4
    return 180 * (flag.astype(float) + mult * (flag) * truth[hold]).mean()


rates = [1, 2, 3, 4, 5, 6]
view = pd.DataFrame(
    {
        name: [penalty(est, c) for c in rates]
        for name, est in [("Simple", reference), ("Candidate", p)]
    },
    index=rates,
)
view.index.name = "Shortfall multiplier"
view.columns.name = "Assumed INR per show"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot(
    ax=ax,
    marker="o",
    ms=4,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **1** on the shortfall multiplier axis, read **Simple** as 72.8571 and **Candidate** as 64.2857.
#
# A flag triggers ₹180 of staffing. Every uncovered busy show costs the multiplier times ₹180. The default flag threshold is 0.4 unless the policy explicitly set a different threshold. The slope reveals exposure to shortages. Parallel lines suggest similar exposure under these assumptions.
# ### Check the calculation
#
# Find where each series reaches its highest displayed value. A high value may represent a cost, so decide which direction is desirable.

# %%
print(view.idxmax())

# ### Method notes
#
# **`astype`**  This conversion asks for a representation, not a cleaning strategy. A narrow integer type may discard fractional detail or overflow. Test both the range before conversion and a small round trip afterwards.
# **Check yourself.** What could make these straight lines inappropriate?
#
# **Reasoning.** Overtime bands, fixed shift lengths and penalties that jump after the first serious incident all create nonlinear costs.
# ## 23 · Cross-examine the result
# The finance director asks whether the result depends on one unusually good week. Remove one complete audit week at a time and recalculate the advantage of the candidate. Positive values mean the proposed method has lower average loss. Removing an entire week keeps the weekday mix balanced. It also treats shows sharing the same dates as a group.

# %%
week = (cin.day[hold] - 169) // 7
delta = audit_loss.Simple - audit_loss.Candidate
view = pd.DataFrame(
    {
        "With one week removed": [delta[week != i].mean() for i in range(6)],
        "Full period": delta.mean(),
    },
    index=range(1, 7),
)
print("Weekly advantage", delta.groupby(week).mean())
view.index.name = "Week removed"
view.columns.name = "Reduction in primary loss"
display(view.round(4))


# %%
fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
view.plot.bar(
    ax=ax,
    rot=28,
    width=0.76,
    color=["#00695c", "#454399", "#b65015", "#668195"],
)
ax.set_ylabel(view.columns.name)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    title=None,
    frameon=False,
    ncol=2,
    loc="lower left",
    bbox_to_anchor=(0, 1),
)
ax.grid(axis="y", alpha=0.18)
plt.show()

# ### Read one point
#
# At **6** on the week removed axis, read **With one week removed** as 0.0665 and **Full period** as 0.0591.
#
# If the sign changes, one week can reverse the decision. If it stays positive, the result survives this particular challenge. Neither result guarantees future performance. Six overlapping recalculations reuse most observations, so do not treat them as six fresh experiments.
# ### Check the calculation
#
# Inspect the last two rows. These are selected by position. Check how the source table was ordered before treating them as the latest observations.

# %%
display(view.tail(2).round(3))

# **Check yourself.** What would make a stronger replication?
#
# **Reasoning.** Freeze the procedure, collect another programme cycle at a comparable venue and agree on a minimum operational improvement before viewing results.
# ## 24 · Worked lab · Neural networks
# Work from this independent setup. The examples reconstruct their data or load a teaching dataset inside the notebook. Earlier experiments may have used different sample sizes or operating costs. Keep the case boundaries visible in your notes.
# ### Can you fool the digit reader?
#
# **M13 · Machine learning · 75 min**
# A parcel sorter must read handwritten digits. A wrong digit can send a parcel to the wrong depot. Which predictions should go to a human?
#
# **You need** arrays, train/test splits and classification accuracy. Trace an image through a network, compare it with a linear model and design a review rule. The benchmark contains individual digits. Real addresses would require additional steps.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M13.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m13)
# ### What is inside a digit reader?
#
# When you see a four, you might look for a vertical stroke and a crossbar. We could try to describe every acceptable version of a four with rules. Instead we show a model labelled images and let it adjust a large collection of numbers until useful combinations of pixels help it predict the labels. This is supervised learning.
#
# ### From a pixel to a neuron
#
# Each pixel is an input. A **weight** tells a particular neuron how much an input contributes to its score. A positive weight raises the score as that pixel gets darker. A negative weight lowers it. A small weight has little effect for this neuron. The same pixel can have different weights in other neurons.
#
# A **bias** is an adjustable starting value added once, even if every input is zero. It moves the point at which the neuron becomes active. This is a model parameter, distinct from social bias or statistical bias. With a positive weight and a sufficiently negative bias, a faint stroke may do nothing while a strong stroke activates the unit.
#
# Consider a tiny detector with two input intensities, 0.8 and 0.2. Give the inputs weights 1.5 and −1 and add bias −0.4. The weighted sum is 0.8 × 1.5 + 0.2 × (−1) − 0.4 = 0.6. Swap the intensities and the sum becomes −0.9. The same total ink produces a different response because its position changed.
#
# ### Why an activation function is needed
#
# An activation converts the weighted sum z into the value passed to the next layer. Suppose one layer computes 2x + 1 and the next simply multiplies by three and adds four. Together they compute 6x + 7, another straight line. Repeating this without a nonlinear step adds parameters without creating a richer shape. A bend or gate between layers lets the model combine simple responses into more flexible patterns.
#
# | Function | What it returns | Where it helps | Limitation |
# |---|---|---|---|
# | ReLU | Larger of zero and z | Hidden layers with simple on/off behaviour | A unit that stays negative receives zero local gradient |
# | Sigmoid | A value between 0 and 1 | One binary output, such as damaged versus intact | Very large magnitudes produce tiny changes |
# | Tanh | A value between −1 and 1 | Hidden responses where both signs matter | Also flattens at the ends |
# | Softmax | A vector of positive shares summing to one | One of ten mutually exclusive digits | The largest share can still be wrong |
#
# A ReLU passes 0.6 and blocks −0.9 in our detector. A sigmoid would pass about 0.646 and 0.289. Softmax compares several final scores at once. If two scores are identical and the other classes are absent, they each receive half the mass. Adding a constant to all final scores leaves the shares unchanged.
# ### Trace the structure of our network
#
# The input is an 8 × 8 image flattened to 64 values. A **dense** layer connects every input to every hidden unit. Each of our 32 hidden units receives 64 weights plus a bias. The ten output units each receive 32 weights plus a bias. The architecture therefore has 64 × 32 + 32 = 2,080 parameters in the first layer and 32 × 10 + 10 = 330 in the second. That is 2,410 numbers adjusted during training.
#
# The 32 responses are called hidden because the dataset does not supply a correct label for any of them. One might be sensitive to a stroke, but it is unsafe to assume every unit has a simple visual meaning. The ten final raw scores are called logits. Softmax converts these to the reported class scores. The largest score determines the predicted digit. This entire calculation is the **forward pass**.
#
# ### What tells the network it made a mistake?
#
# Suppose the true digit is four. Predicting probability 0.8 for four gives a cross-entropy loss of −log(0.8), about 0.223. Giving four just 0.01 gives a much larger loss of 4.605. Two models can both choose the wrong digit and yet differ substantially in loss. The loss supplies a learning signal even between predictions whose winning class does not change.
# ### Backpropagation without a calculus course
#
# Imagine adjusting one dial and asking how strongly the final loss changes. That sensitivity is a **gradient**. A positive gradient means a small increase in that parameter raises the loss near the current setting. Gradient descent nudges the parameter in the opposite direction. The learning rate controls the size of a nudge.
#
# Backpropagation computes the sensitivities efficiently, starting at the output and working backwards. It reuses the forward pass instead of trying thousands of separate experiments. The optimiser then decides how to update parameters. The two jobs are separate.
#
# 1. **Start at the prediction.** For softmax and cross-entropy, subtract the target vector from the probability vector. If the true four gets 0.30, its score signal is 0.30 − 1 = −0.70. A wrong nine at 0.60 gets +0.60.
# 2. **Connect the error to the output weights.** A hidden unit active at 0.5 contributed half as much per unit of weight as one active at 1. Its weight leading to four receives gradient 0.5 × (−0.70) = −0.35 for this example.
# 3. **Pass responsibility backwards.** For each hidden unit, weight the signals from all ten outputs by their connecting weights and add them. Multiply by the local activation slope. An active ReLU passes this sensitivity through. A negative ReLU blocks it.
# 4. **Reach the input weights.** Multiply the hidden signal by each input value. A blank pixel gives zero weight gradient for that particular example. The bias has an effective input of one, so it can still move.
#
# A **batch** groups examples before an update. An **epoch** completes one pass over the training set. Starting weights differ across units so they can learn different responses. Our library uses Adam by default, which adapts step sizes using recent gradients and their squared values. The hand calculation later uses ordinary gradient descent so you can verify every number.
#
# ### When should learning stop?
#
# Watch training loss and validation performance separately. Falling training loss with worsening validation performance warns of overfitting. Fewer hidden units, regularisation, early stopping or realistic additional examples may help. Choose these changes on development data. Reserve the test batch for the chosen procedure.
#
# **Operational check.** Softmax will assign a winning digit even to a scribble. A reviewer threshold can catch uncertainty but cannot catch every confident error. The camera experiment below tests this weakness directly. The advanced clothing lab changes the architecture so a small detector can be reused at many positions.
#
# [Further reading on multilayer perceptrons](https://scikit-learn.org/stable/modules/neural_networks_supervised.html)
# ### 01 / Human versus machine
#
# Vote before running the reveal. Record the six digits and circle the one you trust least. These examples come from validation data. The test set stays sealed until the review policy is fixed.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

digits = load_digits()
X = digits.data / 16
y = digits.target
train, test, yt, ytest = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
train, val, yt, yv = train_test_split(train, yt, test_size=.25, stratify=yt, random_state=42)
print("Train, validation, test", len(train), len(val), len(test))
def gallery(images, titles):
    fig, axes = plt.subplots(1, len(images), figsize=(10, 2.2))
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image.reshape(8,8), cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
gallery(val[:6], list("ABCDEF"))

# ### 02 / What the network receives
#
# The scikit-learn digits collection provides 64 intensity values from 0 to 16. Dividing by 16 gives inputs between 0 and 1. Reshaping changes their arrangement for display while preserving the values. Stratification keeps similar digit proportions in each split.

# %%
print("Answer key", yv[:6])
print("Image A in original units")
print((val[0].reshape(8,8)*16).astype(int))

# Pick the largest entry in a row and locate the corresponding dark square. A model receives these numbers without the name of the digit.
#
# ### 03 / Give the network a rival
#
# Logistic regression learns a weighted score per class. Our network first learns 32 hidden responses. Each hidden unit adds up its 64 weighted inputs and a bias. ReLU replaces negative totals with zero. A second layer combines those responses into ten scores.
#
# During training the network adjusts weights to reduce log loss. Confident wrong predictions incur a large loss. An epoch is one pass through the training examples.

# %%
linear = LogisticRegression(max_iter=1000)
net = MLPClassifier(hidden_layer_sizes=(32,), activation="relu", max_iter=600,
                    learning_rate_init=.005, random_state=7)
with threadpool_limits(limits=1):
    linear.fit(train, yt)
    net.fit(train, yt)
for name, model in [("Linear", linear), ("Network", net)]:
    print(name, "validation accuracy", f"{model.score(val, yv):.1%}")
plt.figure(figsize=(8, 3))
plt.plot(np.arange(1,len(net.loss_curve_)+1), net.loss_curve_, color="#39499B", lw=2.5)
plt.xlabel("Epoch")
plt.ylabel("Training loss")
plt.title("How quickly does training loss flatten?")
plt.tight_layout()
plt.show()

# ### Compare the responses on the same input
#
# The vertical line at zero is where a ReLU changes behaviour. Check how much each function changes between scores of four and five. A nearly flat curve sends a small sensitivity back to earlier layers.

# %%
z_grid = np.linspace(-5,5,250)
fig,axes = plt.subplots(1,3,figsize=(10,3.3))
for ax,title,response in zip(axes,["ReLU","Sigmoid","Tanh"],
    [np.maximum(0,z_grid),1/(1+np.exp(-z_grid)),np.tanh(z_grid)]):
    ax.axvline(0,color="grey",ls=":")
    ax.axhline(0,color="grey",ls=":")
    ax.plot(z_grid,response,color="#39499b",lw=3)
    ax.set(xlabel="Weighted sum",title=title)
axes[0].set_ylabel("Activation")
plt.tight_layout()
plt.show()
print("Learned connections", [a.shape for a in net.coefs_])
print("Parameters", sum(a.size for a in net.coefs_ + net.intercepts_))

# ### Do one complete learning step
#
# Temporarily shrink the task to “is this a four?” Use one positive training example with two pixels, one ReLU hidden unit and one sigmoid output. The neuron from the earlier example produces 0.6. Give the output a weight of 0.5 and a bias of −0.1. Its score is 0.2 and its probability is about 0.55. We would like it to move up for this positive example.
#
# The output gradient is about −0.45. The signal passed to the hidden unit is −0.45 × 0.5 = −0.225 because its ReLU is active. The gradient for the first pixel weight is about −0.225 × 0.8 = −0.18. With learning rate 0.1 the new weight is 1.5 − 0.1 × (−0.18) = 1.518. Compute every gradient with the **old** weights before moving any of them.

# %%
pixels = np.array([.8,.2])
params = np.array([1.5,-1.,-.4,.5,-.1])
def forward(theta):
    z = pixels @ theta[:2] + theta[2]
    h = max(0.,z)
    p = 1/(1+np.exp(-(theta[3]*h+theta[4])))
    return z,h,p,-np.log(p)

z,h,p,loss = forward(params)
out_signal = p-1
hidden_signal = out_signal*params[3]*(z>0)
grad = np.r_[pixels*hidden_signal, hidden_signal, h*out_signal, out_signal]
new_params = params-.1*grad
print(pd.DataFrame({"old":params,"gradient":grad,"new":new_params},
                   index=["pixel 1","pixel 2","hidden bias","output weight","output bias"]).round(4))
print("Probability and loss before",np.round(forward(params)[2:],4))
print("Probability and loss after ",np.round(forward(new_params)[2:],4))

# ### Check backpropagation independently
#
# A gradient is the change in loss per small change in a parameter. Nudge only the first weight up and down, measure the loss difference and divide by the distance between those two settings. This numerical estimate is slow for thousands of weights but makes a good audit.

# %%
step = np.array([.00001,0,0,0,0])
numerical = (forward(params+step)[3]-forward(params-step)[3])/(2*step[0])
print("Numerical check",round(numerical,6),"Backward pass",round(grad[0],6))
assert np.isclose(numerical,grad[0])
assert forward(new_params)[3] < loss

# The decrease shows improvement on one example. It tells us nothing yet about other people's handwriting. Change the hidden bias to −2 and rerun the two cells. Check which gradients become zero. The output bias can still change even when the hidden detector is inactive. Restore the original settings before continuing.
# Both models score 97.2% here. Compare the two percentages before choosing a model. A falling training curve alone cannot prove that a new handwriting style will be recognised. We study the network even if the simpler rival is competitive.
#
# ### 04 / Rebuild a prediction
#
# Python's `@` multiplies each input by its weight and sums across inputs. Softmax exponentiates the final scores and divides by their sum. Subtracting the maximum first keeps numbers manageable without changing their relative probabilities.

# %%
def trace(x):
    hidden = np.maximum(0, x @ net.coefs_[0] + net.intercepts_[0])
    scores = hidden @ net.coefs_[1] + net.intercepts_[1]
    weights = np.exp(scores - scores.max())
    return hidden, weights / weights.sum()

hidden, probs = trace(val[0])
assert np.allclose(probs, net.predict_proba(val[:1])[0])
print("Active units", (hidden > 0).sum(), "of", len(hidden))
print("Winning digit", probs.argmax(), "Score", f"{probs.max():.2%}")
fig, axes = plt.subplots(1,3,figsize=(11,3))
axes[0].imshow(val[0].reshape(8,8), cmap="Blues")
axes[0].set_title("64 inputs")
axes[1].bar(range(32),hidden,color="#006B62")
axes[1].set_title("32 hidden responses")
axes[2].bar(range(10),probs,color="#D55E00")
axes[2].set(xticks=range(10),ylim=(0,1),title="10 class scores")
plt.tight_layout()
plt.show()

# ### 05 / A one-pixel challenge
#
# **Predict** · How much accuracy would be lost if the camera moved one pixel? Shift the entire validation batch to the right. Zero padding keeps pixels from wrapping around. The last column is cropped, so the test combines displacement with some information loss.

# %%
def shift(batch, steps=1):
    images = batch.reshape(-1,8,8)
    padded = np.pad(images, ((0,0),(0,0),(steps,0)))
    return padded[:,:,:8].reshape(-1,64)

moved = shift(val)
before = net.predict(val)
after = net.predict(moved)
changed = np.flatnonzero((before==yv) & (after!=yv))
print("Correct before", (before==yv).sum(), "After", (after==yv).sum(), "Out of", len(val))
print("Previously correct, now wrong", len(changed))
examples = changed[:3]
gallery([a[i] for i in examples for a in (val,moved)],
        [f"Read {p[i]}" for i in examples for p in (before,after)])

# Correct readings fall from 350 to 184. Of 171 newly wrong readings, five are offset by previously wrong readings becoming correct. A shift can move ink away from the positions that received high weights. Inspect whether a person can still read each pair. The change across the full batch matters more than one striking failure.
#
# ### 06 / When should a person intervene?
#
# Review a digit if its highest score is below a threshold. The review rate uses all images as its denominator. The accepted error rate uses only automatically accepted images. A high score is no guarantee of correctness.

# %%
def audit(batch, truth, threshold):
    p = net.predict_proba(batch)
    auto = p.max(axis=1) >= threshold
    wrong = (p.argmax(axis=1) != truth) & auto
    return [threshold, len(batch)-auto.sum(), int(wrong.sum()),
            round(100*wrong.sum()/max(1, auto.sum()), 2) if auto.any() else np.nan]

columns = ["threshold","review_n","missed_n","accepted_error_pct"]
print(pd.DataFrame([audit(val,yv,t) for t in [0,.8,.9,.95,.99]], columns=columns))

# **Decide** · Your reviewer can handle 36 out of 360 images. Select a threshold on validation data before continuing. Our worked policy uses 0.90. If the queue exceeds capacity, escalate the overflow instead of silently accepting it.
#
# ### 07 / Open the sealed batch once

# %%
threshold = .90
print(pd.DataFrame([audit(test,ytest,threshold)], columns=columns))
cm = confusion_matrix(ytest, net.predict(test))
fig, ax = plt.subplots(figsize=(6,5))
ax.imshow(cm, cmap="Blues")
for i,j in zip(*np.nonzero(cm)):
    ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
ax.set(xticks=range(10),yticks=range(10),xlabel="Predicted digit",ylabel="Actual digit",
       title="All test images before human review · counts")
plt.tight_layout()
plt.show()

# At 0.90 we send 31 of 360 for review and miss two errors among the 329 accepted images. Each diagonal cell is a correct prediction. Read across a row to find what a digit was mistaken for. Blank cells are zeros. The policy table above excludes reviewed cases from automatic errors. Keep the test result as your final estimate for similar images.
#
# ### 08 / Beat the sorter
#
# **Pairs · 15 min.** Draw a digit in the student reader or change a copy of a validation image below. Keep the intended label secret. A partner must recognise the digit before you reveal the prediction. Change just one region and repeat.

# %%
drawing = val[0].reshape(8,8).copy()
drawing[:3, :4] = 0
gallery([val[0],drawing], ["Original", "Masked"])
print("After masking", trace(drawing.ravel())[1].round(3))

# **Submit** your pair of images, intended class, partner's guess, network scores and one explanation. Propose a fix such as including shifted examples during training and a fair validation comparison. Use the practice file for a batch experiment.
#
# **Exit** · Why might a confident mistake slip past a score threshold? Would the same policy work after the camera moves?
#
# Data credit · UCI Optical Recognition of Handwritten Digits, E. Alpaydin and C. Kaynak, via scikit-learn. [Dataset record](https://doi.org/10.24432/C50P49).
# ### Method notes
#
# **`LogisticRegression`**  The word regression refers to fitting the underlying score. The estimator produces class probabilities and class decisions. Its default regularisation discourages very large coefficients. C controls the inverse strength of that penalty. max_iter is a limit for the numerical solver. Increasing it can help convergence but does not add new evidence.
#
# **`linspace`**  The third argument counts samples. With both ends included, n samples make n−1 intervals. Use endpoint=False when adjoining grids must share a boundary without sampling that point twice.
#
# **`isclose`**  A tolerance comparison allows small representation differences. For measurements close to zero choose an absolute tolerance in the correct unit. For values of very different scales a relative tolerance can be more meaningful.
#
# **`allclose`**  A tolerance-based comparison is suitable after floating-point operations. Set absolute and relative tolerances according to the smallest difference that matters. Also compare shapes when broadcasting could hide a missing dimension.
#
# **`shift`**  A positive displacement places earlier observations beside later rows. Sort chronologically first. For several independent entities, shift within each entity to avoid using the last record of a different person or branch.
#
# **`predict`**  A prediction requires the fields used in training, in the same units and order. The returned sequence follows the incoming row order. Attach a stable identifier before sorting anything. For regression the output is usually a number in target units. For classification it is a label drawn from the classes observed during fitting.
#
# **`confusion_matrix`**  Rows describe observed classes and columns describe predictions. Explicit label order keeps the table stable even when a sample lacks a class. With zero followed by one, reading across both rows yields true negatives, false positives, false negatives and true positives.
#
# **`ravel`**  A flattened array can be a view. The default traversal reads across the last axis first. Keep the original shape and traversal convention with saved features so a future reader can reconstruct the image.
# ### Try a new drawing
#
# [Draw directly in the browser and inspect all ten scores](https://businessanalyticslab.github.io/mlpa/#M13/lab). Clear the canvas, draw one loop and change a single cell. Explain which digit gained probability and whether the automatic release decision changed.
# ## 25 · Compare methods · Text classification and TF-IDF
# Can a text model also be confident about a message it barely recognises?
#
# Use this companion case from M12 to compare assumptions. Identify one idea that transfers to the opening decision and one that would give a misleading answer. The exercise uses its own sample and operating assumptions.
# ### How a model reads a guest review
#
# A manager cares whether an employee should follow up. That differs from asking whether the guest sounded happy. A guest can praise the staff and still report a broken lock. Write the label definition before collecting examples. Give two reviewers the same ambiguous messages and investigate disagreements. Even a very powerful classifier cannot reliably learn an inconsistently defined request.
#
# ### From words to coordinates
#
# A document is one review. The corpus is the collection. Tokenisation splits text into units such as words. A vocabulary gives each recognised token a column. A bag of words stores counts and discards order. Imagine columns clean, room and dirty. “clean room” becomes (1,1,0). “dirty room” becomes (0,1,1). The shared column helps establish topic but cannot distinguish the two labels.
#
# Most rows contain zeros because a short comment uses very few words from the full vocabulary. Sparse storage remembers only the nonzero entries and their positions. This is why a linear classifier can work with thousands of possible word features even on a modest laptop.
#
# ### Weighting and classification solve different problems
#
# TF-IDF boosts terms that recur within a document but occur in relatively few documents. In the training set, clean occurs in one of 20 reviews and room in two. Before normalisation their weights in “clean room” are about 3.35 and 2.95. Divide by the length of that two-number vector, about 4.46, to get approximately 0.75 and 0.66. Normalisation reduces the advantage a long comment might get simply from containing more words.
#
# Logistic regression then learns one signed coefficient per token. The score adds the intercept and the products of the document weights and the learned coefficients. A rare guest name might receive a high TF-IDF value without being useful for follow-up. Remove personal details before modelling.
#
# ### What gets lost?
#
# “Not clean” and “clean” can look identical if the first word never appeared in the training vocabulary. Removing common words carelessly can also erase negation. A bigram preserves two neighbouring words as one feature. This can separate “not clean” from “very clean”, but requires examples and creates more columns. Contextual models can represent word meaning in a sentence, yet still require independent checks on local languages, sarcasm and mixed opinions.
#
# **Manager’s test.** If a guest writes only unfamiliar words, a linear model sees a zero vector and falls back to its intercept. Route such cases to review. Track false negatives separately for serious service failures. Six hand-picked probes demonstrate failure modes. They cannot justify an accuracy claim about all hotel reviews.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
praise = ["clean room","great service","friendly staff","very quiet","food arrived hot",
          "helpful desk","fresh towels","loved the pool","perfect stay","quick check in"]
issues = ["dirty room","slow service","rude staff","very noisy","food arrived cold",
          "unhelpful desk","missing towels","pool closed","bad stay","long check in"]
probe = ["not clean","not very quiet","great lobby but dirty room",
         "staff were not rude","pool closed again","loved the friendly staff"]
df = pd.DataFrame({"text":praise+issues+probe,"complaint":[0]*10+[1]*10+[1,1,1,0,1,0]})
print(df.head().to_string(index=False))

# ### 01 / Define the label
# We want follow-up requests, even when part of a comment is positive. The first twenty hand-labelled comments teach a toy classifier. Six deliberately difficult probes test its behaviour. They cannot estimate production accuracy.

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
train, probe = df.iloc[:20], df.iloc[20:].copy()
print(probe)

# ### Inspect a tiny vocabulary
#
# |Term|Documents containing term out of 20|Smoothed IDF|
# |---|---|---|
# |room|2|2.95|
# |clean|1|3.35|
# |not|0|Excluded|
#
# These are the raw inverse-frequency factors before row normalisation. Inspect the signs of the fitted coefficients separately. A high IDF indicates rarity, not sentiment.
# ### 02 / Turn words into features
# Term frequency counts occurrences. Inverse document frequency reduces the weight of terms found in many documents. The default smoothed IDF is 1 + log((1 + documents)/(1 + documents containing the word)). Rows are then normalised. Fit the vocabulary on training text alone.

# %%
model = make_pipeline(TfidfVectorizer(),LogisticRegression())
model.fit(train.text,train.complaint)
words = model[0].get_feature_names_out()
weights = pd.Series(model[1].coef_[0],index=words).sort_values()
print("Is not in vocabulary?", "not" in words)
pd.concat([weights.head(5),weights.tail(5)]).plot.barh(color="#39499B")
plt.xlabel("Coefficient towards complaint")
plt.title("Signals learned from twenty messages")
plt.tight_layout()
plt.show()

# A word with a positive coefficient pushes the score towards complaint. A coefficient near zero may indicate that both categories use the same word.
# ### 03 / Read every error

# %%
probe["risk"] = model.predict_proba(probe.text)[:,1]
probe["predicted"] = model.predict(probe.text)
print(probe.round(3).to_string(index=False))
print("Identical vectors", (model[0].transform(["clean"])!=model[0].transform(["not clean"])).nnz==0)

# The training examples never contain “not”. A clean room and a room that is not clean have identical vectors. Bigrams such as “not clean” can capture context only when examples of those phrases appear during fitting. Route uncertain messages for human review and exclude personal identifiers before collecting new training material.
# ### In class · 15 minutes
# Write eight new training messages in matched positive and negative pairs. Keep six fresh probes separate. Compare unigrams and bigrams. Present one error involving negation and one involving mixed sentiment.
#
# **Exit question** · Why does the model miss “not clean”? Choose between “The vocabulary excludes not” and “TF-IDF always reverses negation”. Defend your answer before checking the interactive reader.
# ### Method notes
#
# **`sort_values`**  Supply the ordering columns in priority order, with a direction for each. Choose a deterministic tie-breaker when selecting a top group. Retain original identifiers while rearranging rows for display.
#
# **`concat`**  Concatenation aligns the other axis by its labels. Check column names and types before stacking rows. A source identifier can distinguish original offsets after the combined table receives a new index.
#
# **`transform`**  Read this as applying a stored rule. A scaler returns rescaled measurements. A text vectorizer returns known-token columns. For a fitted K-means object the columns are distances to the learned centres. Consult the transformation being used before interpreting a number as an original business measurement.
# ## 26 · Independent management brief
# Draw the same digit six times. Mask a stroke in half of them. Record top prediction, probability and whether a second reader agrees before revealing the correct answer.
#
# ### Prepare a two-minute recommendation
#
# Give your audience the decision in the first sentence. Show one figure with a labelled unit, the alternative it beats and the number of observations behind the comparison. State the price of the most important mistake. If that price is an assumption, show where a different price would reverse your recommendation.
#
# Ask a colleague to reproduce one value without opening your output. Reconcile the input file, order of operations and interpretation of the result. Keep a record of disagreements. Close with the name of the person who can pause the decision and the observation that would justify doing so.
#
# |Assessment|What earns credit|Marks|
# |---|---|---:|
# |Business judgement|A feasible action, an alternative and a measurable outcome|5|
# |Model understanding|Walk one case through the method and explain an assumption|5|
# |Visual evidence|Accurate units, honest comparison and a clearly labelled uncertainty|5|
# |Independent check|Reproducible calculation, stress test and limitation|5|
# ### Worked solution
#
# Keep the original image beside the alteration and randomise presentation order for the human. Separate low-confidence mistakes from high-confidence releases. Six examples can expose a failure mode. A representative new set is needed to estimate its frequency.
#
# **Return to your first call.** The model learns weighted evidence from labelled scans. A strong output can still reflect an unfamiliar or damaged input. Explain whether your recommendation changed and name the specific result that influenced it.
# ## 27 · Method index
# |Method|First note|
# |---|---|
# |`agg`|Section 04|
# |`allclose`|Section 24|
# |`append`|Section 09|
# |`arange`|Section 04|
# |`argmax`|Section 12|
# |`argsort`|Section 12|
# |`array`|Section 08|
# |`astype`|Section 22|
# |`between`|Section 17|
# |`concat`|Section 25|
# |`confusion_matrix`|Section 24|
# |`fit`|Section 19|
# |`get_dummies`|Section 17|
# |`groupby`|Section 17|
# |`idxmax`|Section 05|
# |`idxmin`|Section 09|
# |`isclose`|Section 24|
# |`linspace`|Section 24|
# |`LogisticRegression`|Section 24|
# |`make_pipeline`|Section 19|
# |`map`|Section 08|
# |`mean`|Section 07|
# |`MLPClassifier`|Section 11|
# |`partial_fit`|Section 11|
# |`predict`|Section 24|
# |`predict_proba`|Section 12|
# |`ravel`|Section 24|
# |`reshape`|Section 03|
# |`score`|Section 11|
# |`shift`|Section 24|
# |`sort_values`|Section 25|
# |`StandardScaler`|Section 19|
# |`train_test_split`|Section 11|
# |`transform`|Section 25|
# |`value_counts`|Section 21|
# |`where`|Section 12|
