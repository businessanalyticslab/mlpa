# https://businessanalyticslab.github.io/mlpa/#M13/lesson
# https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/M13/lesson.ipynb
# %%
# # Can you fool the digit reader?
# 
# **M13 · Machine learning · 75 min**  
# A parcel sorter must read handwritten digits. A wrong digit can send a parcel to the wrong depot. Which predictions should go to a human?
# 
# **You need** arrays, train/test splits and classification accuracy. Trace an image through a network, compare it with a linear model and design a review rule. The benchmark contains individual digits. Real addresses would require additional steps.
# 
# ## 01 / Human versus machine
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

# %%
# ## 02 / What the network receives
# 
# The scikit-learn digits collection provides 64 intensity values from 0 to 16. Dividing by 16 gives inputs between 0 and 1. Reshaping changes their arrangement for display while preserving the values. Stratification keeps similar digit proportions in each split.

# %%
print("Answer key", yv[:6])
print("Image A in original units")
print((val[0].reshape(8,8)*16).astype(int))

# %%
# Pick the largest entry in a row and locate the corresponding dark square. A model receives these numbers without the name of the digit.
# 
# ## 03 / Give the network a rival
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

# %%
# Both models score 97.2% here. Compare the two percentages before choosing a model. A falling training curve alone cannot prove that a new handwriting style will be recognised. We study the network even if the simpler rival is competitive.
# 
# ## 04 / Rebuild a prediction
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

# %%
# ## 05 / A one-pixel challenge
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

# %%
# Correct readings fall from 350 to 184. Of 171 newly wrong readings, five are offset by previously wrong readings becoming correct. A shift can move ink away from the positions that received high weights. Inspect whether a person can still read each pair. The change across the full batch matters more than one striking failure.
# 
# ## 06 / When should a person intervene?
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

# %%
# **Decide** · Your reviewer can handle 36 out of 360 images. Select a threshold on validation data before continuing. Our worked policy uses 0.90. If the queue exceeds capacity, escalate the overflow instead of silently accepting it.
# 
# ## 07 / Open the sealed batch once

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

# %%
# At 0.90 we send 31 of 360 for review and miss two errors among the 329 accepted images. Each diagonal cell is a correct prediction. Read across a row to find what a digit was mistaken for. Blank cells are zeros. The policy table above excludes reviewed cases from automatic errors. Keep the test result as your final estimate for similar images.
# 
# ## 08 / Beat the sorter
# 
# **Pairs · 15 min.** Draw a digit in the student reader or change a copy of a validation image below. Keep the intended label secret. A partner must recognise the digit before you reveal the prediction. Change just one region and repeat.

# %%
drawing = val[0].reshape(8,8).copy()
drawing[:3, :4] = 0
gallery([val[0],drawing], ["Original", "Masked"])
print("After masking", trace(drawing.ravel())[1].round(3))

# %%
# **Submit** your pair of images, intended class, partner's guess, network scores and one explanation. Propose a fix such as including shifted examples during training and a fair validation comparison. Use the practice file for a batch experiment.
# 
# **Exit** · Why might a confident mistake slip past a score threshold? Would the same policy work after the camera moves?
# 
# Data credit · UCI Optical Recognition of Handwritten Digits, E. Alpaydin and C. Kaynak, via scikit-learn. [Dataset record](https://doi.org/10.24432/C50P49).

