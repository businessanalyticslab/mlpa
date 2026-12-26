# Python cell script · M13 · Neural networks
# https://businessanalyticslab.github.io/mlpa/guides/M13.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/M13.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m13-neural-networks-and-vision/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m13-neural-networks-and-vision/practice.ipynb)
#
# **Running this notebook** · In Colab, save a copy in Drive and run from the top. GitHub shows saved results. Follow the interactive lab link to experiment without Python.
# # Practice · The camera slips
#
# **20 min · Pairs**. Run the setup. Leave the final test set untouched. Your review queue can take 36 images per batch of 360.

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

# ## 1 / Move the camera vertically
#
# Predict which model will suffer more. Evaluate both on a downward shift of one pixel. Discuss the cropped bottom edge.

# %%
frames = val.reshape(-1,8,8)
down = np.pad(frames, ((0,0),(1,0),(0,0)))[:,:8,:].reshape(-1,64)
gallery(down[:6], list("ABCDEF"))
# TODO compare model.score(val, yv) and model.score(down, yv) for both models

# ## 2 / Stress the review rule
#
# Count confident errors and requests for review at thresholds 0.80, 0.90 and 0.95. Compare against capacity.

# %%
p = net.predict_proba(down)
wrong = p.argmax(axis=1) != yv
# TODO create a mask for review using p.max(axis=1) < threshold
# Count mistakes that escape review with (wrong & ~review).sum()

# **Hand in** a table of three policies, an example of a failure and a proposed fallback. Score out of 5 for fair comparison (1), correct counts (2), capacity decision (1) and a proposed experiment (1).
# [Review the lesson in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m13-neural-networks-and-vision/lesson.ipynb) · [Return to the case](https://businessanalyticslab.github.io/mlpa/#M13)
# ## Extension · Audit a hidden unit
# Select the first validation image. Compute the first hidden score from the weights and bias. Pick the pixel with the largest absolute contribution, zero it and compare the original and new winning class. Explain why a large effect on one unit may leave the prediction unchanged.

# %%
first = net.coefs_[0][:,0]
contributions = val[0]*first
print("Hidden score",contributions.sum()+net.intercepts_[0][0])
# Which pixel changes this score most? Evaluate a copy of the image.
