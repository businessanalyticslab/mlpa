# %%
# [Interactive lab](https://businessanalyticslab.github.io/mlpa/#M13/lesson) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m13-neural-networks-and-vision/lesson.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-2-machine-learning/m13-neural-networks-and-vision/lesson.py) · [Course index](https://businessanalyticslab.github.io/mlpa/)
#
# **Running this notebook** · In Colab, save a copy in Drive and run from the top. GitHub shows saved results. Follow the interactive lab link to experiment without Python.

# %%
# # Can you fool the digit reader?
#
# **M13 · Machine learning · 75 min**
# A parcel sorter must read handwritten digits. A wrong digit can send a parcel to the wrong depot. Which predictions should go to a human?
#
# **You need** arrays, train/test splits and classification accuracy. Trace an image through a network, compare it with a linear model and design a review rule. The benchmark contains individual digits. Real addresses would require additional steps.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/M13.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#m13)

# %%
# ## What is inside a digit reader?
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

# %%
# ## Trace the structure of our network
#
# The input is an 8 × 8 image flattened to 64 values. A **dense** layer connects every input to every hidden unit. Each of our 32 hidden units receives 64 weights plus a bias. The ten output units each receive 32 weights plus a bias. The architecture therefore has 64 × 32 + 32 = 2,080 parameters in the first layer and 32 × 10 + 10 = 330 in the second. That is 2,410 numbers adjusted during training.
#
# The 32 responses are called hidden because the dataset does not supply a correct label for any of them. One might be sensitive to a stroke, but it is unsafe to assume every unit has a simple visual meaning. The ten final raw scores are called logits. Softmax converts these to the reported class scores. The largest score determines the predicted digit. This entire calculation is the **forward pass**.
#
# ### What tells the network it made a mistake?
#
# Suppose the true digit is four. Predicting probability 0.8 for four gives a cross-entropy loss of −log(0.8), about 0.223. Giving four just 0.01 gives a much larger loss of 4.605. Two models can both choose the wrong digit and yet differ substantially in loss. The loss supplies a learning signal even between predictions whose winning class does not change.

# %%
# ## Backpropagation without a calculus course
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

# %%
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

# %%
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

# %%
# ### Check backpropagation independently
#
# A gradient is the change in loss per small change in a parameter. Nudge only the first weight up and down, measure the loss difference and divide by the distance between those two settings. This numerical estimate is slow for thousands of weights but makes a good audit.

# %%
step = np.array([.00001,0,0,0,0])
numerical = (forward(params+step)[3]-forward(params-step)[3])/(2*step[0])
print("Numerical check",round(numerical,6),"Backward pass",round(grad[0],6))
assert np.isclose(numerical,grad[0])
assert forward(new_params)[3] < loss

# %%
# The decrease shows improvement on one example. It tells us nothing yet about other people's handwriting. Change the hidden bias to −2 and rerun the two cells. Check which gradients become zero. The output bias can still change even when the hidden detector is inactive. Restore the original settings before continuing.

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

# %%
# ## Live experiment
# Run this optional display cell after the lesson. If your viewer blocks embedded controls, use the [browser experiment](https://businessanalyticslab.github.io/mlpa/#M13/lesson).

# %%
# [Start practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m13-neural-networks-and-vision/practice.ipynb) · [Return to the case](https://businessanalyticslab.github.io/mlpa/#M13)

# %%
# ## Take this further
# [Can a scanner recognise a shifted shirt?](https://businessanalyticslab.github.io/mlpa/#X03) · Replace a position-specific digit reader with a small convolutional classifier. A warehouse wants to separate T-shirts and trousers in a controlled scanner. Use the gradient exercise in M13 first.
