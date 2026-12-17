# %%
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Experiment](https://businessanalyticslab.github.io/mlpa/#X03) · [Open in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x03-convolutional-image-classifier/lesson.ipynb) · [Spyder](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/advanced/x03-convolutional-image-classifier/lesson.py)
#
# # Can a scanner recognise a shifted shirt?
#
# **X03 · Convolutional neural networks**
#
# Replace a position-specific digit reader with a small convolutional classifier. A warehouse wants to separate T-shirts and trousers in a controlled scanner. Use the gradient exercise in M13 first.
#
# Run the setup below to create the self-contained simulated sample. No account or API key is needed for the data.
#
# [Watch the narrated case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/X03.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#x03)

# %%
import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
rng = np.random.default_rng(32)
def garment(label, dx=0, dy=0):
    a = np.zeros((16,16))
    if label==0:
        a[3:6,2:14] = 1
        a[3:13,5:11] = 1
        a[3:5,7:9] = 0
    else:
        a[3:7,4:12] = 1
        a[7:14,4:7] = a[7:14,9:12] = 1
    return np.clip(np.roll(a,(dy,dx),axis=(0,1))+rng.normal(0,.09,a.shape),0,1)
labels = np.tile([0,1],80)
images = np.array([garment(t,*rng.integers(-1,2,2)) for t in labels])
test_y = np.tile([0,1],25)
test_x = np.array([garment(t,2,0) for t in test_y])
print(images.shape,test_x.shape)

# %%
# ## 01 / Learn a local pattern
#
# These are noisy geometric silhouettes, not photographs. We deliberately control position so we can ask a narrow question about transfer. A real sorter would also face different sizes, fabric, folds, lighting and other garments. Our labels are zero for a shirt and one for trousers.
#
# A 3 × 3 **kernel** is a grid of nine adjustable weights. Multiply a patch by the kernel entry by entry, sum and add a bias. Move one pixel and reuse the same weights. Stride is the distance moved each time. Without padding there are 14 valid starting positions along a 16-pixel side. One kernel produces a 14 × 14 feature map. A bank of four produces four maps.

# %%
patches = sliding_window_view(images,(3,3),axis=(1,2))
edge = np.array([[-1,0,1]]*3)
response = patches[0]
response = (response*edge).sum(axis=(-2,-1))
fig,axes = plt.subplots(1,3,figsize=(9,3))
for ax,item,name in zip(axes,[images[0],images[1],response],["Shirt","Trousers","One edge detector"]):
    ax.imshow(item,cmap="Blues")
    ax.set_title(name)
    ax.axis("off")
plt.show()

# %%
# ## 02 / Make the detector trainable
#
# The hand-built edge example used no learned weights. For the classifier, start four kernels at small random values. ReLU turns negative responses off. Split each map into four 7 × 7 quadrants and average each quadrant. This pooling preserves coarse location but forgets exact coordinates within each area. Four filters times four regions give 16 responses per garment. A sigmoid converts their weighted sum into a trouser probability.

# %%
K = rng.normal(0,.2,(4,3,3))
bias = np.zeros(4)
weights = rng.normal(0,.15,16)
offset = 0.
def cnn(batch):
    windows = sliding_window_view(batch,(3,3),axis=(1,2))
    z = np.einsum("nxyij,kij->nxyk",windows,K)+bias
    pooled = np.maximum(z,0).reshape(-1,2,7,2,7,4).mean(axis=(2,4)).reshape(-1,16)
    p = 1/(1+np.exp(-(pooled@weights+offset)))
    return windows,z,pooled,p
print("Parameters",K.size+bias.size+weights.size+1)

# %%
# ## 03 / Send the error back
#
# For each image the output signal is probability minus label. Divide by the batch size to obtain the mean-loss gradient. Each pooled activation distributes its signal equally over 49 positions. ReLU blocks gradients wherever the pre-activation was non-positive. For a filter weight, add contributions from every patch that used the weight. This last sum implements weight sharing.

# %%
rate = 1.2
history = []
for epoch in range(80):
    windows,z,h,p = cnn(images)
    error = (p-labels)/len(labels)
    upstream = (error[:,None]*weights).reshape(-1,2,2,4)
    dz = upstream.repeat(7,1).repeat(7,2)/49 * (z>0)
    grad_k = np.einsum("nxyk,nxyij->kij",dz,windows)
    K -= rate*grad_k
    bias -= rate*dz.sum(axis=(0,1,2))
    weights -= rate*(h.T@error)
    offset -= rate*error.sum()
    history.append(-np.mean(np.log(np.where(labels==1,p,1-p).clip(1e-9))))
plt.plot(history,color="#39499b")
plt.xlabel("Epoch index")
plt.ylabel("Mean binary cross-entropy")
plt.title("Learning from the synthetic training batch")
plt.show()

# %%
# ## 04 / Test a different position
#
# Train a linear rival on identical images. Evaluate both on the same two-pixel displacement. One controlled comparison cannot establish superiority on real clothing.

# %%
from sklearn.linear_model import LogisticRegression
rival = LogisticRegression().fit(images.reshape(len(images),-1),labels)
print("Linear",rival.score(test_x.reshape(len(test_x),-1),test_y))
print("Convolution",((cnn(test_x)[-1]>=.5)==test_y).mean())
print("First six trouser scores",cnn(test_x)[-1][:6].round(3))

# %%
# Try rate = 0.45 from a fresh run. The first version of this exercise scored 50% with both methods on the displaced images. With the larger step the convolutional model reaches 100% on those same 50 cases. We have used that set during development, so treat it as validation. Keep a fresh scanner sample sealed for a final estimate. Compare the score ranges as well as the labels. A fixed 0.5 threshold can hide useful separation when every score is above it.
#
# Shared filters can still fail when features cross pooling boundaries. Here the test shift fits inside the canvas. Avoid larger shifts with this rolling helper because a sleeve could wrap around the opposite side. Before deployment collect a separate test set from the real scanner.

# %%
# ### Work through a patch before training
#
# Imagine three identical rows of [0, 0, 1] at the left edge of a bright sleeve. Multiply each row by [−1, 0, 1]. The row contributes 1, so the entire patch gives 3. An all-white patch gives zero because the left and right contributions cancel. Reverse the edge and the response becomes −3. ReLU removes that response. A second filter could learn the opposite orientation. This is one reason to use a bank of filters.
#
# **Pause and check.** What would a five-pixel-wide square kernel change? With stride one and no padding, a side offers 16 − 5 + 1 = 12 positions. Four filters would need 4 × (25 + 1) = 104 parameters before the classifier. Pooling four quadrants still gives sixteen values, so the classifier adds seventeen more. The original reshape into blocks of seven will now fail. Each quadrant must use six rows and six columns.
#
# When inspecting the loss curve, look for the overall direction and occasional jumps. A large step can move past a low point. A smaller step can take many more updates. Compare both settings from identical initial weights and record the loss after the same number of epochs, each one a pass through all training images.

# %%
# ## Independent investigation
# Compare the horizontal shift with a one-pixel downward shift. Draw both feature maps for a learned filter. Identify one limit of the two-template simulation and design a real test including an unknown garment.

# %%
# [Open practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x03-convolutional-image-classifier/practice.ipynb) · [More workshops](https://businessanalyticslab.github.io/mlpa/#advanced)
