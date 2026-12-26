# Python cell script · X03 · Convolutional neural networks
# https://businessanalyticslab.github.io/mlpa/guides/X03.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/X03.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x03-convolutional-image-classifier/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x03-convolutional-image-classifier/practice.ipynb)
# # X03 · Convolutional neural networks
#
# ### Can a scanner detect a sleeve?
#
# Picture a sleeve edge as three identical rows of dark, dark and bright pixels. Multiply each row by −1, 0 and 1, then add the results. What happens when the edge reverses?

# %%
for row in [[0, 0, 1], [1, 1, 1], [1, 0, 0]]:
    response = 3 * (row[2] - row[0])
    print(row, response, max(0, response))

# The responses are 3, 0 and −3. ReLU keeps the positive edge. Another filter can detect the opposite direction. The scanner searches across locations using the same small rule.
#
# **Check yourself.** Does finding an edge identify a shirt?
#
# **Reasoning.** No. Trousers also have edges. Later layers combine many local responses to predict an item.
# ![Does the patch match this edge? Positive — Keep the response. Negative — ReLU returns zero.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/X03.png)
# ### The business decision
#
# Replace a position-specific digit reader with a small convolutional classifier. A warehouse wants to separate T-shirts and trousers in a controlled scanner. Use the gradient exercise in M13 first.
# [Watch the case walkthrough](https://businessanalyticslab.github.io/mlpa/assets/walkthroughs/X03.mp4) · [Transcript](https://github.com/businessanalyticslab/mlpa/tree/main/assets/walkthroughs#x03)
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Try the final task before opening the worked answers or comparing your approach with a partner.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x03-convolutional-image-classifier/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/advanced/x03-convolutional-image-classifier/lesson.py)
# ## 01 · Learn a local pattern
#
# These are noisy geometric silhouettes, not photographs. We deliberately control position so we can ask a narrow question about transfer. A real sorter would also face different sizes, fabric, folds, lighting and other garments. Our labels are zero for a shirt and one for trousers.
#
# A 3 × 3 **kernel** is a grid of nine adjustable weights. Multiply a patch by the kernel entry by entry, sum and add a bias. Move one pixel and reuse the same weights. Stride is the distance moved each time. Without padding there are 14 valid starting positions along a 16-pixel side. One kernel produces a 14 × 14 feature map. A bank of four produces four maps.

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

# ### Work through a patch before training
#
# Imagine three identical rows of [0, 0, 1] at the left edge of a bright sleeve. Multiply each row by [−1, 0, 1]. The row contributes 1, so the entire patch gives 3. An all-white patch gives zero because the left and right contributions cancel. Reverse the edge and the response becomes −3. ReLU removes that response. A second filter could learn the opposite orientation. This is one reason to use a bank of filters.
#
# **Predict first.** A square filter five pixels wide has 16 − 5 + 1 = 12 valid starts on a row. Count along both directions to find the size of its response map.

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

# ## 02 · What survives a smaller feature map?
#
# The warehouse has to recognise a sleeve at more than one position. Stride is the distance between successive filter locations. Padding adds a border before filtering. Average pooling replaces a region by its average response. Compare the full edge map, every second position and a pooled version on one scan. Look for a thin edge that becomes weaker or disappears.

# %%
edge_map = np.maximum(response, 0)
pooled_map = edge_map.reshape(7, 2, 7, 2).mean(axis=(1, 3))
fig, axs = plt.subplots(1, 3, figsize=(9, 3))
for ax, panel, title in zip(
    axs,
    [edge_map, edge_map[::2, ::2], pooled_map],
    ["Stride 1", "Stride 2", "Average 2 × 2"],
):
    ax.imshow(panel, cmap="Blues", vmin=0, vmax=edge_map.max())
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.show()
print(edge_map.shape, pooled_map.shape)

# A three-pixel detector has fourteen valid starting positions on an unpadded sixteen-pixel row. Taking every second result leaves seven. Averaging adjacent responses also gives seven but uses more measurements. A single pixel of padding on each side would restore sixteen starts at stride one.
#
# **Check yourself.** Does a smaller feature map mean that the detector has fewer trainable weights?
#
# **Reasoning.** No. The same filter weights are shared across positions. The number of responses changes.
# ## 03 · Make the detector trainable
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

# ## 04 · Send the error back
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

# ## 05 · Test a different position
#
# Train a linear rival on identical images. Evaluate both on the same two-pixel displacement. One controlled comparison cannot establish superiority on real clothing.

# %%
from sklearn.linear_model import LogisticRegression
rival = LogisticRegression().fit(images.reshape(len(images),-1),labels)
print("Linear",rival.score(test_x.reshape(len(test_x),-1),test_y))
print("Convolution",((cnn(test_x)[-1]>=.5)==test_y).mean())
print("First six trouser scores",cnn(test_x)[-1][:6].round(3))

# Try rate = 0.45 from a fresh run. The first version of this exercise scored 50% with both methods on the displaced images. With the larger step the convolutional model reaches 100% on those same 50 cases. We have used that set during development, so treat it as validation. Keep a fresh scanner sample sealed for a final estimate. Compare the score ranges as well as the labels. A fixed 0.5 threshold can hide useful separation when every score is above it.
#
# Shared filters can still fail when features cross pooling boundaries. Here the test shift fits inside the canvas. Avoid larger shifts with this rolling helper because a sleeve could wrap around the opposite side. Before deployment collect a separate test set from the real scanner.
# ## 06 · Separate a shift from a new garment
#
# Keep every image, pixel intensity and learned parameter fixed. Move an existing test batch left and right using zero-filled boundaries. Use the original position as the reference. This isolates the effect of moving or cropping a scan. A circular roll would let pixels leaving one edge reappear on the opposite side.

# %%
def move_batch(batch, n):
    out = np.zeros_like(batch)
    if n > 0:
        out[:, :, n:] = batch[:, :, :-n]
    elif n < 0:
        out[:, :, :n] = batch[:, :, -n:]
    else:
        out[:] = batch
    return out


shifts = range(-3, 4)
results = []
for shift in shifts:
    batch = move_batch(test_x, shift)
    results.append(
        [
            rival.score(batch.reshape(len(batch), -1), test_y),
            ((cnn(batch)[-1] >= 0.5) == test_y).mean(),
        ]
    )
plt.plot(list(shifts), results, "o-")
plt.legend(["Linear", "Convolution"])
plt.ylim(-0.02, 1.05)
plt.xlabel("Extra horizontal shift in pixels")
plt.ylabel("Accuracy")
plt.show()

# The test batch was already offset when generated. Zero here means no additional movement. A falling line could reflect missing evidence at the boundary. Before buying a new scanner, compare alignment guides, extra padding and training with realistic shifts on a fresh test set.
#
# **Check yourself.** Would a strong result establish readiness for a real warehouse?
#
# **Reasoning.** No. The exercise uses invented silhouettes. Real garments vary in fabric, lighting, occlusion and pose.
# ## 07 · Independent investigation
#
# Compare the horizontal shift with a one-pixel downward shift. Draw both feature maps for a learned filter. Identify one limit of the two-template simulation and design a real test including an unknown garment.
#
# **Hand in** a comparison table, one annotated picture, your decision and one condition that would change it. Include a small calculation a partner can reproduce by hand.
