# Python cell script · X03 · Convolutional neural networks
# https://businessanalyticslab.github.io/mlpa/guides/X03.html
from IPython.display import display
# [Read the guide](https://businessanalyticslab.github.io/mlpa/guides/X03.html) · [Worked notebook](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x03-convolutional-image-classifier/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x03-convolutional-image-classifier/practice.ipynb)
#
# # Practice · Can a scanner recognise a shifted shirt?
#
# **X03 · Convolutional neural networks**
#
# Replace a position-specific digit reader with a small convolutional classifier. A warehouse wants to separate T-shirts and trousers in a controlled scanner. Use the gradient exercise in M13 first.
#
# Run the setup below to create the self-contained simulated sample. No account or API key is needed for the data.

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

# ## Your assignment
# Compare the horizontal shift with a one-pixel downward shift. Draw both feature maps for a learned filter. Identify one limit of the two-template simulation and design a real test including an unknown garment.
# ### Reproduce the reference method first
# The next cells restore the lesson model so you can work independently. Start your changes below them.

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

# ### Change one assumption
# Save your original result and compare against it.

# %%
# Keep training images fixed.
vertical = np.array([garment(t,0,1) for t in test_y])

# **Submit** a comparison table, a supporting figure and a decision in 100 words. Award two marks for correct implementation, one for using the same evaluation cases, one for interpretation and one for recognising a limitation.
# [Open lesson in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/advanced/x03-convolutional-image-classifier/lesson.ipynb) · [More workshops](https://businessanalyticslab.github.io/mlpa/#advanced)
