# M13 · Neural networks

A handwritten 9 becomes a 3 when a sticker covers part of a parcel label. The network is very sure of itself. Your team has to decide which parcels can travel without a human check.

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M13.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m13-neural-networks-and-vision/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m13-neural-networks-and-vision/practice.ipynb) · [Classroom lab](https://businessanalyticslab.github.io/mlpa/#M13/lab)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[digits.csv](../../data/digits.csv) · [cinema.csv](../../data/cinema.csv) · [reviews.csv](../../data/reviews.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/digits.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s02)
3. [Read a picture as evidence](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s03)
4. [Teach one detector](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s04)
5. [Why activation changes the model](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s05)
6. [Follow a forward pass](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s06)
7. [Give the mistake a size](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s07)
8. [Pass responsibility backwards](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s08)
9. [Choose a learning speed](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s09)
10. [Grow to ten classes](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s10)
11. [Decide when to stop](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s11)
12. [Send uncertain parcels to a person](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s12)
13. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s13)
14. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s14)
15. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s15)
16. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s16)
17. [The cinema commission](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s17)
18. [Agree on a fair comparison](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s18)
19. [Rehearse the settings](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s19)
20. [Put one forecast on the desk](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s20)
21. [Open the final six weeks](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s21)
22. [Stress the business case](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s22)
23. [Cross-examine the result](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s23)
24. [Worked lab · Neural networks](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s24)
25. [Compare methods · Text classification and TF-IDF](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s25)
26. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s26)
27. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M13.html#s27)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
