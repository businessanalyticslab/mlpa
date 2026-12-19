# M09 · K-means and RFM

The marketing director has budget for three messages. The analyst has discovered five colourful clusters. Before paying for artwork, decide which distinctions can change an offer and which merely look interesting.

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M09.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m09-customer-segmentation/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m09-customer-segmentation/practice.ipynb) · [Classroom lab](https://businessanalyticslab.github.io/mlpa/#M09/lab)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[retail.csv](../../data/retail.csv) · [cinema.csv](../../data/cinema.csv) · [mall.csv](../../data/mall.csv) · [tracks.csv](../../data/tracks.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/retail.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s02)
3. [Start with the offer](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s03)
4. [Move two centres by hand](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s04)
5. [Design a ruler](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s05)
6. [Read the elbow](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s06)
7. [Separation versus repeatability](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s07)
8. [Cut a family tree](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s08)
9. [Allow an exception](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s09)
10. [Let membership overlap](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s10)
11. [Transfer to a shopping mall](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s11)
12. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s12)
13. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s13)
14. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s14)
15. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s15)
16. [Programme a film festival](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s16)
17. [Change the scale of the map](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s17)
18. [Separate pictures from assignments](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s18)
19. [How much detail should survive?](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s19)
20. [Write a useful group description](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s20)
21. [Place new shows without moving the map](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s21)
22. [Test a campaign proposal](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s22)
23. [Worked lab · K-means and RFM](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s23)
24. [Compare methods · Principal component analysis](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s24)
25. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s25)
26. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M09.html#s26)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
