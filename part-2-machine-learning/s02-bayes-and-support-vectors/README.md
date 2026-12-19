# S02 · Naive Bayes and support vectors

The recipe app labels a family dish incorrectly. A cook asks whether the program recognised a spice combination or simply guessed the most common shelf. Make the app’s reasoning inspectable.

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/S02.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s02-bayes-and-support-vectors/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s02-bayes-and-support-vectors/practice.ipynb)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[cuisines.csv](../../data/cuisines.csv) · [cinema.csv](../../data/cinema.csv) · [reviews.csv](../../data/reviews.csv) · [bookings.csv](../../data/bookings.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/cuisines.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s02)
3. [A recipe is a row of switches](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s03)
4. [Reason backwards from clues](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s04)
5. [The naive assumption](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s05)
6. [Stretch a boundary between cuisines](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s06)
7. [When a straight boundary fails](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s07)
8. [Audit who loses visibility](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s08)
9. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s09)
10. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s10)
11. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s11)
12. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s12)
13. [The cinema commission](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s13)
14. [Agree on a fair comparison](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s14)
15. [Rehearse the settings](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s15)
16. [Put one forecast on the desk](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s16)
17. [Open the final six weeks](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s17)
18. [Stress the business case](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s18)
19. [Cross-examine the result](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s19)
20. [Worked lab · Text classification and TF-IDF](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s20)
21. [Compare methods · Nearest neighbours](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s21)
22. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s22)
23. [Method index](https://businessanalyticslab.github.io/mlpa/guides/S02.html#s23)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
