# M06 · Nearest neighbours

A guest says that another traveller with a similar booking received a different reminder. Pull the comparison records and explain the result before offering a defence of the algorithm.

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M06.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m06-nearest-neighbours/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m06-nearest-neighbours/practice.ipynb) · [Classroom lab](https://businessanalyticslab.github.io/mlpa/#M06/lab)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[bookings.csv](../../data/bookings.csv) · [cinema.csv](../../data/cinema.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s02)
3. [Turn the hotel into a map](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s03)
4. [Measure closeness by hand](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s04)
5. [Change the ruler](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s05)
6. [Take a vote](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s06)
7. [Choose the neighbourhood](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s07)
8. [Predict a number and test extra dimensions](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s08)
9. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s09)
10. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s10)
11. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s11)
12. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s12)
13. [The cinema commission](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s13)
14. [Agree on a fair comparison](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s14)
15. [Rehearse the settings](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s15)
16. [Put one forecast on the desk](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s16)
17. [Open the final six weeks](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s17)
18. [Stress the business case](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s18)
19. [Cross-examine the result](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s19)
20. [Worked lab · Nearest neighbours](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s20)
21. [Compare methods · Decision trees and overfitting](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s21)
22. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s22)
23. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M06.html#s23)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
