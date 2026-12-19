# M02 · Simple linear regression

Dispatch wants a promise a driver can calculate in their head. The analyst wants the best-fitting equation. If both miss by roughly three minutes, what would earn the analyst’s version a place on the screen?

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M02.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m02-linear-regression/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m02-linear-regression/practice.ipynb) · [Classroom lab](https://businessanalyticslab.github.io/mlpa/#M02/lab)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[delivery.csv](../../data/delivery.csv) · [cinema.csv](../../data/cinema.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/delivery.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s02)
3. [Draw a line with a ruler](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s03)
4. [Find the balance point](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s04)
5. [Price a large miss](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s05)
6. [Grade the promise](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s06)
7. [Inspect what remains](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s07)
8. [Transfer to advertising](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s08)
9. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s09)
10. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s10)
11. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s11)
12. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s12)
13. [The cinema commission](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s13)
14. [Agree on a fair comparison](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s14)
15. [Rehearse the settings](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s15)
16. [Put one forecast on the desk](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s16)
17. [Open the final six weeks](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s17)
18. [Stress the business case](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s18)
19. [Cross-examine the result](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s19)
20. [Worked lab · Simple linear regression](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s20)
21. [Compare methods · ML workflow and leakage](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s21)
22. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s22)
23. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M02.html#s23)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
