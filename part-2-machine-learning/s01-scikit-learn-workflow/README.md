# S01 · The scikit-learn workflow

Your analyst goes on leave on Friday. On Saturday a new reservation plan appears and one booking arrives without lead time. Can the duty manager score it safely without rebuilding the model?

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/S01.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s01-scikit-learn-workflow/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/s01-scikit-learn-workflow/practice.ipynb)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[bookings.csv](../../data/bookings.csv) · [cinema.csv](../../data/cinema.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s02)
3. [Build a contract for one booking](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s03)
4. [Fit a reusable preparation recipe](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s04)
5. [Connect the steps](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s05)
6. [Make validation independent](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s06)
7. [Choose settings before the final test](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s07)
8. [Hand the model to another shift](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s08)
9. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s09)
10. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s10)
11. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s11)
12. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s12)
13. [The cinema commission](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s13)
14. [Agree on a fair comparison](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s14)
15. [Rehearse the settings](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s15)
16. [Put one forecast on the desk](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s16)
17. [Open the final six weeks](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s17)
18. [Stress the business case](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s18)
19. [Cross-examine the result](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s19)
20. [Worked lab · Classification metrics and cost](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s20)
21. [Compare methods · Logistic regression](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s21)
22. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s22)
23. [Method index](https://businessanalyticslab.github.io/mlpa/guides/S01.html#s23)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
