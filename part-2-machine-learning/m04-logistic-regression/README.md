# M04 · Logistic regression

Thirty guests reach the same cancellation score. The general manager wants a list of the ten who will cancel. What can you honestly give them instead?

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M04.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m04-logistic-regression/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m04-logistic-regression/practice.ipynb) · [Classroom lab](https://businessanalyticslab.github.io/mlpa/#M04/lab)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[bookings.csv](../../data/bookings.csv) · [cinema.csv](../../data/cinema.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s02)
3. [A probability is a planning quantity](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s03)
4. [Think in odds](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s04)
5. [Why confidence matters](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s05)
6. [Read a guest profile](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s06)
7. [Calibrate the staffing plan](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s07)
8. [Rare events and more than two outcomes](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s08)
9. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s09)
10. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s10)
11. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s11)
12. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s12)
13. [The cinema commission](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s13)
14. [Agree on a fair comparison](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s14)
15. [Rehearse the settings](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s15)
16. [Put one forecast on the desk](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s16)
17. [Open the final six weeks](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s17)
18. [Stress the business case](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s18)
19. [Cross-examine the result](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s19)
20. [Worked lab · Logistic regression](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s20)
21. [Compare methods · Classification metrics and cost](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s21)
22. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s22)
23. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M04.html#s23)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
