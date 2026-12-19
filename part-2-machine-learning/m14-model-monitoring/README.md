# M14 · Monitoring and drift

The dashboard is green and complaints are rising in the outer zone. Is dispatch facing a broken data feed, a change in traffic or a promise that never suited that route?

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M14.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m14-model-monitoring/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m14-model-monitoring/practice.ipynb) · [Classroom lab](https://businessanalyticslab.github.io/mlpa/#M14/lab)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[delivery.csv](../../data/delivery.csv) · [cinema.csv](../../data/cinema.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/delivery.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s02)
3. [Detect a change before labels arrive](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s03)
4. [Find a broken relationship](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s04)
5. [Measure the feedback delay](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s05)
6. [Design an alert with an owner](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s06)
7. [Who bears the inconvenience?](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s07)
8. [Compare repair with rollback](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s08)
9. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s09)
10. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s10)
11. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s11)
12. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s12)
13. [The cinema commission](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s13)
14. [Agree on a fair comparison](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s14)
15. [Rehearse the settings](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s15)
16. [Put one forecast on the desk](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s16)
17. [Open the final six weeks](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s17)
18. [Stress the business case](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s18)
19. [Cross-examine the result](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s19)
20. [Worked lab · Monitoring and drift](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s20)
21. [Compare methods · ML workflow and leakage](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s21)
22. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s22)
23. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M14.html#s23)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
