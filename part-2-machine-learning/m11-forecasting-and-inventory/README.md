# M11 · Time series and inventory

At 7 am the kitchen needs a number of portions, not a graph of expected sales. A stockout loses ₹60 and a leftover costs ₹25. Should the chef deliberately cook above the central forecast?

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M11.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m11-forecasting-and-inventory/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m11-forecasting-and-inventory/practice.ipynb) · [Classroom lab](https://businessanalyticslab.github.io/mlpa/#M11/lab)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[demand.csv](../../data/demand.csv) · [cinema.csv](../../data/cinema.csv) · [passengers.csv](../../data/passengers.csv) · [delivery.csv](../../data/delivery.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/demand.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s02)
3. [Read the kitchen calendar](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s03)
4. [Separate recurring patterns](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s04)
5. [Let yesterday compete with last week](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s05)
6. [Rehearse each ordering morning](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s06)
7. [Order for asymmetric losses](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s07)
8. [Transfer to airline traffic](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s08)
9. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s09)
10. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s10)
11. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s11)
12. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s12)
13. [The cinema commission](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s13)
14. [Agree on a fair comparison](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s14)
15. [Rehearse the settings](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s15)
16. [Put one forecast on the desk](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s16)
17. [Open the final six weeks](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s17)
18. [Stress the business case](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s18)
19. [Cross-examine the result](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s19)
20. [Worked lab · Time series and inventory](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s20)
21. [Compare methods · Simple linear regression](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s21)
22. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s22)
23. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M11.html#s23)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
