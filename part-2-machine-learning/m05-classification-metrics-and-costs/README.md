# M05 · Classification metrics and cost

The reservation manager has fifty calls left before lunch. Finance wants every empty room prevented. Guest services wants loyal customers left alone. Work out which promise the data can actually support.

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M05.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m05-classification-metrics-and-costs/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m05-classification-metrics-and-costs/practice.ipynb) · [Classroom lab](https://businessanalyticslab.github.io/mlpa/#M05/lab)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[bookings.csv](../../data/bookings.csv) · [cinema.csv](../../data/cinema.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s02)
3. [Seat the guests in four rooms](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s03)
4. [Change the denominator](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s04)
5. [Read a ranking curve](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s05)
6. [Put a price on the two mistakes](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s06)
7. [Fifty places in the queue](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s07)
8. [Risk versus persuasion](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s08)
9. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s09)
10. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s10)
11. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s11)
12. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s12)
13. [The cinema commission](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s13)
14. [Agree on a fair comparison](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s14)
15. [Rehearse the settings](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s15)
16. [Put one forecast on the desk](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s16)
17. [Open the final six weeks](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s17)
18. [Stress the business case](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s18)
19. [Cross-examine the result](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s19)
20. [Worked lab · Classification metrics and cost](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s20)
21. [Compare methods · Logistic regression](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s21)
22. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s22)
23. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M05.html#s23)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
