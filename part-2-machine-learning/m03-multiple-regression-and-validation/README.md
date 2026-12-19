# M03 · Multiple regression and validation

Two identical bicycles reach the resale desk. One has a missing odometer reading. A colleague proposes entering zero kilometres. How much confidence would you place in the resulting valuation?

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M03.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m03-multiple-regression-and-validation/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m03-multiple-regression-and-validation/practice.ipynb) · [Classroom lab](https://businessanalyticslab.github.io/mlpa/#M03/lab)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[bikes.csv](../../data/bikes.csv) · [cinema.csv](../../data/cinema.csv) · [delivery.csv](../../data/delivery.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bikes.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s02)
3. [Which bike is the comparison cutting against?](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s03)
4. [Build a reference bicycle](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s04)
5. [Allow the slope to change](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s05)
6. [When two measures compete](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s06)
7. [Shrink the estimate](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s07)
8. [From bikes to media budgets](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s08)
9. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s09)
10. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s10)
11. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s11)
12. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s12)
13. [The cinema commission](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s13)
14. [Agree on a fair comparison](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s14)
15. [Rehearse the settings](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s15)
16. [Put one forecast on the desk](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s16)
17. [Open the final six weeks](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s17)
18. [Stress the business case](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s18)
19. [Cross-examine the result](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s19)
20. [Worked lab · Multiple regression and validation](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s20)
21. [Compare methods · Simple linear regression](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s21)
22. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s22)
23. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s23)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
