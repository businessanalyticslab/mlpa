# M08 · Forests, boosting and importance

A vendor offers one hundred decision trees. The existing team uses one. Your procurement brief must explain which errors the extra trees can repair and which they might repeat together.

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M08.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m08-ensembles-and-explanations/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m08-ensembles-and-explanations/practice.ipynb) · [Classroom lab](https://businessanalyticslab.github.io/mlpa/#M08/lab)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[bookings.csv](../../data/bookings.csv) · [cinema.csv](../../data/cinema.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s02)
3. [Build a panel of imperfect forecasters](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s03)
4. [Average noisy opinions](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s04)
5. [Force a different question](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s05)
6. [Improve one correction at a time](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s06)
7. [Ask what the model relies on](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s07)
8. [Pay for complexity](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s08)
9. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s09)
10. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s10)
11. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s11)
12. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s12)
13. [The cinema commission](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s13)
14. [Agree on a fair comparison](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s14)
15. [Rehearse the settings](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s15)
16. [Put one forecast on the desk](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s16)
17. [Open the final six weeks](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s17)
18. [Stress the business case](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s18)
19. [Cross-examine the result](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s19)
20. [Worked lab · Forests, boosting and importance](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s20)
21. [Compare methods · Decision trees and overfitting](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s21)
22. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s22)
23. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M08.html#s23)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
