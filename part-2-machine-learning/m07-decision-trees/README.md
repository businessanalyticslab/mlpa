# M07 · Decision trees and overfitting

The night shift asks for a cancellation policy that fits on a single sheet. Every extra question slows the desk. How much would you pay for the third question?

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M07.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m07-decision-trees/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m07-decision-trees/practice.ipynb) · [Classroom lab](https://businessanalyticslab.github.io/mlpa/#M07/lab)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[bookings.csv](../../data/bookings.csv) · [cinema.csv](../../data/cinema.csv) · [delivery.csv](../../data/delivery.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/bookings.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s02)
3. [Ask one useful question](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s03)
4. [Compare weighted improvements](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s04)
5. [Follow one reservation](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s05)
6. [Stop the interview](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s06)
7. [Cut back an existing tree](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s07)
8. [From classes to minutes](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s08)
9. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s09)
10. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s10)
11. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s11)
12. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s12)
13. [The cinema commission](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s13)
14. [Agree on a fair comparison](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s14)
15. [Rehearse the settings](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s15)
16. [Put one forecast on the desk](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s16)
17. [Open the final six weeks](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s17)
18. [Stress the business case](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s18)
19. [Cross-examine the result](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s19)
20. [Worked lab · Decision trees and overfitting](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s20)
21. [Compare methods · Forests, boosting and importance](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s21)
22. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s22)
23. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M07.html#s23)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
