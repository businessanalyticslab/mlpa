# M12 · Text classification and TF-IDF

The guest writes a glowing first sentence and reports a broken lock at the end. Can the routing system spot the request for help before it sends a cheerful thank-you note?

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M12.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m12-text-classification/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m12-text-classification/practice.ipynb) · [Classroom lab](https://businessanalyticslab.github.io/mlpa/#M12/lab)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[reviews.csv](../../data/reviews.csv) · [bookings.csv](../../data/bookings.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/reviews.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s02)
3. [Listen for the complaint](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s03)
4. [Build a vocabulary](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s04)
5. [Why a rare clue stands out](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s05)
6. [Find similar cases](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s06)
7. [Give word order a chance](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s07)
8. [Red-team the hotel desk](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s08)
9. [A cinema complaint desk](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s09)
10. [Measure unfamiliar language](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s10)
11. [Collect a small training set](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s11)
12. [Inspect the new evidence](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s12)
13. [Set a routing threshold](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s13)
14. [Send uncertainty to an agent](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s14)
15. [Try a wording attack in class](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s15)
16. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s16)
17. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s17)
18. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s18)
19. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s19)
20. [Worked lab · Text classification and TF-IDF](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s20)
21. [Compare methods · Logistic regression](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s21)
22. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s22)
23. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s23)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
