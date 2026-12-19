# M10 · Principal component analysis

A music app places two songs so close that the icons touch. One is ideal for a workout and the other is almost acoustic. Find out whether the map or the playlist rule is responsible.

**[Open the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M10.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m10-principal-component-analysis/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m10-principal-component-analysis/practice.ipynb) · [Classroom lab](https://businessanalyticslab.github.io/mlpa/#M10/lab)

Study the [worked notebook](lesson.ipynb) or open [lesson.py](lesson.py) in Spyder. Use [practice.py](practice.py) for your own solution. Run cells in order with the [course packages](../../requirements.txt).

## Case data

[tracks.csv](../../data/tracks.csv) · [cinema.csv](../../data/cinema.csv) · [bookings.csv](../../data/bookings.csv)

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/tracks.csv")
```

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s02)
3. [Which song sounds closest?](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s03)
4. [Read shared movement](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s04)
5. [Turn the map](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s05)
6. [Name an invisible direction](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s06)
7. [What gets lost?](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s07)
8. [Transfer to a consumer survey](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s08)
9. [Compare the same observations](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s09)
10. [Look beyond the average](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s10)
11. [Who carries the downside?](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s11)
12. [Could a few observations change the story?](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s12)
13. [Programme a film festival](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s13)
14. [Change the scale of the map](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s14)
15. [Separate pictures from assignments](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s15)
16. [How much detail should survive?](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s16)
17. [Write a useful group description](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s17)
18. [Place new shows without moving the map](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s18)
19. [Test a campaign proposal](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s19)
20. [Worked lab · Principal component analysis](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s20)
21. [Compare methods · Nearest neighbours](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s21)
22. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s22)
23. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M10.html#s23)

[All ML guides](../) · [Data dictionary](../../data/) · [Course](../../)
