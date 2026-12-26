# P09 · Exploratory data analysis

An extra server costs ₹150 per lunch. Each additional customer contributes ₹45. How many extra purchases justify the shift?

[Try the visual guide](https://businessanalyticslab.github.io/mlpa/guides/P09.html) · [Run the lesson in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p09-exploratory-analysis/lesson.ipynb) · [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p09-exploratory-analysis/practice.ipynb) · [Classroom activity](https://businessanalyticslab.github.io/mlpa/#P09/lab)

![Are there similar lunch periods?](../../assets/diagrams/P09.png)

## Study files

The [lesson notebook](lesson.ipynb) includes saved results. The [practice notebook](practice.ipynb) leaves space for your answers. For Spyder, use the [lesson script](lesson.py) and [practice script](practice.py) with the [course packages](../../requirements.txt).

## Contents

1. [Begin with a decision brief](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s01)
2. [Write a data dictionary](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s02)
3. [Check the sampling frame](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s03)
4. [Build validation flags](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s04)
5. [Calculate meaningful fields](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s05)
6. [Profile one variable at a time](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s06)
7. [Investigate extremes](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s07)
8. [Explore time order](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s08)
9. [Inspect associations](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s09)
10. [Make the tempting comparison](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s10)
11. [Find common support](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s11)
12. [Visualise selection](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s12)
13. [Estimate a descriptive gap](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s13)
14. [Sensitivity to the demand band](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s14)
15. [Stratify by traffic](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s15)
16. [Reweight to a target mix](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s16)
17. [Bootstrap the lunch comparison](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s17)
18. [Translate operational uncertainty into rupees](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s18)
19. [Check dependence on single days](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s19)
20. [Avoid prediction leakage](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s20)
21. [Transfer to dispatch](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s21)
22. [Design a stronger test](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s22)
23. [Prepare a reproducible memo](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s23)
24. [Defend a recommendation](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s24)
25. [Choose the unit of analysis](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s25) · optional
26. [Widen the comparison window](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s26) · optional
27. [Price the observed difference](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s27) · optional
28. [Apply a recovery fraction](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s28) · optional
29. [Budget a pilot](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s29) · optional
30. [Transfer the logic to delivery teams](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s30) · optional
31. [Classroom case](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s31) · optional
32. [Independent assignment](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s32)

[Datasets and field definitions](../../data/) · [Part index](../) · [All chapters](../../)
