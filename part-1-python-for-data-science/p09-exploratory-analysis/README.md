# P09 · Exploratory data analysis

Should we add a second counter?

**[Read and experiment](https://businessanalyticslab.github.io/mlpa/guides/P09.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p09-exploratory-analysis/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p09-exploratory-analysis/practice.ipynb) · [Short classroom lab](https://businessanalyticslab.github.io/mlpa/#P09/lab)

GitHub shows the worked [notebook](lesson.ipynb) with saved results. Use the interactive guide for browser controls. In Spyder, open [lesson.py](lesson.py), run the cells in order and work through [practice.py](practice.py). The [course requirements](../../requirements.txt) list the local packages.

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
25. [Choose the unit of analysis](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s25)
26. [Widen the comparison window](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s26)
27. [Price the observed difference](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s27)
28. [Apply a recovery fraction](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s28)
29. [Budget a pilot](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s29)
30. [Transfer the logic to delivery teams](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s30)
31. [Classroom case](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s31)
32. [Independent assignment](https://businessanalyticslab.github.io/mlpa/guides/P09.html#s32)

[Python guides](../) · [Datasets](../../data/) · [All chapters](../../)
