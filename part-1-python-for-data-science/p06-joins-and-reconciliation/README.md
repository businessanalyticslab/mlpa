# P06 · Data preparation and joins

Where did the extra sales come from?

**[Read and experiment](https://businessanalyticslab.github.io/mlpa/guides/P06.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p06-joins-and-reconciliation/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p06-joins-and-reconciliation/practice.ipynb) · [Short classroom lab](https://businessanalyticslab.github.io/mlpa/#P06/lab)

GitHub shows the worked [notebook](lesson.ipynb) with saved results. Use the interactive guide for browser controls. In Spyder, open [lesson.py](lesson.py), run the cells in order and work through [practice.py](practice.py). The [course requirements](../../requirements.txt) list the local packages.

## Contents

1. [Understand the source contract](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s01)
2. [Preserve a reproducible baseline](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s02)
3. [Enforce a schema](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s03)
4. [Parse raw codes](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s04)
5. [Audit numeric conversions](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s05)
6. [Calendar meaning](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s06)
7. [Validate business ranges](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s07)
8. [Measure missingness](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s08)
9. [Detect exact and partial duplicates](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s09)
10. [Design the price lookup](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s10)
11. [Predict join size by hand](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s11)
12. [Trace the failure](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s12)
13. [Choose the join direction](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s13)
14. [Guard against null matches](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s14)
15. [Repair with evidence](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s15)
16. [Reconcile counts and amounts](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s16)
17. [Use a composite key](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s17)
18. [Apply effective dates](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s18)
19. [Combine daily batches](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s19)
20. [Outliers and unit mistakes](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s20)
21. [Build a reusable audit](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s21)
22. [Transfer to customer matching](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s22)
23. [Track coverage and exceptions](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s23)
24. [Release a defensible extract](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s24)
25. [Predict a repeated join](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s25)
26. [Measure the missing subtotal](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s26)
27. [Handle a signed return](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s27)
28. [Review an effective price](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s28)
29. [Convert inventory units](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s29)
30. [Choose a coverage metric](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s30)
31. [Classroom case](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s31)
32. [Independent assignment](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s32)

[Python guides](../) · [Datasets](../../data/) · [All chapters](../../)
