# P06 · Data preparation and joins

A till records two cups of product A. A price sheet lists A twice at ₹30. Guess the reported revenue after a simple join.

[Try the visual guide](https://businessanalyticslab.github.io/mlpa/guides/P06.html) · [Run the lesson in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p06-joins-and-reconciliation/lesson.ipynb) · [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p06-joins-and-reconciliation/practice.ipynb) · [Classroom activity](https://businessanalyticslab.github.io/mlpa/#P06/lab)

![Does each line have one valid price?](../../assets/diagrams/P06.png)

## Study files

The [lesson notebook](lesson.ipynb) includes saved results. The [practice notebook](practice.ipynb) leaves space for your answers. For Spyder, use the [lesson script](lesson.py) and [practice script](practice.py) with the [course packages](../../requirements.txt).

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
25. [Predict a repeated join](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s25) · optional
26. [Measure the missing subtotal](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s26) · optional
27. [Handle a signed return](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s27) · optional
28. [Review an effective price](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s28) · optional
29. [Convert inventory units](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s29) · optional
30. [Choose a coverage metric](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s30) · optional
31. [Classroom case](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s31) · optional
32. [Independent assignment](https://businessanalyticslab.github.io/mlpa/guides/P06.html#s32)

[Datasets and field definitions](../../data/) · [Part index](../) · [All chapters](../../)
