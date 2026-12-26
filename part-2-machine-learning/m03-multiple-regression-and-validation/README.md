# M03 · Multiple regression and validation

A City bike lists for ₹15,000. A Road frame adds ₹4,000 and a year of age removes ₹1,000 in a proposed rule. Compare a three-year-old Road bike with a three-year-old City bike.

[Try the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M03.html) · [Run the lesson in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m03-multiple-regression-and-validation/lesson.ipynb) · [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m03-multiple-regression-and-validation/practice.ipynb) · [Classroom activity](https://businessanalyticslab.github.io/mlpa/#M03/lab)

![Were age and distance held fixed?](../../assets/diagrams/M03.png)

## Study files

The [lesson notebook](lesson.ipynb) includes saved results. The [practice notebook](practice.ipynb) leaves space for your answers. For Spyder, use the [lesson script](lesson.py) and [practice script](practice.py) with the [course packages](../../requirements.txt).

## Contents

1. [Open the case file](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s01)
2. [Audit before you fit](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s02)
3. [Which bike is the comparison cutting against?](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s03)
4. [Build a reference bicycle](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s04)
5. [Allow the slope to change](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s05)
6. [When two measures compete](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s06)
7. [Shrink the estimate](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s07)
8. [From bikes to media budgets](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s08)
9. [Worked lab · Multiple regression and validation](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s09)
10. [Extension · The cinema commission](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s10) · optional
11. [Extension · Agree on a fair comparison](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s11) · optional
12. [Extension · Rehearse the settings](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s12) · optional
13. [Extension · Put one forecast on the desk](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s13) · optional
14. [Extension · Open the final six weeks](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s14) · optional
15. [Extension · Stress the business case](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s15) · optional
16. [Extension · Cross-examine the result](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s16) · optional
17. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s17)
18. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M03.html#s18)

[Datasets and field definitions](../../data/) · [Part index](../) · [All chapters](../../)
