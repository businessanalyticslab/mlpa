# P08 · Visual reasoning and fair comparisons

Which branch is really faster?

**[Read and experiment](https://businessanalyticslab.github.io/mlpa/guides/P08.html)** · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p08-visualisation-and-confounding/lesson.ipynb) · [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p08-visualisation-and-confounding/practice.ipynb) · [Short classroom lab](https://businessanalyticslab.github.io/mlpa/#P08/lab)

GitHub shows the worked [notebook](lesson.ipynb) with saved results. Use the interactive guide for browser controls. In Spyder, open [lesson.py](lesson.py), run the cells in order and work through [practice.py](practice.py). The [course requirements](../../requirements.txt) list the local packages.

## Contents

1. [Read the claim before the chart](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s01)
2. [Choose a meaningful denominator](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s02)
3. [Compare actual customers](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s03)
4. [Compare like services](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s04)
5. [Expose the weights](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s05)
6. [Draw the apparent winner](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s06)
7. [Use direct comparisons](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s07)
8. [Display the mix](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s08)
9. [Standardise the workload](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s09)
10. [Vary the scenario](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s10)
11. [Decompose the observed gap](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s11)
12. [A dot plot for small gaps](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s12)
13. [Audit a truncated axis](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s13)
14. [Separate rate from volume](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s14)
15. [Recognise sampling noise](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s15)
16. [Show uncertainty for a proportion](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s16)
17. [Missing records and bounds](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s17)
18. [Aggregate across time carefully](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s18)
19. [Test a different benchmark](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s19)
20. [Model a capacity trade-off](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s20)
21. [Transfer to advertising](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s21)
22. [Compare economic value](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s22)
23. [Explain the reversal in one figure](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s23)
24. [Specify an accountable decision](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s24)
25. [Shift the common workload](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s25)
26. [Reconstruct an overall reversal](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s26)
27. [Test the visual baseline](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s27)
28. [Ask how many orders must improve](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s28)
29. [Value the advertising mix](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s29)
30. [Set a transparent bonus weight](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s30)
31. [Classroom case](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s31)
32. [Independent assignment](https://businessanalyticslab.github.io/mlpa/guides/P08.html#s32)

[Python guides](../) · [Datasets](../../data/) · [All chapters](../../)
