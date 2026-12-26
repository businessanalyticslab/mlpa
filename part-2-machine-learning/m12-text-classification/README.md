# M12 · Text classification and TF-IDF

A hotel receives “clean room” and “room not clean”. Its software recognises just clean, dirty and room. Can it tell which guest needs help?

[Try the visual guide](https://businessanalyticslab.github.io/mlpa/guides/M12.html) · [Run the lesson in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m12-text-classification/lesson.ipynb) · [Open practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-2-machine-learning/m12-text-classification/practice.ipynb) · [Classroom activity](https://businessanalyticslab.github.io/mlpa/#M12/lab)

![Does the vocabulary keep “not”?](../../assets/diagrams/M12.png)

## Study files

The [lesson notebook](lesson.ipynb) includes saved results. The [practice notebook](practice.ipynb) leaves space for your answers. For Spyder, use the [lesson script](lesson.py) and [practice script](practice.py) with the [course packages](../../requirements.txt).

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
17. [Worked lab · Text classification and TF-IDF](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s17)
18. [Independent management brief](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s18)
19. [Method index](https://businessanalyticslab.github.io/mlpa/guides/M12.html#s19)

[Datasets and field definitions](../../data/) · [Part index](../) · [All chapters](../../)
