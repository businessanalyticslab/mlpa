# Machine Learning for Predictive Analytics

[**Open the interactive course**](https://businessanalyticslab.github.io/mlpa/) · [Get the offline edition](https://github.com/businessanalyticslab/mlpa/archive/refs/heads/main.zip)

Choose a case. Read the executed notebook here, explore the experiment in your browser or run your own copy in Colab. Each practice notebook starts from a clean setup.

| Case | Interactive lab | GitHub | Run in Colab | Assignment |
|---|---|---|---|---|
| P05 · The bestseller trap | [Explore](https://businessanalyticslab.github.io/mlpa/#P05) | [Read](P05/lesson.ipynb) | [Run](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/P05/lesson.ipynb) | [Practise](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/P05/practice.ipynb) |
| M09 · Who gets the offer? | [Explore](https://businessanalyticslab.github.io/mlpa/#M09) | [Read](M09/lesson.ipynb) | [Run](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/M09/lesson.ipynb) | [Practise](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/M09/practice.ipynb) |
| M13 · Can you fool the digit reader? | [Explore](https://businessanalyticslab.github.io/mlpa/#M13) | [Read](M13/lesson.ipynb) | [Run](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/M13/lesson.ipynb) | [Practise](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/M13/practice.ipynb) |

## Start here

- **Explore** to manipulate the slider, rotate the cluster map or draw a digit. No Python installation needed.
- **Run** to save a copy in Google Drive. Choose Runtime → Run all. Try the final live experiment, then use the practice link to work independently.
- **Spyder** users can download the ZIP, extract it, install the packages with `python -m pip install -r requirements.txt` in a Python 3.11 environment, and run the lesson or practice script in each folder. The scripts recreate the data without a network.
- **Offline** users can open index.html in a browser alongside plotly.min.js. Links to Colab and GitHub need internet access.

## Data and credits

[Campus café](data/cafe.csv) has one line per product on an order. Price and cost are rupees per unit. Minutes measure preparation time per unit. [Retail](data/retail.csv) has one row per invoice. Day zero is 1 January 2025. Returns are full refunds. Both cases are simulated.

M13 uses [UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak via scikit-learn. Pixels are scaled from 0–16 to 0–1. The browser uses weights from the saved training run. Results can vary by library version. The 3D chart uses Plotly.js (MIT licence).

## Reuse the data and code

In Colab, run this once per session. In a terminal use python -m pip instead of %pip.

```python
%pip install https://github.com/businessanalyticslab/mlpa/archive/refs/heads/main.zip
```

```python
import mlpa
tickets = mlpa.cafe()
invoices = mlpa.retail()
customers = mlpa.rfm()
X, y = mlpa.digits()
```

With pandas already imported as pd, load the retail data directly.

```python
df = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/retail.csv")
```
