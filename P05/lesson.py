# Python cell script · P05 · Pandas from first table to business decision
# https://businessanalyticslab.github.io/mlpa/guides/P05.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/P05.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p05-pandas-and-contribution/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p05-pandas-and-contribution/practice.ipynb)
# # P05 · Pandas from first table to business decision
#
# ### Which bestseller earns more?
#
# A café sells 15 cups of chai at ₹30 and six cold brews at ₹100. After ingredients costing ₹12 and ₹40 per cup respectively, which earns more?

# %%
import pandas as pd

menu = pd.DataFrame(
    {
        "item": ["Chai", "Cold brew"],
        "cups": [15, 6],
        "price": [30, 100],
        "cost": [12, 40],
    }
)
menu["left"] = menu.cups * (menu.price - menu.cost)
print(menu[["item", "cups", "left"]])

# Chai wins by number sold. Cold brew leaves ₹360 against ₹270. Each row here is a product summary. The receipt file later contains several rows for each product.
#
# **Check yourself.** Does ₹360 mean profit for the day?
#
# **Reasoning.** No. It contributes toward rent and other fixed costs. The full case adds wraps, preparation time and the original receipts.
# ![What is the owner trying to maximise? Demand — Count cups sold. Margin — Calculate contribution.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/P05.png)
# ### The full case
#
# At closing time the café has sold 15 cups of chai, seven wraps and six cold brews. The cashier wants chai on tomorrow’s board. The owner points to the money collected for wraps. The chef asks how much money is left after paying for ingredients. **Can three people read the same receipt book and each pick a different winner?**
#
# Keep a pencil beside you. The first dataset has just ten lines so you can dispute every answer the computer gives you. In the second investigation you will repeat the process with 891 passenger records from the original MLPA course.
#
# **Before you start.** You should recognise a Python variable, a list, a dictionary and a function call. If you can explain why `[30, 120, 100][0]` gives 30, you know enough to begin. We will introduce the NumPy operations we use. Currency is Indian rupees in the simulated café. Passenger fares use the original file’s units.
#
# | Study session | Sections | What you will produce |
# |---|---|---|
# | Build and select | 01–06 | A table you can navigate by label, position and condition |
# | Prepare and check | 07–12 | A clean ledger with a record of changes |
# | Analyse and explain | 13–18 | A reconciled management report and menu decision |
# | Work independently | 19–23 | A passenger analysis, export and assessment |
#
# Allow roughly 60–90 minutes per session including practice. This is a study estimate. You can read the results here or run the notebook from the first cell. In Spyder, open the Python file and run its cells in order. Restart and run from the top if an experiment changes a later result. For a local installation, run `python -m pip install pandas numpy matplotlib seaborn openpyxl ipython` in your environment’s terminal.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Try the final task before opening the worked answers or comparing your approach with a partner.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p05-pandas-and-contribution/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p05-pandas-and-contribution/lesson.py)
# ## 01 · Think in rows, columns and labels
#
# A spreadsheet can mix titles, notes, totals and data on one sheet. A DataFrame works best as a rectangle in which each row records one observation and each column records one property. The question “one observation of what?” is the first design choice.
#
# Consider order 101. Someone bought three chais and one wrap. At the till this is **one order**, in the ledger it occupies **two lines**, and the kitchen prepares **four units**. A table with one row per order could tell us how busy the till was. A table with one row per product on each order also tells us what to prepare. This level of detail is called the **grain**.
#
# A **Series** is a single sequence of values with labels. A **DataFrame** is a set of columns sharing row labels. Those row labels form the **index**. Column names are labels too. They let us ask for a particular value even after the display order changes.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

prices = pd.Series([30, 120, 100], index=["Chai", "Wrap", "Cold brew"], name="price")
display(prices)
print("Labels", prices.index.tolist())
print("Dimensions", prices.ndim, "Shape", prices.shape)
print("Wrap price", prices.loc["Wrap"])

# The name describes all three numbers. Each index label tells us which product owns one number. A shape of `(3,)` means one dimension of length three. The comma makes it a one-element tuple.
#
# ### Why labels matter in arithmetic
#
# Imagine the chef sends the cost sheet in another order. Pairing values by their physical position would subtract the cost of a cold brew from the price of chai. Pandas first matches the index labels.

# %%
costs = pd.Series({"Cold brew": 40, "Chai": 12, "Wrap": 75}, name="cost")
catalogue = pd.DataFrame({"price": prices, "cost": costs})
catalogue["unit_margin"] = prices - costs
display(catalogue)
print("Incorrect positional subtraction", prices.to_numpy() - costs.to_numpy())

# Look for Chai. The correct subtraction is 30 − 12 = 18. Converting both inputs to arrays discards labels and gives −10 in the first position. The wrong answer ran without an error. Keep labels whenever their meaning matters.

# %%
incomplete = costs.drop("Wrap")
display(prices.sub(incomplete).rename("known_margin"))
print("Known costs", incomplete.size)

# A missing cost produces a missing margin. Filling that blank with zero would silently assume that wraps are free to make. Leave it unknown until you have evidence.
#
# **Checkpoint.** Would sorting both Series alphabetically before subtraction change the labelled margins? No. With these unique labels the matches remain the same. A display order can change without changing the underlying pairings.
# ## 02 · Create a dataset four ways
#
# Choose a constructor to match how the information arrives. When someone hands you a column of quantities and a column of product names, use a dictionary of lists. The dictionary keys become column headings. Entries at the same position become one row.

# %%
ticket = pd.DataFrame({
    "order": [101, 101, 102],
    "item": ["Chai", "Wrap", "Cold brew"],
    "qty": [3, 1, 2]
})
display(ticket)

# The leftmost numbers 0, 1 and 2 were supplied by pandas. They are temporary row labels. The first two lines share a receipt number. Lists must have the same length. If one list is short, find the missing observation before constructing the table.
#
# ### When each observation arrives separately
#
# A list of dictionaries suits records from a form. Keys can arrive in different orders. Watch what happens when one record omits a field.

# %%
records = [
    {"order": 101, "item": "Chai", "qty": 3},
    {"item": "Wrap", "order": 101, "qty": 1},
    {"order": 102, "item": "Cold brew"}
]
incoming = pd.DataFrame.from_records(records)
display(incoming)
print(incoming.isna().sum())

# The third quantity is missing. Its line still exists. A blank can cause pandas to choose a floating-point column for otherwise whole numbers. We will handle that explicitly in section 09.
#
# ### When you have a list of rows or a NumPy array
#
# For rows of tuples, supply the schema yourself. A schema names the fields and specifies what each is allowed to contain. Here the tuples follow the order number, product, quantity convention.

# %%
rows = [(101, "Chai", 3), (101, "Wrap", 1), (102, "Cold brew", 2)]
from_rows = pd.DataFrame(rows, columns=["order", "item", "qty"])
print("Same values and labels?", ticket.equals(from_rows))

counts = np.array([[3, 1, 0], [0, 0, 2]])
wide = pd.DataFrame(counts, index=[101, 102], columns=["Chai", "Wrap", "Cold brew"])
wide.index.name = "order"
display(wide)
display(wide.sum(axis=1).rename("units_on_order"))

# The first table is **long**. Each line names a product. The second is **wide**. Each product has a column. A zero here means the receipt confirms no units of that item. A blank quantity on a recorded line means something quite different.
#
# **Try it.** Add order 103 with five chais to the tuple list without altering the original list. Use `rows + [(103, "Chai", 5)]`. Check that the resulting table has four rows, three orders and eleven units.
# ## 03 · Read files and inspect a table
#
# A CSV file stores rows as lines of text. Commas usually separate fields. The first row often holds column names. The parser must decide what each field means. A code such as 0017 looks numeric but losing its two leading zeros may break a later match.
#
# We will read the full café ledger. The public course CSV already includes calculated totals. Keep only the six input fields so we can reconstruct those totals ourselves. The included file makes the exercise work offline when the notebook runs beside the data folder.

# %%
from pathlib import Path
from io import StringIO, BytesIO

cafe_url = "https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/cafe.csv"
cafe_file = Path("data/cafe.csv")
if not cafe_file.exists():
    cafe_file = Path("../..") / cafe_file
source = cafe_file if cafe_file.exists() else cafe_url
fields = ["order", "item", "qty", "price", "cost", "minutes"]
sales = pd.read_csv(source, usecols=fields)[fields]
display(sales)

# For a fresh online copy with pandas already imported, one line is enough.
#
# `sales = pd.read_csv("https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/cafe.csv", usecols=["order","item","qty","price","cost","minutes"])`
#
# | Field | Meaning | Check before use |
# |---|---|---|
# | order | Receipt identifier | Repeats are allowed |
# | item | Product name | Check spaces and spelling |
# | qty | Whole units on this line | Positive for this sales-only ledger |
# | price | Selling price per unit | May differ from a list price |
# | cost | Ingredient cost per unit | Excludes fixed rent |
# | minutes | Preparation time per unit | Multiply by quantity for sequential work |
#
# ### A first inspection routine

# %%
print("Rows and columns", sales.shape, "Cells", sales.size)
print("Column names", sales.columns.tolist())
display(sales.head(2), sales.tail(2), sales.sample(2, random_state=7))
sales.info()

# `head` and `tail` expose repeated headings and totals at file boundaries. A sample may reveal a different portion of an ordered file. A fixed random seed makes your sample reproducible in the same environment. None of these inspections guarantees that the middle of a file is clean.
#
# Read the non-null counts in `info()`. Ten present values in each field means the parser found something everywhere. It cannot tell you whether a price is plausible. Call `info()` directly. Wrapping it in `print` adds an extra `None` because the method already prints the report.

# %%
print("Lines", len(sales), "Receipts", sales["order"].nunique(), "Units", sales["qty"].sum())
display(sales.nunique().rename("distinct_values"))
display(sales.select_dtypes(include="number").head(2))

# The distinction from the opening example survives the larger file. There are ten lines, nine receipts and 28 units. Order numbers happen to be numeric, but an average order number would have no useful business interpretation.
#
# ### Control the parser instead of repairing avoidable mistakes

# %%
text = "code|units|region\n0017|3|East\n0032|pending|West\n"
stock = pd.read_csv(StringIO(text), sep="|", dtype={"code": "string", "units": "Int64"},
                    na_values=["pending"])
display(stock)
print(stock.dtypes)

# `StringIO` lets a short string behave like a file. The separator is a vertical bar, the code is text and the capital I in `Int64` permits missing whole numbers. For a file with no heading use `header=None` and supply `names=[...]`. For a quick inspection of a large source use `nrows=100`. Check the file path with `Path.cwd()` if Python cannot locate a local file.
# ## 04 · Navigate by label and position
#
# Start with the columns. A single name returns a Series. A list of names returns a DataFrame even if the list contains just one name. The output shape matters when another library expects a rectangle of predictors.

# %%
one = sales["qty"]
two_d = sales[["qty"]]
print(type(one).__name__, one.shape, type(two_d).__name__, two_d.shape)
display(sales[["qty", "item"]].head(3))

# We need row labels that do not look like positions. Give every line a unique identifier. Keep the order column because more than one line can belong to a receipt.

# %%
lines = sales.copy()
lines.insert(0, "line", [f"L{i}" for i in range(11, 21)])
lines = lines.set_index("line")
assert lines.index.is_unique
display(lines.head(5))
print(lines.index.is_unique, sales["order"].is_unique)

# Read the expression inside square brackets as **rows first, columns second**. A colon on its own takes everything along that dimension. A list picks individual labels in the order you supply.

# %%
display(lines.loc["L12":"L14", "item":"price"])
display(lines.iloc[1:4, 1:4])
print("One cell", lines.at["L12", "price"], lines.iat[1, 3])

# Both selections return Wrap, Cold brew and Chai. With `loc`, the stop label L14 is included on this ordered index. With `iloc`, the stop position 4 is excluded. Positions start at zero. Columns 1, 2 and 3 are item, qty and price. The leading index has no column position.
#
# ### Four variations to predict before running

# %%
display(lines.loc[["L15", "L11"], ["price", "item"]])
display(lines.iloc[-2:, :3])
display(lines.iloc[::2, [1, 2]])
display(lines.iloc[::-1, :2].head(3))

# The first asks for two specific lines in a new order. A negative start counts from the end. A third slice component is the step, so `::2` takes every second line starting at position zero. A step of −1 walks backwards. `at` and `iat` work well when you want exactly one scalar.
#
# ### What changes after sorting?

# %%
ranked = lines.sort_values("qty", ascending=False, kind="stable")
display(ranked.iloc[:3, :3])
print("Position zero", ranked.index[0], "Original L11 quantity", ranked.loc["L11", "qty"])
display(ranked.reset_index().head(2))

# Line L14 moves to the top. Its label travels with it. `reset_index()` brings the old labels back as a column and creates a fresh sequence of row labels. Add `drop=True` only when you can afford to lose the old index. After sorting by quantity, a slice between two labels follows their current order. Use an explicit condition for a range of values.
#
# **Common trap.** On a fresh table `sales.loc[:2]` gives three lines, while `sales.iloc[:2]` gives two. That accidental resemblance between labels and positions disappears when you sort, filter or choose your own index.
# ## 05 · Filter rows with conditions
#
# Suppose the chef wants every line containing at least three units of a drink. Translate the sentence into two questions. Is the quantity at least three? Is the product in our list of drinks? Each comparison produces a Series of True and False values, called a mask.

# %%
large = lines["qty"].ge(3)
drink = lines["item"].isin(["Chai", "Cold brew"])
display(pd.DataFrame({"large": large, "drink": drink, "keep": large & drink}))
display(lines.loc[large & drink, ["order", "item", "qty"]])

# Use `&` when both conditions must hold, `|` when either will do and `~` to reverse a mask. Put parentheses around comparisons before combining them. Python’s `and` asks for one truth value for the entire Series. Pandas needs one answer per row.

# %%
selected = lines.loc[(lines["qty"] >= 3) & (lines["price"] <= 100)]
print("Selected lines", len(selected))
display(lines.loc[~drink | lines["qty"].between(1, 2), ["item", "qty"]])
limit = 3
display(lines.query("qty >= @limit and price <= 100")[["item", "qty"]])

# `between(1, 2)` includes both ends by default. The query string has its own expression syntax. The @ tells it to look up a Python variable. For a column name containing spaces, use backticks inside a query or rename the column first. Build queries from expressions you control.
#
# **Your turn.** Find wraps from receipts 104 through 108 with more than one unit. Write the condition before looking below.

# %%
match = lines["order"].between(104, 108) & lines["item"].eq("Wrap") & (lines["qty"] > 1)
display(lines.loc[match, ["order", "qty"]])
assert lines.loc[match, "qty"].sum() == 6

# Receipts 104 and 107 contribute four and two wraps. A useful habit is to check a filter against a count or total that you can calculate independently.
# ## 06 · Sort, rank and find distinct values
#
# A manager asks for “the top three”. First clarify whether the manager means three order lines, three receipts or three products. Sorting the raw table gives lines. Combining receipt totals first can change the answer.

# %%
display(lines.sort_values(["qty", "price"], ascending=[False, True]).head(4))
display(lines.nlargest(3, "qty", keep="all")[["item", "qty"]])
display(lines.nsmallest(2, "price")[["item", "price"]])

# When quantities tie, the first example puts the lower price first. The second keeps ties at the boundary. The third cuts the result off after two lines even though other chais cost the same. A tie rule can determine who appears on a shortlist.

# %%
print(lines["item"].unique())
display(lines["item"].value_counts().rename("lines"))
display(lines["item"].value_counts(normalize=True).mul(100).rename("line_share_pct"))
display(lines["qty"].rank(method="dense", ascending=False).rename("quantity_rank"))

# Four of ten lines are chai, so its line share is 40%. Its unit share is 15 of 28, about 53.6%. A frequency table counts appearances. It knows nothing about quantities unless we explicitly add them. Dense ranking gives tied values the same rank and advances by one for the next different value.
#
# **Session check.** Rebuild the first three rows from a dictionary, isolate receipt 101 and prove that its total is four units. Then sort by quantity and explain why asking for the first two positions is an unreliable way to recover that receipt.
# ## 07 · Calculate new columns and change values safely
#
# Start with one known answer. The first customer buys three cups at ₹30 each. The café collects ₹90 and spends ₹36 on ingredients. The line contributes ₹54 towards fixed costs and profit. We can write this calculation once for every row because the quantity and price columns share the same row index.

# %%
ledger = lines.copy()
ledger["revenue"] = ledger["qty"] * ledger["price"]
ledger["expense"] = ledger["qty"] * ledger["cost"]
ledger["contribution"] = ledger["revenue"] - ledger["expense"]
display(ledger[["item", "qty", "revenue", "expense", "contribution"]].head(4))
assert ledger.at["L11", "contribution"] == 54

# This is a **vectorised** calculation. You describe how whole columns interact. Each result belongs to the corresponding line. Multiplying the sum of quantities by the sum of prices would also pair a chai quantity with wrap prices.
#
# ### Test a change while preserving the original
#
# Suppose the supplier raises cold brew cost to ₹50. A tempting mistake is to change the cost column and then read yesterday’s contribution column. Pandas stores the results of calculations. It does not maintain a live spreadsheet formula.

# %%
trial = ledger.copy()
trial.loc[trial["item"].eq("Cold brew"), "cost"] = 50
trial["expense"] = trial["qty"] * trial["cost"]
trial["contribution"] = trial["revenue"] - trial["expense"]
display(pd.DataFrame({"original": ledger["contribution"], "revised": trial["contribution"]})
        .loc[ledger["item"].eq("Cold brew")])

# The six cold brews now cost an extra ₹10 each. The difference across the three lines must be ₹60. Write both the selection and the destination column in a single `.loc[rows, column]` assignment. A two-stage expression such as `trial[mask]["cost"] = 50` can target a temporary object.
#
# ### Add, rename, reorder and remove

# %%
report = (ledger.assign(prep=lambda t: t["qty"] * t["minutes"])
          .rename(columns={"prep": "prep_min"})
          .drop(columns=["expense"]))
display(report.reindex(columns=["item", "prep_min", "contribution"]).head(3))
print("Original still has expense?", "expense" in ledger.columns)

# The dot at the start of each continuation line calls a method on the previous result. A **lambda** is a short function. Here its argument `t` is the entire table at that stage. `assign` returns a new table. `drop(columns=...)` removes columns and `drop(index=["L11"])` would remove a row. A misspelt name passed to `reindex` can create an empty column. Use a list inside double brackets when a missing name should produce an error.
# ## 08 · Standardise text and convert types
#
# A second cashier enters prices with currency signs. Some names have extra spaces and one quantity is written as a word. Keep the raw submission and create a cleaned copy alongside it.

# %%
raw = pd.DataFrame({
    " Product ": [" chai ", "WRAP", "Cold  Brew", "chai", "WRAP"],
    "units": ["3", "1", "two", None, "1"],
    "quoted": ["₹30", "₹120", "₹100", "₹1,200", "₹120"]
})
clean = raw.copy()
clean.columns = clean.columns.str.strip().str.lower()
clean["product"] = (clean["product"].str.strip().str.lower()
                    .str.replace(r"\s+", " ", regex=True))
money = clean["quoted"].str.replace(r"[₹,]", "", regex=True)
clean["price"] = pd.to_numeric(money, errors="coerce")
clean["qty"] = pd.to_numeric(clean["units"], errors="coerce").astype("Int64")
display(clean)

# The `.str` accessor applies a text operation to each value. The pattern `\s+` matches one or more whitespace characters. The brackets in `[₹,]` mean either the currency sign or the comma. This parsing rule assumes commas separate thousands. A different currency convention needs a different rule.
#
# `errors="coerce"` converts unreadable numbers to missing values. It is useful only if we check what was lost. The original blank and the failed conversion of “two” now look the same in the numeric output.

# %%
failed = clean["units"].notna() & clean["qty"].isna()
display(clean.loc[failed, ["product", "units"]])
display(clean.loc[clean["product"].str.contains("brew", na=False)])
print("Total after an unchecked conversion", clean["qty"].sum())

# The sum skips unknown values. A printed number can therefore look complete even when it leaves out sales. Verify the word with the cashier before recording a correction. A parseable ₹1,200 for chai also deserves a question even though conversion succeeded.

# %%
clean["units"] = clean["units"].replace({"two": "2"})
clean["qty"] = pd.to_numeric(clean["units"]).astype("Int64")
clean["category"] = clean["product"].map({"chai": "drink", "wrap": "food", "cold brew": "drink"})
clean["display"] = clean["product"].apply(lambda name: name.capitalize())
display(clean[["display", "category", "qty", "price"]])

# Use `replace` to change known values and leave the others alone. Dictionary `map` gives missing results for keys it cannot find. A Series `apply` can call a custom function for each value. Here `.str.capitalize()` is a simpler choice. For a DataFrame, `apply` operates on columns by default or on rows with `axis=1`. Prefer direct arithmetic when a formula already works on whole columns.
# ## 09 · Handle missing values and duplicates
#
# “Missing” can mean unknown, inapplicable, not collected, or absent because an import failed. The appropriate response depends on which explanation fits the source. Start with an audit.

# %%
audit = pd.DataFrame({"missing": clean.isna().sum(),
                      "percent": clean.isna().mean().mul(100),
                      "type": clean.dtypes.astype(str)})
display(audit)
display(clean.loc[clean.isna().any(axis=1)])
print("All lines", len(clean), "Known quantities", clean["qty"].count())

# A True value behaves like one in a mean, so the mean of the missingness mask is the missing fraction. The two incomplete fields occur on the same row. Adding the missing counts would overstate how many rows are affected.

# %%
complete = clean.dropna(subset=["qty"])
estimate = clean["qty"].astype("Float64").fillna(clean["qty"].median())
display(pd.DataFrame({"observed": clean["qty"], "estimated": estimate,
                      "was_missing": clean["qty"].isna()}))
print("Rows with known quantity", len(complete))
print("Strict total", clean["qty"].sum(min_count=len(clean)))

# A median fill can be useful for a sensitivity comparison. Here the median is 1.5, which cannot be a whole unit. The example converts to a decimal representation for a hypothetical estimate because the nullable integer type rejects that fraction. For an actual cash reconciliation, recover the receipt or mark the total incomplete. A zero fill would assert that no units were sold.
#
# ### Duplicated content versus duplicated identity
#
# Two customers can buy identical products. A duplicated receipt line identifier is stronger evidence of a repeated import. We will deliberately import one line twice.

# %%
batch = ledger.reset_index()
twice = pd.concat([batch, batch.iloc[[0]]], ignore_index=True)
duplicates = twice.duplicated(subset=["line"], keep=False)
display(twice.loc[duplicates, ["line", "order", "item", "revenue"]])
print("Extra revenue", twice["revenue"].sum() - batch["revenue"].sum())
fixed = twice.drop_duplicates(subset=["line"], keep="first")
assert fixed.equals(batch)

# `keep=False` shows every occurrence for review. We can safely keep the first copy here because we created the duplicate and verified identical values. If a later record has a different quantity, find out whether it is a correction. Dropping repeated order numbers would delete the wrap from receipt 101 and reduce revenue by ₹120.
# ## 10 · Describe a distribution
#
# The owner asks what a “normal” sale looks like. Choose the variable and unit of observation first. Quantity per line measures preparation batches. Rupees per receipt measure spending per visit. We start with the ten quantities.

# %%
q = ledger["qty"]
print("Ordered quantities", q.sort_values().tolist())
display(ledger[["qty", "price", "revenue", "contribution"]].describe().round(2).T)
display(ledger["item"].astype("category").describe())

# The `.T` transposes rows and columns so that each measured variable occupies a row. Read the quantity row from left to right.
#
# | Statistic | Meaning for the café |
# |---|---|
# | count | Ten lines have a known quantity |
# | mean | 28 units divided by ten lines gives 2.8 |
# | std | Sample standard deviation measures spread around the mean in units |
# | min and max | The smallest and largest batches contain one and five units |
# | 25%, 50%, 75% | The lower quartile, median and upper quartile are 2, 3 and 3.75 |
#
# The median is the midpoint of the fifth and sixth values when ten values are sorted. Both are three. For the upper quartile pandas can interpolate between observed values. A quartile of 3.75 describes a position in the distribution. Nobody ordered three quarters of a drink.

# %%
print("Mean", q.mean(), "Median", q.median(), "Modes", q.mode().tolist())
print("Range", q.max() - q.min(), "Variance", round(q.var(), 3))
print("Sample SD", round(q.std(), 3), "Population SD", round(q.std(ddof=0), 3))
iqr = q.quantile(.75) - q.quantile(.25)
print("IQR", iqr, "90th percentile", q.quantile(.9))
display(ledger[["revenue", "expense"]].agg(["sum", "mean", "median", "max"]))

# The mode is the most frequent value. There can be ties, so pandas returns a Series. Variance averages squared departures with a divisor of n − 1 for the usual sample estimate. Taking its square root gives standard deviation in the original units. When describing these ten lines as the complete population of interest, use `ddof=0` for a divisor of n. The interquartile range spans the middle half of the distribution.
#
# ### How much does an unusual observation matter?

# %%
stress = pd.concat([q, pd.Series([50], index=["event"])])
display(pd.DataFrame({"ordinary": q.agg(["mean", "median", "std"]),
                      "with_event": stress.agg(["mean", "median", "std"])}).round(2))
display(ledger[["qty", "price", "revenue", "contribution"]].corr().round(2))

# A catering event raises the mean sharply while the median remains three. Keep the event if you are planning total inventory for an event week. Consider reporting it separately when staffing an ordinary counter. An extreme value can be an important customer.
#
# Correlation measures the direction and strength of a linear association on a scale from −1 to +1. Both revenue and contribution contain quantity in their formulas. A strong association between them is partly mechanical. It cannot establish that raising prices will increase demand. Compare a scatter plot and examine the formula before offering a causal explanation.
# ## 11 · Combine tables without inventing sales
#
# A daily sales file arrives in two batches. A separate lookup table records the station responsible for each product. These are two different operations. Stack observations with `concat`. Match attributes using a shared key with `merge`.

# %%
early, late = ledger.iloc[:4], ledger.iloc[4:]
rebuilt = pd.concat([early, late], axis=0, verify_integrity=True)
assert rebuilt.equals(ledger)
paired = pd.concat([early["qty"], early["price"].iloc[::-1]], axis=1)
display(paired)

# `axis=0` extends the row index. `verify_integrity=True` rejects overlapping line labels here. `axis=1` places columns next to one another, aligning on the index. Even with prices in reverse order, the correct prices return to their lines.
#
# ### Examine four joins on two small lists

# %%
stations = pd.DataFrame({"item": ["Chai", "Wrap", "Soup"],
                         "station": ["Bar", "Grill", "Stove"]})
sold = ledger[["item"]].drop_duplicates()
for how in ["inner", "left", "right", "outer"]:
    joined = sold.merge(stations, how=how, on="item", indicator=True)
    print(how, sorted(joined["item"].tolist()))
display(sold.merge(stations, on="item", how="outer", indicator=True))

# An inner join keeps only matches. A left join preserves every sold product. A right join preserves every listed station product. An outer join displays the union. Cold brew is missing from the lookup. Soup appears there without a sale. These are different issues and the indicator column tells you which is which.

# %%
stations.loc[len(stations)] = ["Cold brew", "Bar"]
joined = batch.merge(stations, how="left", on="item", validate="many_to_one", indicator=True)
assert joined["_merge"].eq("both").all()
assert len(joined) == len(batch)
assert joined["revenue"].sum() == batch["revenue"].sum()
display(joined[["line", "item", "station", "_merge"]].head(4))

# Many sales lines may refer to one product. A product must have at most one station in this lookup. That is what `many_to_one` checks. It will not catch an unmatched product on its own, so we also check the indicator.

# %%
bad_lookup = pd.concat([stations, stations.iloc[[0]]], ignore_index=True)
inflated = batch.merge(bad_lookup, on="item", how="left")
print("Lines after a broken join", len(inflated))
print("Excess revenue", inflated["revenue"].sum() - batch["revenue"].sum())
try:
    batch.merge(bad_lookup, on="item", validate="many_to_one")
except pd.errors.MergeError:
    print("Stopped. A product has more than one lookup row.")

# Each of the four chai lines found two matches. The report now claims ₹450 in additional revenue without a single extra drink. Check missing keys too. Pandas can match null keys on both sides of a merge. Resolve those before relying on the result.
# ## 12 · Work with dates and time windows
#
# The original café file has no dates. We will create a separate simulated daily series to learn time operations. One day is absent. Treating that day as a zero would assume the café was open and sold nothing.

# %%
daily = pd.DataFrame({"date": ["01/07/2026", "02/07/2026", "04/07/2026", "05/07/2026",
                               "06/07/2026", "07/07/2026", "08/07/2026"],
                      "cups": [20, 22, 28, 30, 26, 24, 32]})
daily["date"] = pd.to_datetime(daily["date"], format="%d/%m/%Y")
daily["day"] = daily["date"].dt.day_name()
calendar = daily.set_index("date").sort_index().asfreq("D")
display(calendar)

# The explicit format says day first. Without it, July 1 could be read as January 7. The `.dt` accessor extracts parts of a date, such as the month, weekday or year. A sorted date index makes slicing by calendar labels convenient. `asfreq("D")` adds a position for every day between the first and last dates.

# %%
cups = calendar["cups"]
calendar["previous"] = cups.shift(1)
calendar["change"] = cups.diff()
calendar["prior_3"] = cups.shift(1).rolling(3, min_periods=3).mean()
display(calendar.loc["2026-07-04":"2026-07-08"])
display(cups.resample("W-SUN").agg(["sum", "count"]))

# On 7 July the available previous three days are 28, 30 and 26. Their mean is 28. Shifting first excludes the day being predicted. Earlier windows remain empty when any of the three observations is missing. Weekly totals have different numbers of recorded days, so compare their counts before claiming a trend.
#
# **Checkpoint.** For a retrospective display, `cups.interpolate(method="time")` places 25 between 22 and 28. Would that be available for a forecast made on the morning of July 3? No. The value on July 4 would still be in the future. Passengers ordered by ID have no equivalent time relationship, an important distinction for the second case.
# ## 13 · Group and aggregate at the right level
#
# Return to the menu decision. We need one row per product. Imagine separating the paper receipts into three piles, adding the numbers in each pile and writing one summary line per pile. Pandas calls this split, apply and combine. Creating the group object only defines the piles. Choose a calculation to produce a report.

# %%
groups = ledger.groupby("item", sort=False)
print("Groups", groups.ngroups)
display(groups.get_group("Wrap")[["qty", "revenue", "expense", "contribution"]])
display(groups["qty"].sum())

# Wrap quantities are 1, 4 and 2. Multiplying seven by ₹120 yields ₹840 in revenue. The seven wraps cost ₹525 to make. Use these hand calculations to verify the next table.
#
# ### Named aggregation
#
# Each keyword on the left names an output column. Inside each pair, the first value chooses the input and the second chooses the calculation. Select the function according to what the column measures.

# %%
menu = groups.agg(
    line_count=("qty", "size"),
    receipts=("order", "nunique"),
    units=("qty", "sum"),
    sales_inr=("revenue", "sum"),
    cost_inr=("expense", "sum"),
    contribution=("contribution", "sum")
)
menu["margin_pct"] = 100 * menu["contribution"] / menu["sales_inr"]
display(menu.round(2))
assert menu["units"].sum() == 28
assert menu["sales_inr"].sum() == ledger["revenue"].sum() == 1890
assert menu["contribution"].sum() == ledger["contribution"].sum() == 945

# The product receipt counts add to ten, although only nine orders exist. Order 101 belongs to two product groups. Distinct counts for overlapping groups are not additive. Revenue is additive because each sale line belongs to just one product.
#
# `size` counts rows, `count` counts nonmissing values in a chosen field and `nunique` counts distinct observed values. If grouping keys themselves can be missing, compare the default with `groupby("item", dropna=False)`. Otherwise the total may shrink when an unnamed product disappears.

# %%
receipts = ledger.groupby("order", as_index=False).agg(
    total=("revenue", "sum"), units=("qty", "sum"))
display(receipts)
print("Average line", ledger["revenue"].mean(), "Average bill", receipts["total"].mean())

# The average bill is ₹210 because 1,890 is divided by nine. The average line is ₹189. Decide which value belongs on a dashboard labelled “spend per visit” and state the assumption that one receipt represents one visit.
# ## 14 · Compare each observation with its group
#
# A summary reduces ten lines to three products. Sometimes we need the group result repeated beside every original line. For example, how much of its entire receipt does each line represent? A receipt total has nine rows. Assigning that Series straight onto a table indexed L11 to L20 would align unrelated labels.

# %%
share = ledger[["order", "item", "revenue"]].copy()
share["bill"] = share.groupby("order")["revenue"].transform("sum")
share["bill_pct"] = 100 * share["revenue"] / share["bill"]
display(share.head(4).round(2))
assert np.allclose(share.groupby("order")["bill_pct"].sum(), 100)

# `transform` gives one result per input row. Both lines of order 101 receive its ₹210 bill. Chai accounts for 90 ÷ 210, about 42.86%. Repeating ₹210 on two rows is useful for division. Adding those repeated totals would double count that receipt.
#
# ### Keep whole groups or compare within them

# %%
multi = ledger.groupby("order").filter(lambda group: len(group) > 1)
display(multi[["order", "item", "qty"]])
relative = ledger[["item", "qty"]].copy()
relative["vs_average"] = relative["qty"] - groups["qty"].transform("mean")
relative["running_units"] = groups["qty"].cumsum()
display(relative.round(2))

# A group filter keeps every line belonging to a qualifying receipt. A row filter such as `qty > 1` would lose the wrap on receipt 101. Cumulative sums depend on row order. Here we assume the file follows the sequence of sales. Sort by a reliable timestamp first in a real register.
#
# ### Choose a denominator

# %%
discount = pd.DataFrame({"qty": [2, 1], "price": [100, 70]})
print("Mean line price", discount["price"].mean())
print("Price per unit", (discount["qty"] * discount["price"]).sum() / discount["qty"].sum())

# Two full-price cups and one discounted cup bring in ₹270. The effective price is ₹90. The unweighted average of ₹85 gives each line equal influence even though the first represents twice as many cups. The same issue arises when averaging branch conversion rates or percentages from different sample sizes.
# ## 15 · Reshape a report for another audience
#
# The analyst likes a long ledger. The kitchen wants products across the top and receipts down the side. A pivot moves the values into a grid. Before pivoting, ask whether each intersection has one value or several.

# %%
grid = ledger.pivot(index="order", columns="item", values="qty")
display(grid.head(4))
display(grid.fillna(0).astype(int).head(4))

# An empty cell now means that a product was absent from a receipt. That interpretation is justified because the original quantities are complete. A simple pivot requires one record per pair of keys. If the till recorded two lines of chai on one receipt, you would have to specify how to combine them.

# %%
by_station = joined.pivot_table(index="order", columns="station", values="revenue",
                                 aggfunc="sum", fill_value=0, margins=True, margins_name="Total")
display(by_station)
display(pd.crosstab(joined["station"], joined["item"], margins=True))

# The first table adds rupees. The cross-tabulation counts lines. An unqualified pivot table uses a mean, which would be misleading for total sales. Always spell out the aggregation when a decision depends on it.
#
# ### Return to long form

# %%
tidy = (grid.reset_index().melt(id_vars="order", var_name="item", value_name="qty")
        .dropna(subset=["qty"]).sort_values(["order", "item"]))
tidy["qty"] = tidy["qty"].astype(int)
display(tidy.head())
assert tidy["qty"].sum() == ledger["qty"].sum()

# `melt` holds the identifier fixed and converts column headings into values. It restores product quantities in this example. It cannot recover a lost line identifier or split a combined total into its original transactions.
#
# ### Work with a hierarchical index

# %%
pairs = joined.groupby(["station", "item"])["revenue"].sum()
display(pairs)
display(pairs.loc["Bar"])
display(pairs.unstack("item", fill_value=0))

# An index with several levels is a MultiIndex. Selecting Bar removes the outer level and leaves two products. `unstack` moves one index level into columns. `stack` moves a column level into the row index. Use `reset_index()` to return group labels to ordinary columns for a flat export.
# ## 16 · Visualise the three different winners
#
# Start with the comparison the reader needs to make. Sales volume is measured in units. Revenue and contribution are measured in rupees. A single axis would put small unit counts beside large currency values and hide the volume differences. Draw three panels with separate, labelled scales while keeping the item order fixed.

# %%
plt.rcParams.update({"figure.dpi": 110, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
for ax, col, label in zip(axes, ["units", "sales_inr", "contribution"],
                          ["Units sold", "Revenue (INR)", "Contribution (INR)"]):
    values = menu[col]
    colors = ["#006b62" if v == values.max() else "#b9c8dd" for v in values]
    bars = ax.barh(values.index, values, color=colors)
    ax.bar_label(bars, padding=3)
    ax.set_xlim(0, values.max() * 1.3)
    ax.set_title(label, loc="left", weight="bold")
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
plt.show()

# Read the highlighted bar in each panel. Chai leads on units, wraps on revenue and cold brew on contribution. Compare lengths within a panel. The separate scales mean a bar in one panel cannot be measured against the length of a bar in another.
#
# ### A quicker chart for exploration
#
# Pandas can also plot a Series directly. The result is a Matplotlib Axes object. Keep that object to add a label, draw a reference line or save the figure.

# %%
ax = receipts["total"].plot.hist(bins=[0, 100, 200, 300, 400, 500],
                                 color="#354a91", edgecolor="white", figsize=(7, 3))
ax.axvline(receipts["total"].median(), color="#b54c12", lw=2, label="Median bill")
ax.set(xlabel="Bill amount (INR)", ylabel="Receipts", title="How large are the nine bills?")
ax.legend()
plt.tight_layout()
plt.show()

# A histogram groups a continuous measurement into ranges. A bar chart compares named categories. Try a different set of bin edges. With nine receipts, the apparent pattern can change substantially. Report the sample size and inspect the original values before making general claims.
# ## 17 · Test the recommendation under a constraint
#
# Historical contribution tells us what happened at the quantities sold. To decide what to promote tomorrow, we must also estimate what the café could make and sell. First ask how sensitive the historical ranking is to ingredient cost.

# %%
cost_grid = pd.DataFrame({"cost": [40, 45, 47.5, 50, 55]})
cost_grid["cold_brew"] = 6 * (100 - cost_grid["cost"])
cost_grid["wrap"] = menu.at["Wrap", "contribution"]
cost_grid["difference"] = cost_grid["cold_brew"] - cost_grid["wrap"]
display(cost_grid)

# At ₹47.50, six cold brews contribute ₹315, tying the wraps. Solve 6 × (100 − cost) = 315 by dividing both sides by six and subtracting 52.50 from 100. At ₹50 wraps lead the fixed-volume comparison by ₹15.
#
# ### Add the kitchen and customer constraints
#
# Assume one worker, sequential preparation, twelve spare minutes and enough ingredients. Keep the per-unit prices and costs from the original ledger. Before taking one row as a product specification, check that each product has only one price, cost and preparation time in this file.

# %%
specs = ["price", "cost", "minutes"]
assert groups[specs].nunique().eq(1).all().all()
plan = groups[specs].first().copy()
plan["capacity"] = 12 // plan["minutes"]
plan["demand"] = pd.Series({"Chai": 8, "Wrap": 4, "Cold brew": 2})
plan["possible"] = plan[["capacity", "demand"]].min(axis=1)
plan["extra"] = plan["possible"] * (plan["price"] - plan["cost"])
display(plan)
print("Choice under these assumptions", plan["extra"].idxmax())

# Integer floor division counts whole items. Twelve minutes can produce twelve chais, three wraps or six cold brews. With the assumed buyers we sell eight, three or two. Contributions are ₹144, ₹135 and ₹120. Chai now leads. The demand column is a scenario that we invented, separate from observed sales.
#
# **In pairs.** One partner represents the chef and chooses the board. The other represents the owner and challenges the demand forecast. What is the smallest whole number of cold brew buyers that overturns the result? Three buyers yield ₹180. Explain how you could test that assumption on comparable lunch periods and measure total contribution, including sales displaced from other products.
# ## 18 · Export a report and verify it
#
# A manager wants one file for a spreadsheet and another for a script. Give the product index a regular column so the exported format has an explicit item field. We use in-memory files first. This lets you repeat the exercise without overwriting an earlier submission.

# %%
export = menu.reset_index().round(2)
csv_text = export.to_csv(index=False)
print(csv_text)
back = pd.read_csv(StringIO(csv_text))
pd.testing.assert_frame_equal(back, export, check_dtype=False)

# `index=False` suppresses the temporary row numbers. If you omit `reset_index()` on the grouped table and also suppress the index, you lose the product names. The assertion checks the exported values and their order. We allow type inference to differ on reloading a text file. Verify identifier types separately when leading zeros matter.
#
# ### Excel and JSON

# %%
book = BytesIO()
with pd.ExcelWriter(book, engine="openpyxl") as writer:
    export.to_excel(writer, sheet_name="Menu", index=False)
    receipts.to_excel(writer, sheet_name="Bills", index=False)
book.seek(0)
check = pd.read_excel(book, sheet_name="Bills", engine="openpyxl")
print("Bills in workbook", len(check), "Revenue", check["total"].sum())
json_text = export.to_json(orient="records")
display(pd.read_json(StringIO(json_text), orient="records").head(2))

# The Excel writer finishes the workbook when the indented block ends. `seek(0)` rewinds the in-memory file for reading. JSON records describe each row as a set of named fields. They are convenient when exchanging data with an application.
#
# To save a new report locally, change the flag below in your own copy. Exclusive creation protects an existing report from accidental replacement.

# %%
save_report = False
if save_report:
    export.to_csv("cafe_summary.csv", index=False, mode="x")
    with open("cafe_report.xlsx", "xb") as output:
        output.write(book.getvalue())
print("Ready to deliver", len(export), "products")

# **Manager’s note.** “Cold brew contributed ₹360 in the observed period. For tomorrow’s twelve-minute opening, I would feature chai if only two additional cold brew buyers arrive. A third changes the decision. I would compare total contribution across randomly assigned display periods.” Keep the condition with the recommendation when copying it into a report.
# ## 19 · Transfer lab — investigate 891 passenger records
#
# A museum is preparing a caption comparing passenger classes. The curator has two questions. Which class recorded the largest number of survivors? Which recorded the highest survival rate? Before calculating either one, decide what a row represents and how you would verify the denominator.
#
# This is the [original MLPA Titanic exercise file](https://github.com/mlclassroom/MLPA/tree/main/2-Intro%20to%20Python%20for%20Data%20Science/2.8%20PANDAS%20Exercise). It contains a subset of passenger records. Limit conclusions to these records. The café used fictional figures. Here each row concerns a person, so present aggregate results with care.

# %%
ship_url = "https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/data/titanic.csv"
ship_file = Path("data/titanic.csv")
if not ship_file.exists():
    ship_file = Path("../..") / ship_file
ship = pd.read_csv(ship_file if ship_file.exists() else ship_url)
print(ship.shape, "Distinct IDs", ship["PassengerId"].nunique())
print(ship.columns.tolist())
display(ship[["PassengerId", "Survived", "Pclass", "Age", "Fare", "Embarked"]].head())
assert ship["PassengerId"].is_unique and ship["PassengerId"].notna().all()
assert ship["Survived"].isin([0, 1]).all()

# | Columns | Interpretation |
# |---|---|
# | PassengerId, Name, Ticket, Cabin | Identifiers or descriptive text. A ticket may cover several passengers |
# | Survived | 1 indicates survival, 0 indicates death |
# | Pclass | 1, 2 or 3. These are class codes, with an order but no measured spacing |
# | Sex, Age | Recorded sex category and age in years, including fractional ages |
# | SibSp, Parch | Numbers of siblings or spouses and parents or children aboard |
# | Fare, Embarked | Recorded fare and embarkation port. C, Q and S stand for Cherbourg, Queenstown and Southampton |
#
# ### Try the original selection tasks first
#
# Find passengers older than 30, women travelling in first class, and passengers under 20 who boarded at Cherbourg. For each selection, say whether an unknown age affects membership. Use only the fields needed in the displayed result.

# %%
view = ["PassengerId", "Age", "Pclass", "Embarked"]
older = ship["Age"].gt(30)
first = ship["Pclass"].eq(1) & ship["Sex"].eq("female")
young_c = ship["Embarked"].eq("C") & ship["Age"].lt(20)
print("Over 30", older.sum(), "Female in first class", first.sum(), "Under 20 from C", young_c.sum())
display(ship.loc[young_c, view].head())
display(ship.iloc[:10, [0, 1, 2]].tail(3))

# There are 94 female passengers in first class and 29 known passengers under 20 from Cherbourg. A missing age cannot establish that someone is under 20. The count of 29 therefore describes confirmed matches. The last selection takes ten rows and then displays the last three of that selection.
# ## 20 · Decide what to do about missing ages
#
# How many people would be left if we simply dropped any record with a missing field? Predict the answer before running the next cell. Which missing field would cause the largest loss?

# %%
missing = pd.DataFrame({"missing": ship.isna().sum(), "pct": 100 * ship.isna().mean()})
display(missing.loc[missing["missing"].gt(0)].round(1))
print("Complete on every field", len(ship.dropna()))
print("Complete on class and outcome", len(ship.dropna(subset=["Pclass", "Survived"])))
age_audit = ship.groupby("Pclass").agg(rows=("Age", "size"), known=("Age", "count"),
                                       median=("Age", "median"))
age_audit["missing_pct"] = 100 * (1 - age_audit["known"] / age_audit["rows"])
display(age_audit.round(1))

# Cabin is absent for 687 people and age for 177. Dropping every incomplete row would keep only 183 passengers. All 891 can contribute to the class and survival comparison. Age is missing more often in third class than in the other two. Restricting the analysis to known ages changes the mix of classes.
#
# ### Compare reasonable treatments without overwriting observations

# %%
people = ship.copy()
people["age_missing"] = people["Age"].isna()
people["age_global"] = people["Age"].fillna(people["Age"].median())
typical = people.groupby("Pclass")["Age"].transform("median")
people["age_by_class"] = people["Age"].fillna(typical)
people["cabin_status"] = people["Cabin"].fillna("Unknown")
ports = people.dropna(subset=["Embarked"])
display(people.loc[people["age_missing"], ["Pclass", "Age", "age_global", "age_by_class"]].head(6))
print("Port analysis", len(ports), "Class analysis", len(people))

# The global median assigns 28 to every missing age. Class medians assign 37, 29 or 24. Both methods create artificial concentrations. Neither recovers a passenger’s age. Use reported ages for the age chart and disclose the missing count. For prediction work, learn imputation values from training rows alone and reuse them on validation and test rows.
#
# **Why avoid interpolation here?** Adjacent passenger IDs do not represent successive observations of the same changing quantity. Averaging the ages on neighbouring lines assumes a relationship we have no reason to expect. The café’s date series had an actual time order.
# ## 21 · Engineer features and compare groups
#
# Create one field representing the number of people in a recorded family party. Include the passenger by adding one. A person with no listed relatives might still travel with friends, so name the indicator carefully.

# %%
people["family_size"] = people["SibSp"] + people["Parch"] + 1
people["no_listed_family"] = people["family_size"].eq(1)
people["under_18"] = people["Age"].astype("Float64").lt(18)
people["age_band"] = pd.cut(people["Age"], bins=[0, 18, 35, 60, np.inf],
                             right=False, labels=["Under 18", "18–34", "35–59", "60+"])
display(people["under_18"].value_counts(dropna=False))
display(people["age_band"].value_counts(sort=False, dropna=False))

# Converting to nullable `Float64` preserves an unknown result in the comparison. There are 113 confirmed passengers below 18 and 177 unknown ages. Treating unknown ages as adults would distort a child-versus-adult comparison. With `right=False`, a person exactly 18 joins the second interval.
#
# ### Prepare categories for a model

# %%
port_flags = pd.get_dummies(people["Embarked"].fillna("Unknown"), prefix="port", dtype=int)
display(port_flags.head())
assert port_flags.sum(axis=1).eq(1).all()
fare_groups = pd.qcut(people["Fare"], q=4, duplicates="drop")
display(fare_groups.value_counts(sort=False))

# One-hot encoding creates a separate indicator for each port. Assigning codes 1, 2 and 3 could suggest that one port lies numerically between two others. `cut` uses boundaries that you choose. `qcut` seeks groups of roughly equal size. Repeated fares can prevent equal counts or produce duplicate boundaries. Inspect the resulting intervals. For prediction, build the transformations consistently from training data.
#
# ### Counts and rates answer different questions

# %%
summary = people.groupby("Pclass").agg(
    passengers=("PassengerId", "size"), survivors=("Survived", "sum"),
    rate=("Survived", "mean"), median_fare=("Fare", "median"), max_fare=("Fare", "max"))
summary["rate_pct"] = summary["rate"] * 100
display(summary.round(2))
print("All passengers (%)", round(100 * people["Survived"].mean(), 2))
print("Equal weight per class (%)", round(summary["rate_pct"].mean(), 2))

# Adding zeros and ones counts survivors. Dividing that sum by the number of recorded outcomes gives the rate. In first class 136 of 216 survived, about 63%. In third class 119 of 491 survived, about 24%. The counts are much closer than the rates. The overall rate is 342 ÷ 891, about 38.4%. Giving each class equal weight answers a different question because class sizes differ.
#
# ### Look inside each class before writing the caption

# %%
breakdown = people.groupby(["Pclass", "Sex"]).agg(
    n=("Survived", "size"), survivors=("Survived", "sum"),
    rate=("Survived", "mean"), mean_age=("Age", "mean"), known_age=("Age", "count"))
display(breakdown.round(3))
rates = people.pivot_table(index="Pclass", columns="Sex", values="Survived", aggfunc="mean")
display((100 * rates).round(1))
display(pd.crosstab(ports["Embarked"], ports["Pclass"], margins=True))
display(people.pivot_table(index="Pclass", columns="Survived", values="Fare", aggfunc="mean").round(2))

# Among recorded first-class women, 91 of 94 survived. Among recorded third-class women, 72 of 144 survived. Always show the counts with the percentages. The mean age column uses fewer observations than the survival column in some rows. The port table contains 889 people because two embarkation values are missing.
#
# **Challenge.** Add embarkation port as a second row level in the rate pivot. Build a matching count table. Mark groups smaller than ten before interpreting a percentage.

# %%
cells = ports.groupby(["Pclass", "Embarked", "Sex"])["Survived"].agg(["size", "mean"])
cells["display_pct"] = cells["mean"].mul(100).where(cells["size"] >= 10)
display(cells[["size", "display_pct"]].unstack("Sex").round(1))

# A blank may be a suppressed estimate or an absent combination. Use the count next to it to distinguish these cases. Ten is an illustration of a reporting rule, with no guarantee of statistical precision.
# ## 22 · Match the graph to the question
#
# Show counts beside rates so a reader sees both the number of people and the denominator effect. Keep the same category order. Use the full percentage scale for the rate chart.

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for ax, field, title, ceiling in zip(axes, ["survivors", "rate_pct"],
                                      ["Survivors (people)", "Survival rate (%)"], [160, 100]):
    bars = ax.bar(["First", "Second", "Third"], summary[field], color="#354a91", width=.62)
    ax.bar_label(bars, fmt="%.1f" if field == "rate_pct" else "%.0f", padding=4)
    ax.set(ylim=(0, ceiling), title=title)
plt.show()

# Compare second and third class. Third has **more survivors** but a **lower survival rate**. That reversal is the strongest reason to show both charts. It is easy to miss when looking only at the first-class result.
#
# ### Inspect spread and unusual values
#
# The histogram uses confirmed ages. For the fare box plot, the central line is the median and the box spans the middle half of observations. The whiskers normally extend to the most extreme observed values within 1.5 interquartile ranges of the box. Points beyond the whiskers deserve investigation. They can be genuine high fares.

# %%
import seaborn as sns
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
sns.histplot(data=people.dropna(subset=["Age"]), x="Age", bins=16,
             color="#006b62", ax=axes[0])
axes[0].set(title="Recorded ages (714 people)", ylabel="People")
sns.boxplot(data=people, x="Pclass", y="Fare", hue="Survived",
            palette=["#9daec5", "#006b62"], ax=axes[1])
axes[1].set(title="Fare spread by class and outcome", xlabel="Passenger class")
axes[1].legend(title="Survived")
plt.show()

# Look for the cluster of high fares in first class. Check the median of about 60.29 against 8.05 in third class. A shared ticket may complicate per-person fare comparisons. These charts describe observed patterns and do not identify what caused a particular outcome.
#
# ### Explore several numeric variables together

# %%
sample = people[["Age", "Fare", "family_size"]].dropna().sample(180, random_state=42)
matrix = sns.pairplot(sample, corner=True, diag_kind="hist", height=2.1,
                      plot_kws={"alpha": .55, "s": 20, "color": "#354a91"},
                      diag_kws={"color": "#006b62"})
plt.show()

# Read the diagonal as three single-variable distributions. Each panel below it compares the variable named on the left with the one named at the bottom. Rows of dots appear because family size is a whole number. We sampled for readability. Compute report totals from the full relevant population.
# ## 23 · Independent assessment and reference
#
# ### Assignment A · A rush at the counter
#
# A sports event gives the café 18 minutes of spare preparation time. Expected extra buyers are 11 for chai, four for wraps and five for cold brew. The cold brew unit cost rises to ₹52. The menu board can feature one item. Work on a copy of the original product assumptions.
#
# 1. Build a new demand Series with product labels in a different order from the catalogue. Verify the alignment.
# 2. Calculate feasible units and extra contribution. Show all three alternatives in a table and chart.
# 3. Reduce cold brew demand by two buyers. Explain what changes.
# 4. Write a 60-word recommendation that distinguishes a forecast from a measured sale.

# %%
attempt = plan[["price", "cost", "minutes"]].copy()
attempt["buyers"] = pd.Series({"Wrap": 4, "Cold brew": 5, "Chai": 11})
attempt.loc["Cold brew", "cost"] = 52
assert attempt["buyers"].notna().all()
display(attempt)
# Complete capacity, units and contribution here before checking the walkthrough.

# ### Assignment B · Audit the museum caption
#
# The draft reads “Third class had more survivors than second class, so passengers in third class had a better chance of survival.” Prepare a corrected caption and a table with group sizes. Repeat the analysis after restricting the sample to passengers with reported ages. Explain whether the second calculation answers the original question. Export the result and read it back.

# %%
def outcome_table(frame):
    return frame.groupby("Pclass")["Survived"].agg(["size", "sum", "mean"])

all_rows = outcome_table(people)
known_ages = outcome_table(people.dropna(subset=["Age"]))
# Compare the two tables side by side. Name each set of columns.
print("Rows in the two populations", all_rows["size"].sum(), known_ages["size"].sum())

# **Assessment, 20 marks.** Award four for selecting the right rows and checking labels, four for correct calculations, four for a clear comparison chart and table, four for explaining the decision and its limitations, and four for a reproducible export with at least two checks.
#
# ### Worked solutions · open after attempting both tasks

# %%
def evaluate(frame, minutes):
    result = frame.copy()
    result["capacity"] = minutes // result["minutes"]
    result["units"] = result[["capacity", "buyers"]].min(axis=1)
    result["extra"] = result["units"] * (result["price"] - result["cost"])
    return result

base = evaluate(attempt, 18)
lower = attempt.copy()
lower.loc["Cold brew", "buyers"] -= 2
revised = evaluate(lower, 18)
compare = pd.DataFrame({"expected": base["extra"], "lower_demand": revised["extra"]})
display(base, compare)
assert compare.loc["Cold brew"].tolist() == [240, 144]
ax = compare.plot.barh(color=["#354a91", "#cf692d"], figsize=(7, 3.2))
ax.set(xlabel="Extra contribution (INR)", ylabel="", title="A change of two buyers changes the choice")
ax.legend(["Expected", "Two fewer cold brew buyers"])
plt.tight_layout()
plt.show()

# At five buyers cold brew contributes ₹240. Chai earns ₹198 and wraps ₹180. At three buyers cold brew falls to ₹144. Even four buyers generate only ₹192. I would feature cold brew if I expected at least five buyers and choose chai below that threshold, holding the other assumptions fixed.

# %%
comparison = pd.concat({"all": all_rows, "known_age": known_ages}, axis=1)
display(comparison.round(3))
flat = comparison.copy()
flat.columns = ["_".join(pair) for pair in flat.columns]
saved = flat.reset_index().to_csv(index=False)
restored = pd.read_csv(StringIO(saved))
assert restored["all_size"].sum() == 891
assert restored["all_sum"].sum() == 342
pd.testing.assert_frame_equal(restored.set_index("Pclass"), flat)
print("Report verified")

# The full records show 119 survivors among 491 third-class passengers and 87 among 184 second-class passengers. These correspond to roughly 24% and 47% respectively. Restricting the sample to known ages excludes 136 third-class passengers and 11 second-class passengers. It changes the comparison even though age is unnecessary for the original caption.
#
# ### Quick reference
#
# | I want to… | Starting expression | Check |
# |---|---|---|
# | Build from fields | `pd.DataFrame({"x": [1, 2]})` | Equal lengths |
# | Count rows and columns | `sales.shape` | What does one row mean? |
# | Retrieve one column as a table | `sales[["qty"]]` | Two dimensions |
# | Select named rows | `lines.loc["L11":"L13"]` | Stop label included |
# | Take three positions | `lines.iloc[0:3]` | Stop position excluded |
# | Select one scalar | `lines.at["L11", "qty"]` | Unique labels |
# | Filter several names | `sales["item"].isin(["Wrap", "Chai"])` | Inspect excluded values |
# | Find unknown values | `ship.isna().sum()` | Distinguish missing and zero |
# | Get frequencies | `ship["Age"].value_counts(dropna=False)` | Count blanks too |
# | Summarise measurements | `sales[["qty", "price"]].describe()` | Exclude identifiers |
# | Group and reduce | `ledger.groupby("item")["qty"].sum()` | Reconcile totals |
# | Repeat a group result | `groups["qty"].transform("sum")` | Same index as input |
# | Match attributes | `batch.merge(stations, on="item", validate="many_to_one")` | Choose join type explicitly |
# | Stack rows | `pd.concat([early, late])` | Verify unique line IDs |
# | Reshape | `grid.reset_index().melt(id_vars="order")` | Preserve identifiers |
# | Write a report | `export.to_csv(index=False)` | Reload and compare |
#
# ### When something breaks
#
# | Symptom | What to inspect first |
# |---|---|
# | KeyError | Print column names with `repr` to expose spaces. Check whether the field became the index |
# | IndexError | Compare the requested position with `len(frame)`. The final position is length minus one |
# | Ambiguous truth value | Combine parenthesised conditions with elementwise operators. Use `any()` or `all()` only for a single overall decision |
# | Unexpected blanks after assignment | Compare the source and destination indices. Match on a meaningful key |
# | More rows after a merge | Count matches per key on both sides and specify `validate` |
# | A total that looks too small | Inspect missing quantities, missing group keys and unmatched rows |
# | An old result remains on screen | Rerun dependent cells and test from a fresh kernel |
#
# **Exit test.** Can you explain why there are ten lines but nine receipts, why double brackets preserve a table, why the best product changes with demand, and why a sensible class comparison keeps passengers whose ages are unknown? If any answer feels uncertain, return to sections 04, 13, 17 and 20.
#
# Further practice is available in the pandas user guides on [data structures](https://pandas.pydata.org/docs/user_guide/dsintro.html), [indexing](https://pandas.pydata.org/docs/user_guide/indexing.html), [grouping](https://pandas.pydata.org/docs/user_guide/groupby.html) and [reshaping](https://pandas.pydata.org/docs/user_guide/reshaping.html).
