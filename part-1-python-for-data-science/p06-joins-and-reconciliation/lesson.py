# Python cell script · P06 · Data preparation and joins
# https://businessanalyticslab.github.io/mlpa/guides/P06.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/P06.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p06-joins-and-reconciliation/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p06-joins-and-reconciliation/practice.ipynb)
# # P06 · Data preparation and joins
#
# ### How does one sale become two?
#
# A till records two cups of product A. A price sheet lists A twice at ₹30. Guess the reported revenue after a simple join.

# %%
import pandas as pd

till = pd.DataFrame({"sku": ["A"], "qty": [2]})
prices = pd.DataFrame({"sku": ["A", "A"], "price": [30, 30]})
joined = till.merge(prices, on="sku")
print(joined, (joined.qty * joined.price).sum())

# One till line matches twice. The report doubles ₹60 to ₹120 even though the two quoted prices agree. Check the relationship between the tables before trusting a grand total.
#
# **Check yourself.** What if the duplicate prices differ?
#
# **Reasoning.** Hold the line for review. An effective date or authorised price list must determine which price applies.
# ![Does each line have one valid price? Yes — Check the result. No — Isolate the mismatch.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/P06.png)
# ### The full case
#
# A six-line till file turns into nine lines when prices are added. How can the report look financially plausible while every product comparison is unreliable?
#
# ### Before you begin
#
# Use the pandas guide first, especially its sections on missing values, merge and groupby. The examples use original simulated receipt lines.
#
# Use the interactive guide to read, search and try the experiments without an account. For editable code, open the lesson in Colab, save a copy and run the first cell with Shift + Enter. The output belongs to the code directly above it. A saved result can remain visible after you disconnect. Run from the beginning whenever you reopen the notebook so that the names in memory match the examples.
#
# In Spyder, open the lesson script, place the cursor in the first block and use Run cell. Work down the file. Compare the console or Plots pane with the illustrated guide. For a local installation use the [course requirements](https://github.com/businessanalyticslab/mlpa/blob/main/requirements.txt). If a module cannot be found, check which Python interpreter your editor uses.
#
# ### Study plan
#
# | Session | Sections | Focus |
# |---|---|---|
# |1|01–06|Inspect the source|
# |2|07–12|Audit keys|
# |3|13–18|Repair the join|
# |4|19–24|Release an extract|
#
# Finish each session by explaining one output to a classmate without showing the code. After the four sessions, use sections 25–30 to test assumptions and the final assignment to make your own recommendation. In a short class, complete one session and one experiment, then use the worked answers for revision.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 25–31 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p06-joins-and-reconciliation/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p06-joins-and-reconciliation/lesson.py)
# ## 01 · Understand the source contract
#
# A ledger records transactions. A product table records attributes about the products sold. Decide which table sets the number of rows in the report. The requirement here is one output for each recorded line, including reversals. A full receipt can contain several products.

# %%
import pandas as pd
import numpy as np

sales = pd.DataFrame(
    {
        "ticket": [11, 11, 12, 13, 14, 15],
        "day": [2, 2, 2, 3, 3, 4],
        "sku": list("ABACBA"),
        "units": [2, 1, 3, 2, -1, 1],
    }
)
print(sales)

# ### Read the code
#
# **`import`**  An import makes another module available in the running process. An alias such as np is just a shorter local name. Run the import cell after every restart. If the module is missing, install the package in the environment used by this notebook.
#
# **`DataFrame`**  A dictionary of same-length columns builds one row per position. Check that values in corresponding positions actually describe the same event. A Series inside the dictionary can align by its own index, which is useful when keys are reliable.
#
# **`list`**  Converting an iterator into a list consumes it and saves the resulting elements. This is handy when inspecting a small sequence twice. It may allocate substantial memory when the source is large.
#
# **`print`**  A print call displays each argument from left to right. A comma separates arguments in the call. Python normally puts a space between displayed values and a newline after the last one. To reuse a calculation, give its value a name before printing it.

# %%
print(sales.shape, sales.ticket.nunique(), sales.sku.nunique())

# ### Read the code
#
# **`nunique`**  Distinct counts ignore missing observations by default. To detect duplicate keys, compare the count with the number of present records and check missingness separately. A unique value in one extract may be reused across days.

# %%
print(sales.groupby("ticket").size())

# ### Read the code
#
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.
#
# **`size`**  A grouped size counts records including those with missing measurements. A grouped column count can be smaller because it counts present values only. Exposing both helps a reviewer see the denominator behind an average.
# Six lines represent five receipts and three products. The two entries on ticket 11 have different products. Removing a duplicate receipt number would erase a genuine event. Ask for the cash register specification before declaring a key unique.
#
# **Check yourself.** What would change if purchases of the same product appeared twice on one receipt?
#
# **Reasoning.** Even a receipt and product pair could repeat. A line number supplied by the register distinguishes the events.
# ## 02 · Preserve a reproducible baseline
#
# Keep a read-only source copy and do all transformations on a working table. Add a source row identifier before sorting or filtering. This identifier records the incoming position for this particular extract. It cannot identify the same event across independently sorted exports.

# %%
raw = sales.copy(deep=True)
work = raw.copy()
work.insert(0, "line", range(1, len(work) + 1))
print(work.head(2))

# ### Read the code
#
# **`copy`**  Create a separate object before trying a destructive change. The exact sharing rules depend on the object. In particular a copied Python list can still point to the same mutable inner objects. Test independence at the level you plan to edit.
#
# **`insert`**  For a list, supply a position and the new element. Later elements shift to the right. For a DataFrame, the signature also requires the new column name and its values. Look at the receiving object before interpreting the call.
#
# **`range`**  A range represents integer values from the included start to the excluded stop in increments of the given step. It can represent a large test population without storing a separate list of all those values.
#
# **`len`**  Length counts the outermost entries. For text it counts characters, for a list it counts items, for a DataFrame it counts rows and for a dictionary it counts distinct keys. Decide which unit of observation the result represents.

# %%
print(work.line.is_unique, work.line.notna().all())

# ### Read the code
#
# **`all`**  A universal check requires every supplied condition to succeed. An empty collection passes this test because no failing example exists. If a nonempty sample is required, test its size separately before reporting success.

# %%
print(work.sort_values("units")[["line", "ticket", "units"]])

# ### Read the code
#
# **`sort_values`**  Supply the ordering columns in priority order, with a direction for each. Choose a deterministic tie-breaker when selecting a top group. Retain original identifiers while rearranging rows for display.
# The return moves to the top of the sorted view and still carries line five. A new sequential index after sorting would hide its original position. Preserve the file name, extraction time and source identifier when combining daily batches.
#
# **Check yourself.** Does a generated unique line number prove the original file has no repeats?
#
# **Reasoning.** Every row receives its own number even when content is repeated. Check source IDs and exact duplicates separately.
# ## 03 · Enforce a schema
#
# A schema describes required columns, data types, allowed values and relationships. A delivery file can contain the right headings in a different order or use a renamed field. Report missing and unexpected names separately before selecting only the approved fields.

# %%
required = {"ticket", "day", "sku", "units"}
print(sorted(required - set(raw)))

# ### Read the code
#
# **`sorted`**  The result is a fresh list. A key function extracts the comparison value from each record. Sorting is stable, so equal comparison keys preserve the relative input order. Check whether that input order itself carries meaning.
#
# **`set`**  A set keeps unique hashable members. Its iteration order is unsuitable for reconstructing arrival or priority. Use a sorted presentation when the report needs a stable display order.

# %%
print(sorted(set(work) - required), work.dtypes.astype(str).to_dict())

# ### Read the code
#
# **`astype`**  This conversion asks for a representation, not a cleaning strategy. A narrow integer type may discard fractional detail or overflow. Test both the range before conversion and a small round trip afterwards.

# %%
print(work.reindex(columns=["ticket", "product", "units"]).isna().sum())

# ### Read the code
#
# **`reindex`**  This operation requests an exact sequence of labels. Missing labels introduce missing entries unless another value is specified. Use the result to distinguish an absent category from an observed group whose mean or sum happens to be zero.
#
# **`isna`**  This test produces a Boolean marker for each missing value. Ordinary equality against a missing value is unreliable. Combine the markers by row to count people affected and by column to locate the source of the problem.
#
# **`sum`**  Adding a collection is meaningful when its entries share a unit and refer to nonoverlapping contributions. For a table or array specify the direction if there is any ambiguity. For incomplete data inspect the missing-value policy.
# The working table has one documented addition. The last demonstration invents a product column through reindex and fills it with missing values. A successful command does not prove that the supplier sent the expected information.
#
# **Check yourself.** Which selection would fail quickly on an absent field?
#
# **Reasoning.** Use an explicit list inside double brackets after checking the required names. Reindex is appropriate when inserting blanks is intentional.
# ## 04 · Parse raw codes
#
# A second branch posts ordinary spaces, mixed case and an empty code. Text correction should follow a documented convention. Use a nullable string column so missing entries remain missing. Converting everything to ordinary strings can produce a literal word such as None that looks like a legitimate code.

# %%
codes = pd.Series([" A", "a ", "B", "", "  ", None], dtype="string")
print(codes.tolist())

# ### Read the code
#
# **`Series`**  A Series combines a one-dimensional sequence with an index. A comparison returns a labelled Boolean Series. Use matching row labels when applying it to another object or explicitly check the alignment first.

# %%
standard = codes.str.strip().str.upper().replace("", pd.NA)
print(standard.tolist())

# ### Read the code
#
# **`strip`**  With no arguments this string method removes surrounding whitespace, preserving spaces inside the text. It returns a new string. Passing a string argument removes any of its characters at the ends, which can be surprising when removing a full prefix.

# %%
print(
    pd.DataFrame({"source": codes, "key": standard})
    .groupby("key", dropna=False)
    .size()
)

# Three apparent blanks now form one missing category and two different source values map to A. This mapping is safe only if case carries no meaning in the catalogue. Keep the source values so a reviewer can reverse or inspect the decision.
#
# **Check yourself.** Should leading zeros be removed from a product ID?
#
# **Reasoning.** Only if the source owner confirms that 007 and 7 denote the same product. Load identifiers as text to preserve the choice.
# ## 05 · Audit numeric conversions
#
# An amount field can mix valid values, imported separators, blanks and unresolved words. A conversion routine must distinguish an absent source field from a value lost during parsing. Set aside failures with the raw text and original line number.

# %%
source = pd.Series(["1,200", "2", "pending", "-1", None])
print(source.tolist())


# %%
parsed = pd.to_numeric(
    source.str.replace(",", "", regex=False), errors="coerce"
)
print(parsed.tolist())

# ### Read the code
#
# **`to_numeric`**  An explicit numeric conversion is a chance to record invalid input. Coercion replaces unparsable values with a missing marker. Compare the mask of missing values with the original so that new failures remain visible.

# %%
failed = source.notna() & parsed.isna()
print(source[failed])

# Only pending was newly lost. The negative value is syntactically numeric. It still needs a business interpretation. Removing a comma assumes a thousands separator. Test the locale and decimal convention on supplier examples first.
#
# **Check yourself.** Why might an audit of null counts alone be insufficient?
#
# **Reasoning.** Two errors can offset each other when one missing value is filled and another field fails conversion. Compare row-level masks before and after each transformation.
# ## 06 · Calendar meaning
#
# A reporting day is not necessarily an instant. For this file management confirms that day numbers describe January 2026. Construct dates explicitly. Distinguish the transaction date from the date on which the file was received, especially when assessing late corrections.

# %%
work["date"] = pd.to_datetime(
    "2026-01-" + work.day.astype(str).str.zfill(2), format="%Y-%m-%d"
)
print(work.date.dt.date.tolist())

# ### Read the code
#
# **`to_datetime`**  Supply a format when date order could be ambiguous. In a format code, uppercase M is minutes and lowercase m is month. Check the resulting date bounds and count unparsed entries before sorting or deriving time features.

# %%
print(work.date.min(), work.date.max(), work.date.nunique())

# ### Read the code
#
# **`min`**  For several inputs this returns the smallest. For an iterable it can also choose the element with the smallest value of a supplied key function. That distinction lets you retrieve a decision such as production quantity rather than its cost.
#
# **`max`**  When applied to a sequence this retrieves its largest element under the chosen ordering. Matched maxima can be important even though one result is returned. Check for a tie before assigning a single winner.

# %%
print(
    pd.to_datetime(
        ["31/01/2026", "31/02/2026"], format="%d/%m/%Y", errors="coerce"
    )
)

# The invalid February date becomes NaT. A date within the valid calendar can still belong to the wrong trading period. Compare observed bounds with the requested reporting interval and confirm the clock used for cutoff decisions.
#
# **Check yourself.** Can January 1 be treated as a zero-sales day?
#
# **Reasoning.** Only after the source owner confirms complete coverage for January 1. The extract starts on January 2 and by itself supplies no evidence about earlier dates.
# ## 07 · Validate business ranges
#
# A positive-quantity rule suitable for new sales would exclude legitimate returns. Split the sign of the transaction from its absolute size. Keep the original signed quantity for net reporting and a separate flag for operational counts.

# %%
work["kind"] = np.where(work.units.lt(0), "return", "sale")
print(work[["line", "units", "kind"]])

# ### Read the code
#
# **`where`**  With a condition and two alternatives, the result uses the first alternative at true positions and the second elsewhere. Both argument expressions can be evaluated before selection. Use a guarded numerical operation when an invalid division is possible.

# %%
print(work.groupby("kind").units.agg(["size", "sum"]))

# ### Read the code
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.

# %%
print(work.units.sum(), work.units.abs().sum(), work.units.eq(0).sum())

# Nine units went out and one came back. Net volume is eight units while handling activity covers ten. A zero-quantity record would currently fall into the sale branch. We have verified that no such record exists here.
#
# **Check yourself.** What extra field would improve the return check?
#
# **Reasoning.** The original transaction identifier would let us reconcile returned quantities and refund prices with the corresponding sale.
# ## 08 · Measure missingness
#
# A missing unit price can block a revenue calculation without affecting a unit count. Decide eligibility for each metric separately. Keep a Boolean table with one column per required check so that the same line can fail several checks without being counted twice.

# %%
dirty = work.copy()
dirty.loc[1, "sku"] = None
dirty.loc[[1, 4], "units"] = np.nan
flags = dirty[["sku", "units"]].isna()
print(flags.sum())


# %%
print(flags.any(axis=1).sum(), flags.all(axis=1).sum())

# ### Read the code
#
# **`any`**  An existential check asks whether at least one condition is true. Applied across columns of an error table, it can flag an entire record when any field fails. An empty collection yields false.

# %%
print(dirty.loc[flags.any(axis=1), ["line", "sku", "units"]])

# There are three missing cells spread over two affected lines. One line fails both checks. The row count tells a manager how many tickets need investigation, while the field count tells a data owner which columns need correction.
#
# **Check yourself.** Can the total number of lines still be reported?
#
# **Reasoning.** Yes, if the extract is complete. A full unit or revenue total cannot be reconstructed from these fields alone.
# ## 09 · Detect exact and partial duplicates
#
# A repeated file upload can copy an entire event. A corrected upload can reuse the same identifier with a different quantity. Check both possibilities. Asking for every duplicate occurrence makes it easier to inspect the original next to each copy.

# %%
repeat = pd.concat([work, work.iloc[[0]]], ignore_index=True)
print(repeat.duplicated().sum())

# ### Read the code
#
# **`concat`**  Concatenation aligns the other axis by its labels. Check column names and types before stacking rows. A source identifier can distinguish original offsets after the combined table receives a new index.
#
# **`duplicated`**  By default the first occurrence is retained as the reference. With keep=False all rows belonging to a duplicate group are marked. Supply a subset of fields for a key check and compare the remaining fields for potential conflicts.

# %%
print(repeat.loc[repeat.duplicated("line", keep=False), ["line", "units"]])


# %%
repeat.loc[6, "units"] = 4
print(repeat.duplicated().sum(), repeat.duplicated("line").sum())

# After the correction there is no longer an exact duplicate. The identifier still occurs twice. A blanket drop_duplicates would retain both competing quantities. Seek an approved update timestamp or status field to identify the valid version.
#
# **Check yourself.** Should the largest quantity automatically win?
#
# **Reasoning.** A correction may reduce a quantity. Choosing the larger record creates an upward bias. Use the agreed versioning rule.
# ## 10 · Design the price lookup
#
# A foreign key is a reference from one table to an entry in another. The register contains several references to product A. For this simple case each product should have exactly one price during the reporting period. Check the lookup before joining anything.

# %%
prices = pd.DataFrame({"sku": ["A", "A", "B"], "price": [30, 30, 100]})
print(prices)


# %%
print(prices.groupby("sku").price.agg(["size", "nunique"]))


# %%
print(sorted(set(work.sku) - set(prices.sku)))

# A occurs twice with one distinct quoted price. C has no quoted price at all. A uniqueness problem and a coverage problem require different repairs. Agreement among duplicated values does not prevent repeated matches.
#
# **Check yourself.** Why might two prices for one product be legitimate?
#
# **Reasoning.** Different dates, customer tiers or branches could each have a price. In that case product code alone is an incomplete key.
# ## 11 · Predict join size by hand
#
# A merge produces every matching pair. For one key with three sale lines and two price records, there are six resulting pairs. A left join also keeps each unmatched line once. Calculate that expectation before inspecting the output.

# %%
counts = (
    work.sku.value_counts()
    .rename("left_n")
    .to_frame()
    .join(prices.sku.value_counts().rename("right_n"))
    .fillna(0)
)
print(counts)

# ### Read the code
#
# **`value_counts`**  A frequency table counts observed occurrences, normally in descending frequency order. Pass dropna=False to expose missing entries. With normalize=True the denominator depends on which records survived the selection.

# %%
print(counts.left_n * counts.right_n)


# %%
print((counts.left_n * counts.right_n.clip(lower=1)).sum())

# ### Read the code
#
# **`clip`**  A value outside the supplied bounds is replaced by the nearest allowed boundary. Preserve an indicator for the values that changed. Capping implausible values can otherwise hide a source error or a genuinely important case.
# The inner result has six A pairs and two B pairs. The left result has one extra C entry. Nine result rows from six original lines mean that downstream arithmetic can now count transactions more than once.
#
# **Check yourself.** Would matching total row counts prove correctness for an inner join?
#
# **Reasoning.** Missing and duplicated records can cancel. Check each source identifier and each unmatched key in addition to totals.
# ## 12 · Trace the failure
#
# Attach the price fields with a left merge and keep the merge indicator. Observe where extra records appear. A missing price multiplied by an observed quantity produces a missing line value. Most default sums skip it, giving a plausible subtotal.

# %%
bad = work.merge(prices, on="sku", how="left", indicator=True)
print(bad[["line", "sku", "price", "_merge"]])

# ### Read the code
#
# **`merge`**  The join keys identify matching records. A left join carries unmatched keys forward but can still multiply a row with several matches. Use validate for cardinality, indicator for coverage, and a separate check on the values being imported.

# %%
bad["net"] = bad.units * bad.price
print(bad.groupby("line").size())


# %%
print(bad.net.sum(), bad.net.sum(min_count=len(bad)))

# The ordinary sum reports ₹360. The strict sum remains unknown because one line lacks a price. Even a complete price column would still leave the duplicate matches. Completeness and uniqueness must both hold.
#
# **Check yourself.** How many times did line one contribute?
#
# **Reasoning.** Twice at two units times ₹30 each. The correct line value is ₹60. The broken calculation attributes ₹120 to that one sale.
# ## 13 · Choose the join direction
#
# An inner join answers which keys occur on both sides. A left join preserves recorded sales, a right join preserves the price list and an outer join exposes all coverage gaps. Inspect distinct keys before joining the detailed transactions.

# %%
items = work[["sku"]].drop_duplicates()
quote = pd.DataFrame({"sku": ["A", "B", "D"], "price": [30, 100, 20]})
print(items.merge(quote, how="inner", on="sku"))

# ### Read the code
#
# **`drop_duplicates`**  The operation retains the chosen occurrence in the current row order. For a latest-record rule, first sort by a reliable event time and resolve ties. An accidental file ordering can select an obsolete or incomplete record.

# %%
print(items.merge(quote, how="outer", on="sku", indicator=True))


# %%
print(items.merge(quote, how="right", on="sku", indicator=True))

# Product C has activity but no quotation. D has a quotation but no activity. The second may be ordinary unsold inventory. The first prevents a complete revenue report. Route them to the appropriate teams.
#
# **Check yourself.** What is the safest starting table when auditing all recorded sales?
#
# **Reasoning.** Begin with the sales lines on the left and require one match per line. Audit unused catalogue entries separately.
# ## 14 · Guard against null matches
#
# A missing product on a ticket and a missing product in a catalogue do not establish that the two records describe the same thing. Pandas can pair null keys. Preserve incomplete rows in an exception list before matching valid keys.

# %%
left = pd.DataFrame({"sku": ["A", None]})
right = pd.DataFrame({"sku": ["A", None], "price": [30, 900]})
print(left.merge(right, on="sku", how="left"))


# %%
print(left[left.sku.isna()])


# %%
print(
    left.dropna(subset=["sku"]).merge(right.dropna(subset=["sku"]), on="sku")
)

# ### Read the code
#
# **`dropna`**  Specify the columns necessary for the particular analysis in subset. Dropping every row with any missing field can remove valid observations and change the study population. Compare inclusion rates across groups.
# The first calculation attaches ₹900 to an unidentified sale. The filtered lookup avoids that invented association. A separate exception report keeps the excluded line visible rather than making the financial report appear complete.
#
# **Check yourself.** Can you replace every unknown code with the same text before joining?
#
# **Reasoning.** That creates a common value on both sides. It can generate exactly the same erroneous matches, including many-to-many combinations.
# ## 15 · Repair with evidence
#
# The catalogue owner confirms that the two A rows are copies of one offer and verifies a C price of ₹50. Record both decisions. An exact-copy removal leaves a conflicting price untouched so that a later validation step can still catch it.

# %%
verified = pd.DataFrame({"sku": ["C"], "price": [50]})
master = pd.concat([prices.drop_duplicates(), verified], ignore_index=True)
print(master)


# %%
print(master.sku.is_unique, master.price.gt(0).all())


# %%
good = work.merge(
    master, on="sku", how="left", validate="many_to_one", indicator=True
)
print(good._merge.value_counts())

# The validation checks uniqueness on the right. The indicator confirms that every one of the six lines matched. A matching catalogue row with a blank price would still require a separate price check. Record the authority for each correction.
#
# **Check yourself.** How should a conflicting A price be handled?
#
# **Reasoning.** Stop the merge for that key until an effective date, branch or approved correction identifies the applicable amount. Averaging quotes invents a new contractual price.
# ## 16 · Reconcile counts and amounts
#
# Check the output at several levels. A valid merge preserves line identity, signed quantity and one approved price per event. A product summary makes it possible to compare the expected ledger with the total calculated by the program.

# %%
assert good.price.notna().all() and good.line.is_unique
print(set(good.line) == set(work.line))

# ### Read the code
#
# **`assert`**  An assertion states a condition that should hold if the calculation is correct. A false condition stops the example and points to the failed assumption. Test a known answer independently of the formula and retain explicit checks for invalid user input.

# %%
good["net"] = good.price * good.units
print(good.groupby("sku")[["units", "net"]].sum())


# %%
print(good.net.sum(), bad.net.sum() - good.net.sum())

# Six A units yield ₹180. One B sale and one B refund cancel. Two C units yield ₹100. The broken report overstated A by ₹180 while omitting C by ₹100. The visible difference of ₹80 therefore hides two problems.
#
# **Check yourself.** Would a zero product subtotal imply no work?
#
# **Reasoning.** B required selling one unit and processing its return. Include gross activity beside net value in an operational report.
# ## 17 · Use a composite key
#
# The next month introduces branch pricing. A key now consists of both product and branch. Join on both fields and verify their combination. A unique product assumption that held last month would reject legitimate differences now.

# %%
offers = pd.DataFrame(
    {
        "sku": ["A", "A", "B"],
        "store": ["E", "W", "E"],
        "price": [30, 32, 100],
    }
)
print(offers.duplicated(["sku", "store"]).sum())


# %%
orders = pd.DataFrame({"sku": ["A", "A"], "store": ["W", "E"]})
print(orders.merge(offers, on="sku"))


# %%
print(orders.merge(offers, on=["sku", "store"], validate="many_to_one"))

# Using only product gives each order both prices. Matching the pair gives the West order ₹32 and the East order ₹30. Explicit key names avoid an accidental match on other same-named columns added later.
#
# **Check yourself.** What if the store column is missing from the order source?
#
# **Reasoning.** Recover it from a verified register mapping or mark the applicable price unresolved. A guess would hide the ambiguity.
# ## 18 · Apply effective dates
#
# A price changes from ₹30 to ₹33 on day four. For each A line, locate the latest approved price on or before the event day. A backward as-of merge requires sorted time keys. In a multi-product ledger add a product grouping so that no lookup crosses products.

# %%
changes = pd.DataFrame({"start": [1, 4], "price": [30, 33]})
a = work[work.sku == "A"].sort_values("day")
print(a[["day", "units"]])


# %%
dated = pd.merge_asof(
    a, changes, left_on="day", right_on="start", direction="backward"
)
print(dated[["day", "start", "price"]])

# ### Read the code
#
# **`merge_asof`**  A backward lookup selects the latest eligible right-hand time at or before each event. Sort the time keys and restrict matches to the correct entity. When a price can expire, bound how far back a lookup may travel.

# %%
print((dated.units * dated.price).sum(), (a.units * 33).sum())

# Five units precede the change and one follows. The historical total is ₹183. Applying the new price to all six would claim ₹198. If prices can expire, also check an end date or maximum acceptable age.
#
# **Check yourself.** What if a transaction predates the first known price?
#
# **Reasoning.** A backward match has no eligible record. Investigate the opening price instead of filling it from a future change.
# ## 19 · Combine daily batches
#
# Two files can share the same row positions even though they describe different events. Attach source labels before stacking. A repeated upload can create duplicate business IDs while every generated index remains unique.

# %%
day2 = work[work.day == 2].reset_index(drop=True)
rest = work[work.day > 2].reset_index(drop=True)
print(day2.index.tolist(), rest.index.tolist())

# ### Read the code
#
# **`reset_index`**  Moving index labels back to fields makes them visible to a later export or merge. The drop option removes them instead. Inspect the first records afterwards and confirm that a meaningful identifier has survived.

# %%
stacked = pd.concat(
    {"opening": day2, "later": rest}, names=["file", "offset"]
)
print(stacked[["line", "sku"]])


# %%
print(
    stacked.index.is_unique,
    stacked.line.is_unique,
    len(pd.concat([stacked, stacked]).drop_duplicates("line")),
)

# The two-level index preserves file and offset. Duplicate detection should also use the business key. Stacking aligns columns by name and may create blanks when a field was renamed in one file. Validate each incoming schema before concatenation.
#
# **Check yourself.** When is ignore_index useful?
#
# **Reasoning.** After saving source identifiers in columns, a new sequence of row positions can simplify browsing. It does not resolve conflicting records.
# ## 20 · Outliers and unit mistakes
#
# A product arrives in cartons while another file uses individual pieces. A simple range rule flags unusual quantities but cannot tell a large genuine order from a unit mistake. Record a conversion factor and preserve the original unit alongside its standardised value.

# %%
ship = pd.DataFrame(
    {
        "amount": [2, 18, 3, 120],
        "unit": ["carton", "piece", "carton", "piece"],
    }
)
print(ship)


# %%
ship["factor"] = ship.unit.map({"carton": 12, "piece": 1})
ship["pieces"] = ship.amount * ship.factor
print(ship)

# ### Read the code
#
# **`map`**  A dictionary mapping replaces each known input with its associated output and typically yields a missing value for an absent key. List the unmapped source values before using the result as a grouping variable.

# %%
print(ship.loc[ship.pieces > 50], ship.pieces.sum())

# The first row represents 24 pieces. The last is a large 120-piece shipment requiring confirmation. Removing it would reduce total stock by more than half. Conversion conventions can be product-specific in a real warehouse.
#
# **Check yourself.** What if a new row says case instead of carton?
#
# **Reasoning.** The mapping produces a missing factor. Require a confirmed definition before including it in the piece total. A fallback of one could greatly understate inventory.
# ## 21 · Build a reusable audit
#
# The finance team wants one table showing which checks fail for each line. Return a named DataFrame of flags rather than a single pass or fail. This allows the reviewer to prioritise errors and measure progress after a correction.

# %%
def audit(frame):
    return pd.DataFrame(
        {
            "duplicate": frame.line.duplicated(keep=False),
            "missing": frame.price.isna(),
            "zero": frame.units.eq(0),
        }
    )


print(audit(bad).sum())


# %%
print(audit(good).sum())


# %%
print(bad.loc[audit(bad).any(axis=1), ["line", "sku"]].drop_duplicates())

# Six output rows participate in duplication. They refer to three original A lines. Another original line lacks a quotation. Count distinct affected source IDs to estimate investigation workload. Review every copy before choosing a survivor.
#
# **Check yourself.** Which business error could still pass?
#
# **Reasoning.** A unique, present but wrongly quoted price passes these checks. Reconcile a sample against invoices and obtain an approved price history.
# ## 22 · Transfer to customer matching
#
# A hotel wants to link loyalty records and stays. Names contain case differences and a shared surname. Standardising names helps find candidates but does not establish individual identity. Compare the number of candidates with a verified ID match.

# %%
guests = pd.DataFrame({"id": [1, 2, 3], "name": ["A Roy", "A ROY", "M Sen"]})
guests["key"] = guests.name.str.casefold()
print(guests)

# ### Read the code
#
# **`casefold`**  Case folding prepares text for comparisons across upper and lower case, including some letter forms handled differently by ordinary lowercasing. Preserve the original for display. Agreement after normalisation only creates a candidate match.

# %%
stays = pd.DataFrame(
    {"id": [2, 3], "key": ["a roy", "m sen"], "nights": [4, 2]}
)
print(stays.merge(guests, on="key").nights.sum())


# %%
print(stays.merge(guests, on="id", validate="many_to_one").nights.sum())

# Two plausible matches for A Roy create four fictitious nights. Matching on issued IDs returns six genuine nights. Manual review should use authorised evidence and only the minimum information required for the task.
#
# **Check yourself.** How would you handle an unregistered visitor?
#
# **Reasoning.** Preserve the stay in a left join and flag unknown loyalty status. Removing the stay biases reported occupancy towards registered guests.
# ## 23 · Track coverage and exceptions
#
# A revised file contains an extra four-night booking with an unknown loyalty ID. Coverage by row and coverage by economic weight can tell different stories. Define the denominator before the join so that a duplicated match cannot inflate success.

# %%
more = pd.concat(
    [stays, pd.DataFrame({"id": [4], "key": ["n das"], "nights": [4]})],
    ignore_index=True,
)
match = more.merge(
    guests, on="id", how="left", indicator=True, validate="many_to_one"
)
print(match[["id", "nights", "_merge"]])


# %%
known = match._merge.eq("both")
print(known.mean())

# ### Read the code
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.

# %%
print(match.loc[known, "nights"].sum() / more.nights.sum())

# Two of three stays match, about 67%. Those stays account for six of ten nights, only 60%. Coverage percentages describe linkage quality for these records. They cannot tell whether a matched identity is correct without independent verification.
#
# **Check yourself.** What does the report need alongside the rates?
#
# **Reasoning.** Give both denominators, the unresolved stay identifier and nights, the lookup version and a plan for correcting the missing record.
# ## 24 · Release a defensible extract
#
# Prepare a flat report with explicit keys and a separate quality summary. Write to an in-memory CSV and read back the same fields before handing the data to another analyst. Test identities, data types and amounts that the next calculation will rely on.

# %%
from io import StringIO

report = good[["line", "ticket", "sku", "units", "price", "net"]]
print(report)


# %%
saved = report.to_csv(index=False)
again = pd.read_csv(StringIO(saved), dtype={"sku": "string"})
print(again.groupby("ticket").net.sum())

# ### Read the code
#
# **`to_csv`**  The row index is normally written unless explicitly disabled. Preserve it as a named field first if it carries the observation identifier. A text export cannot store every original dtype, so reload a sample to check interpretation.
#
# **`read_csv`**  A filename, web address or readable stream can supply comma-separated records. Check header, delimiter, missing markers and identifier types explicitly when the source is unfamiliar. Inspect both ends and the total number of records.
#
# **`StringIO`**  An in-memory text stream accepts the same reading and writing operations used by many file parsers. It allows a small reproducible test without depending on a local folder. Position matters if one stream is used for both writing and reading.

# %%
assert raw.equals(sales) and again.net.sum() == 280 and again.line.is_unique
print("Six source lines reconciled")

# The output retains the original identifiers. It can be grouped by product or receipt without recreating a join. A reconciliation note should mention the signed refund, confirmed duplicate, recovered price and the scope of the extract.
#
# **Check yourself.** When should you rerun these checks?
#
# **Reasoning.** Repeat them on each new delivery and whenever a supplier changes the schema or price history. A successful run last month cannot guarantee the next file.
# ## 25 · Predict a repeated join
#
# Three original A lines together contain six units. A daily price table accidentally carries several identical A rows. Every qualifying pair appears in a merge. Count output rows first. This isolates the effect of a repeated key from the separate issue of a missing quotation.
#
# ### How to run the six experiments
#
# Start with the question and make a prediction on paper. In the reader, drag the slider to test it. For a keyboard alternative, focus the slider and press an arrow key. The Python version gives you the full calculation and the data behind the picture.
#
# Each block defines a small calculator called compare. The number in its name identifies the experiment. The input x stands for one proposed setting. The two expressions after return give the two results for that setting, in the same order as the table headings. Try calling the function with one number before reading the diagram.
#
# The supplied plotting code repeats this calculation over a list of settings. The range ends just before its upper bound. Zip gathers the first answers into one series and the second answers into another. The vertical dotted line marks the starting choice. Use the three printed rows to check the low, starting and high settings. The table below includes nearby points so you can spot a sudden change.
#
# **Predict first.** Set a price copies to 2. Estimate output a rows and source a rows before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_1(x):
    return 3 * x, 3


settings = list(range(1, 7, 1))
results = [compare_1(v) for v in settings]
first_series, second_series = zip(*results)
for v in [1, 2, 6]:
    amount_a, amount_b = compare_1(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Output A rows", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Source A rows",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(2, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="A price copies", title="Predict a repeated join")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | A price copies | Output A rows | Source A rows |
# |---:|---:|---:|
# | 1 | 3 | 3 |
# | 2 | 6 | 3 |
# | 3 | 9 | 3 |
# | 4 | 12 | 3 |
# | 6 | 18 | 3 |
#
# Between settings 1 and 3, **output a rows** changes by +6.000 and **source a rows** by +0.000.
#
# A third quotation creates three more output records. The extra records contain real identifiers, so a visual scan of only the first line can look convincing. Always count the occurrences of each original line identifier after attaching attributes.
#
# **Check yourself.** Which check can catch the error before a full merge?
#
# **Reasoning.** Assert uniqueness of the lookup key or set validate to many_to_one. A distinct count of quoted prices would still be one even after six copies.
# ## 26 · Measure the missing subtotal
#
# Keep two A quotations and omit C from the price file. A totals six units at ₹30. C represents two units whose correct value is now supplied by the product owner. Product B has equal outgoing and returned quantities. Compare the incomplete calculation with a verified one.
#
# **Predict first.** Set verified c price to 50. Estimate broken subtotal and reconciled net before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_2(x):
    return 6 * 2 * 30, 6 * 30 + 2 * x


settings = list(range(0, 151, 5))
results = [compare_2(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 50, 150]:
    amount_a, amount_b = compare_2(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Broken subtotal", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Reconciled net",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(50, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Verified C price", title="Measure the missing subtotal")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Verified C price | Broken subtotal | Reconciled net |
# |---:|---:|---:|
# | 0 | 360 | 180 |
# | 45 | 360 | 270 |
# | 50 | 360 | 280 |
# | 55 | 360 | 290 |
# | 75 | 360 | 330 |
# | 150 | 360 | 480 |
#
# Between settings 45 and 55, **broken subtotal** changes by +0.000 and **reconciled net** by +20.000.
#
# The broken subtotal stays fixed because the omitted line never participates in it. At ₹90 the two errors cancel exactly and the grand total looks perfect. The report still attributes the wrong amounts to products and dates. A balanced aggregate is necessary but insufficient.
#
# **Check yourself.** What checks still fail at the tie?
#
# **Reasoning.** The A source IDs occur twice and the C line has no matching quotation. A product-level reconciliation shows an overstatement of ₹180 and an equal omission.
# ## 27 · Handle a signed return
#
# A register sells nine units and then records a batch of returns. A delivery analyst counts every physical unit handled. A finance analyst needs signed net quantity. Assume that all returned items came from verified purchases and are accepted at the original unit price.
#
# **Predict first.** Set units returned to 1. Estimate net units and handled units before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_3(x):
    return 9 - x, 9 + x


settings = list(range(0, 10, 1))
results = [compare_3(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 1, 9]:
    amount_a, amount_b = compare_3(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Net units", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="Handled units",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(1, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Units returned", title="Handle a signed return")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Units returned | Net units | Handled units |
# |---:|---:|---:|
# | 0 | 9 | 9 |
# | 1 | 8 | 10 |
# | 2 | 7 | 11 |
# | 5 | 4 | 14 |
# | 9 | 0 | 18 |
#
# Between settings 0 and 2, **net units** changes by -2.000 and **handled units** by +2.000.
#
# A return reduces net sales by one and adds one handling task. Taking absolute values before computing revenue would incorrectly treat the refund as another sale. Dropping negative entries entirely would overstate net sales and understate work at the same time.
#
# **Check yourself.** Why is the difference twice the return count?
#
# **Reasoning.** One measure adds each return and the other subtracts it. At two returns there are eleven handled units but only seven net units. Keep both measures in a warehouse report.
# ## 28 · Review an effective price
#
# Five units of a product were sold before its approved price changed. One more unit was sold on the day the new offer took effect. A colleague applies today’s price retrospectively to all six. Reconstruct the two valuations and trace which units account for the gap.
#
# **Predict first.** Set revised price to 33. Estimate historical valuation and latest price only before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_4(x):
    return 5 * 30 + x, 6 * x


settings = list(range(20, 46, 1))
results = [compare_4(v) for v in settings]
first_series, second_series = zip(*results)
for v in [20, 33, 45]:
    amount_a, amount_b = compare_4(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings,
    first_series,
    label="Historical valuation",
    color="#006b62",
    lw=2.5,
)
ax.plot(
    settings,
    second_series,
    label="Latest price only",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(33, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Revised price", title="Review an effective price")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Revised price | Historical valuation | Latest price only |
# |---:|---:|---:|
# | 20 | 170 | 120 |
# | 32 | 182 | 192 |
# | 33 | 183 | 198 |
# | 34 | 184 | 204 |
# | 45 | 195 | 270 |
#
# Between settings 32 and 34, **historical valuation** changes by +2.000 and **latest price only** by +12.000.
#
# The error behaves differently for price rises and price cuts. Each rupee of change affects only one unit under historical valuation, while the incorrect calculation applies it six times. A current price file can be useful for planning but cannot reconstruct a historical invoice on its own.
#
# **Check yourself.** When would the retrospective method happen to agree?
#
# **Reasoning.** If the price remains ₹30. That agreement supplies no assurance about what will happen after a revision. Keep a test transaction on either side of a known effective date.
# ## 29 · Convert inventory units
#
# The supplier reports two cartons, eighteen single pieces and another three cartons. Five cartons may represent very different quantities depending on product and packaging. Compare a calculation using the verified pack size with a naïve sum of the three raw numbers.
#
# **Predict first.** Set pieces per carton to 12. Estimate converted pieces and raw amounts before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_5(x):
    return 5 * x + 18, 2 + 18 + 3


settings = list(range(1, 25, 1))
results = [compare_5(v) for v in settings]
first_series, second_series = zip(*results)
for v in [1, 12, 24]:
    amount_a, amount_b = compare_5(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Converted pieces", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Raw amounts",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(12, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Pieces per carton", title="Convert inventory units")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Pieces per carton | Converted pieces | Raw amounts |
# |---:|---:|---:|
# | 1 | 23 | 23 |
# | 11 | 73 | 23 |
# | 12 | 78 | 23 |
# | 13 | 83 | 23 |
# | 24 | 138 | 23 |
#
# Between settings 11 and 13, **converted pieces** changes by +10.000 and **raw amounts** by +0.000.
#
# The raw total of 23 has no single unit until a convention is applied. At twelve pieces per carton the correct total is 78 pieces. A simple range rule might accept both totals, which is why a unit check belongs beside type and missing-value checks.
#
# **Check yourself.** How should historical packaging changes be handled?
#
# **Reasoning.** Use a dated conversion table containing both product and packaging definition. Confirm the match for each shipment before aggregating pieces across periods.
# ## 30 · Choose a coverage metric
#
# Two known hotel stays account for six nights. One more stay has no loyalty match. Keep the unmatched booking count fixed while changing the length of that visit. Compare the share of stays matched with the share of occupied nights linked to a verified customer.
#
# **Predict first.** Set unmatched nights to 4. Estimate stays matched (%) and nights matched (%) before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_6(x):
    return 100 * 2 / 3, 100 * 6 / (6 + x)


settings = list(range(1, 19, 1))
results = [compare_6(v) for v in settings]
first_series, second_series = zip(*results)
for v in [1, 4, 18]:
    amount_a, amount_b = compare_6(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings,
    first_series,
    label="Stays matched (%)",
    color="#006b62",
    lw=2.5,
)
ax.plot(
    settings,
    second_series,
    label="Nights matched (%)",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(4, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Unmatched nights", title="Choose a coverage metric")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Unmatched nights | Stays matched (%) | Nights matched (%) |
# |---:|---:|---:|
# | 1 | 66.6667 | 85.7143 |
# | 3 | 66.6667 | 66.6667 |
# | 4 | 66.6667 | 60 |
# | 5 | 66.6667 | 54.5455 |
# | 10 | 66.6667 | 37.5 |
# | 18 | 66.6667 | 25 |
#
# Between settings 3 and 5, **stays matched (%)** changes by +0.000 and **nights matched (%)** by -12.121.
#
# The count-based indicator never changes. A long unresolved booking can dominate the nights that cannot be allocated. A loyalty desk may care about distinct visitors, while a finance team needs the amount at risk. Present the denominator next to each coverage measure.
#
# **Check yourself.** At what length do the two coverage measures coincide?
#
# **Reasoning.** At three nights. That equals the average length of a known stay. The measures diverge whenever the unresolved group has a different average length.
# ## 31 · Classroom case
#
# Where did the extra sales come from?
# ### Why a lookup can change your totals
#
# The order ledger records events, while the catalogue describes products. A good product code identifies one catalogue entry for the date of sale. Many receipt lines can refer to that one product. A join pairs rows that share a key. If two matching records exist in each table, you get four pairs.
#
# | Join | Rows retained | Audit question |
# |---|---|---|
# | Left | Every ledger row and all matches | Did every sale find a price? |
# | Inner | Only matching keys | Which sales would disappear? |
# | Outer | Everything from both sources | Are there products without sales? |
#
# A missing price is an absence of information. A zero price asserts that the customer paid nothing. Substituting zero can make a broken system appear to reconcile. Look at missing counts before aggregation and quarantine unresolved sales.
#
# ### Read the dates and signs
#
# A date stored as text can sort alphabetically. Converting to a date makes comparisons chronological and allows you to calculate elapsed days. Here the day number is padded so day 2 becomes 02 before conversion. For an ambiguous date such as 04/05/2026, request the source convention and give pandas an explicit format.
#
# A refund has a negative unit count. When item B sells once and is returned once, the net quantity is zero. Both events still matter to the returns team. Keep gross sales and refund totals alongside net totals if you are diagnosing customer dissatisfaction.
#
# **Check yourself.** Six source lines become six output lines. Does this prove the join worked? No. A left join without any duplicate matches can still leave prices missing. Check both uniqueness on the right and completeness of the matches.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.DataFrame({"ticket":[11,11,12,13,14,15], "day":[2,2,2,3,3,4],
                   "sku":list("ABACBA"), "units":[2,1,3,2,-1,1]})
print(df.head().to_string(index=False))

# ### Identify the grain
# Each ticket can contain multiple products. Each product should have exactly one price for this period. A negative quantity reverses a previous sale. Treating it as positive invents revenue.

# %%
df["date"] = pd.to_datetime("2026-01-" + df.day.astype(str).str.zfill(2))
prices = pd.DataFrame({"sku":["A","A","B"],"price":[30,30,100]})
print(df)
print(prices[prices.duplicated("sku",keep=False)])

# ### Trace a single receipt
#
# |Stage|A units on receipt 11|Line value (₹)|
# |---|---|---|
# |Original|2|60|
# |Two matches|4|120|
# |Validated join|2|60|
#
# The second match adds a fictitious ₹60 without adding a customer. Draw one arrow per match to see why.
# ### Watch one row multiply
# A left join retains each receipt line. It produces one result per matching price, including duplicates. Product C has no match and receives a missing value. The default sum can silently skip that line.

# %%
bad = df.merge(prices,on="sku",how="left",indicator=True)
print(bad[["ticket","sku","units","price","_merge"]])
print(len(df),len(bad), (bad.units*bad.price).sum())

# Each A line has two matches. The six A units are counted twice. B sales cancel out and C is missing. ₹360 is a subtotal of a broken join.
# ### Repair and reconcile
# The price owner confirms that both A rows describe the same offer and C costs ₹50. Remove only exact copies. A conflicting price needs investigation. The many-to-one validation prevents a repeated key on the right.

# %%
catalogue = pd.concat([prices.drop_duplicates(),pd.DataFrame({"sku":["C"],"price":[50]})])
clean = df.merge(catalogue,on="sku",how="left",validate="many_to_one")
assert clean.price.notna().all() and len(clean)==len(df)
clean["net"] = clean.units * clean.price
print(clean.groupby("date").net.sum())
print("Net INR",clean.net.sum())
plt.bar(["Broken subtotal","Reconciled"],[(bad.units*bad.price).sum(),clean.net.sum()],
        color=["#D55E00","#006B62"])
plt.ylabel("Recorded sales (INR)")
plt.title("Duplicate prices and a missing match mask each other")
plt.show()

# Correct sales are 6 × 30 + 2 × 50 = ₹280. The ₹80 difference combines ₹180 of duplication with ₹100 omitted. Checking the final difference alone hides both causes.
# ### In class · 15 minutes
# Introduce two different prices for A and leave C absent. Produce separate exception reports for duplicate keys and unmatched sales. Explain what evidence would allow a historical price change.
#
# **Exit question** · Which check detects missing matches? Choose between “Check price.isna()” and “Only compare row counts”. Defend your answer before checking the interactive reader.
# ## 32 · Independent assignment
#
# Replace the two quoted A entries with conflicting ₹30 and ₹35 offers, omit C, and identify the conflicting and missing products independently. Give a release decision for the ₹280 report if the price owner is unavailable.
#
# Include your code, a small evidence table and a two-sentence decision. State the assumption that would most change your answer.
#
# **Discussion.** How can a join return the expected grand total and still be wrong?
# ### Worked solution

# %%
import pandas as pd

quotes = pd.DataFrame({"sku": ["A", "A", "B"], "price": [30, 35, 100]})
used = set("ABACBA")
unique_prices = quotes.groupby("sku").price.nunique()
print(unique_prices[unique_prices > 1].index.tolist())
print(sorted(used - set(quotes.sku)))

# A has incompatible offers and C lacks a quotation. Hold the full sales report. Separate the items that can be valued from those awaiting evidence, preserve signed returns and request effective dates or a price list version. The previous verified amount belongs to another input scenario.
# ### Method index
#
# |Name|First explained in|
# |---|---|
# |`agg`|07 · Validate business ranges|
# |`all`|02 · Preserve a reproducible baseline|
# |`any`|08 · Measure missingness|
# |`assert`|16 · Reconcile counts and amounts|
# |`astype`|03 · Enforce a schema|
# |`casefold`|22 · Transfer to customer matching|
# |`clip`|11 · Predict join size by hand|
# |`concat`|09 · Detect exact and partial duplicates|
# |`copy`|02 · Preserve a reproducible baseline|
# |`DataFrame`|01 · Understand the source contract|
# |`drop_duplicates`|13 · Choose the join direction|
# |`dropna`|14 · Guard against null matches|
# |`duplicated`|09 · Detect exact and partial duplicates|
# |`groupby`|01 · Understand the source contract|
# |`import`|01 · Understand the source contract|
# |`insert`|02 · Preserve a reproducible baseline|
# |`isna`|03 · Enforce a schema|
# |`len`|02 · Preserve a reproducible baseline|
# |`list`|01 · Understand the source contract|
# |`map`|20 · Outliers and unit mistakes|
# |`max`|06 · Calendar meaning|
# |`mean`|23 · Track coverage and exceptions|
# |`merge`|12 · Trace the failure|
# |`merge_asof`|18 · Apply effective dates|
# |`min`|06 · Calendar meaning|
# |`nunique`|01 · Understand the source contract|
# |`print`|01 · Understand the source contract|
# |`range`|02 · Preserve a reproducible baseline|
# |`read_csv`|24 · Release a defensible extract|
# |`reindex`|03 · Enforce a schema|
# |`reset_index`|19 · Combine daily batches|
# |`Series`|04 · Parse raw codes|
# |`set`|03 · Enforce a schema|
# |`size`|01 · Understand the source contract|
# |`sort_values`|02 · Preserve a reproducible baseline|
# |`sorted`|03 · Enforce a schema|
# |`StringIO`|24 · Release a defensible extract|
# |`strip`|04 · Parse raw codes|
# |`sum`|03 · Enforce a schema|
# |`to_csv`|24 · Release a defensible extract|
# |`to_datetime`|06 · Calendar meaning|
# |`to_numeric`|05 · Audit numeric conversions|
# |`value_counts`|11 · Predict join size by hand|
# |`where`|07 · Validate business ranges|
