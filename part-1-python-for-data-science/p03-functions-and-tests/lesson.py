# Python cell script · P03 · Programming and functions
# https://businessanalyticslab.github.io/mlpa/guides/P03.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/P03.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p03-functions-and-tests/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p03-functions-and-tests/practice.ipynb)
# # P03 · Programming and functions
#
# ### What happens at the discount boundary?
#
# A member has a ₹999 basket. Adding ₹1 unlocks ten percent off before a ₹80 voucher. Will that extra rupee make the bill larger?

# %%
for basket in [999, 1000]:
    saving = basket * 0.10 if basket >= 1000 else 0
    print(basket, max(0, basket - saving - 80))

# The bills are ₹919 and ₹820. Crossing the boundary saves ₹99 on the final bill. A program can follow a policy perfectly even when the policy rewards a surprising choice.
#
# **Check yourself.** What if the cashier tests eligibility after subtracting ₹80?
#
# **Reasoning.** The qualifying amount would be ₹920. The percentage would vanish. Order is part of the policy.
# ![Is the basket at least ₹1,000? Yes — Apply 10% first. No — Skip the percentage.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/P03.png)
# ### The full case
#
# A shop’s discount turns one extra rupee of purchases into a smaller bill. Can you specify a consistent policy, test its boundaries and catch errors before a cashier uses it?
#
# ### Before you begin
#
# Practise accessing list elements, comparing values and reading pairs first. Each function definition must run before a later call.
#
# Use the interactive guide to read, search and try the experiments without an account. For editable code, open the lesson in Colab, save a copy and run the first cell with Shift + Enter. The output belongs to the code directly above it. A saved result can remain visible after you disconnect. Run from the beginning whenever you reopen the notebook so that the names in memory match the examples.
#
# In Spyder, open the lesson script, place the cursor in the first block and use Run cell. Work down the file. Compare the console or Plots pane with the illustrated guide. For a local installation use the [course requirements](https://github.com/businessanalyticslab/mlpa/blob/main/requirements.txt). If a module cannot be found, check which Python interpreter your editor uses.
#
# ### Study plan
#
# | Session | Sections | Focus |
# |---|---|---|
# |1|01–06|Branch decisions|
# |2|07–12|Loops and functions|
# |3|13–18|Test and debug|
# |4|19–24|Delivery policies|
#
# Finish each session by explaining one output to a classmate without showing the code. After the four sessions, use sections 25–30 to test assumptions and the final assignment to make your own recommendation. In a short class, complete one session and one experiment, then use the worked answers for revision.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 25–31 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p03-functions-and-tests/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p03-functions-and-tests/lesson.py)
# ## 01 · Translate a promise into rules
#
# A shop advertises a ten percent reduction on baskets of at least ₹1,000. Members receive a further ₹80. No customer should receive money back for an ordinary purchase. Before writing code identify inputs, conditions, processing order and the output. Agree whether a threshold refers to the original basket or the amount after vouchers.

# %%
basket = 1000
member = True
print(basket >= 1000)

# ### Read the code
#
# **`print`**  A print call displays each argument from left to right. A comma separates arguments in the call. Python normally puts a space between displayed values and a newline after the last one. To reuse a calculation, give its value a name before printing it.

# %%
discount = basket * 0.1
print(discount)


# %%
print(max(0, basket - discount - 80))

# ### Read the code
#
# **`max`**  When applied to a sequence this retrieves its largest element under the chosen ordering. Matched maxima can be important even though one result is returned. Check for a tie before assigning a single winner.
# A member pays ₹820. A decision table should also contain a nonmember, a basket just below the boundary and a very small purchase. Examples reveal ambiguity sooner than a long policy description.
#
# **Check yourself.** What happens if the fixed voucher is applied before testing eligibility?
#
# **Reasoning.** The remaining basket is ₹920. If eligibility uses that amount the shopper loses the percentage entirely. Write the sequence into the policy.
# ## 02 · Boolean conditions
#
# A condition is an expression Python can evaluate as true or false. Equality checks a value while assignment binds a name. Combine predicates with and when every condition is required, or when one is sufficient and not when a condition must be reversed.

# %%
print(999 >= 1000, 1000 >= 1000, 1001 >= 1000)


# %%
print(member and basket >= 1000, member or basket > 1000)


# %%
blocked = True
print(member and not blocked)

# A strict greater-than test would exclude the first eligible customer. Keep business concepts in names so an auditor can read the condition. A nonempty text value such as "no" evaluates as true when used directly as a condition.
#
# **Check yourself.** How should a text membership flag be read?
#
# **Reasoning.** Normalise its case and spaces, check that it is an accepted response and compare explicitly with the positive value. Flag unknown codes separately.
# ## 03 · Branch with if and else
#
# An if statement runs an indented block only when its test passes. An else block handles the remaining cases. The colon starts the block and matching indentation identifies which commands belong together. Use four spaces consistently.

# %%
due = 1200
if due >= 1000:
    due *= 0.9
print(due)


# %%
if member:
    due -= 80
else:
    print("Standard checkout")
print(due)


# %%
if due < 0:
    due = 0
print(due)

# The first adjustment leaves ₹1,080. The membership adjustment leaves ₹1,000. The last check leaves the value unchanged. The final print is outside the conditional block, so it runs regardless of whether the floor was needed.
#
# **Check yourself.** Why initialise due before testing the threshold?
#
# **Reasoning.** If a smaller basket skips the branch, the cashier still needs a value to charge. In a notebook an old due may otherwise survive from the previous example.
# ## 04 · Choose between exclusive tiers
#
# Suppose a second percentage applies from ₹2,000. A chain of if, elif and else selects the first successful branch. A high basket also satisfies the lower threshold, so test the more restrictive tier first. Leave separate benefits outside this chain.

# %%
amount = 2300
if amount >= 2000:
    rate = 0.15
elif amount >= 1000:
    rate = 0.10
else:
    rate = 0
print(rate)


# %%
print(amount * (1 - rate))


# %%
print(amount * (1 - rate) - 80)

# The higher tier yields ₹1,955 before the voucher. Reversing the two tests would choose ten percent for every basket above ₹2,000 too. Two independent percentage tests might accidentally apply both reductions.
#
# **Check yourself.** Why use a separate test for membership?
#
# **Reasoning.** A member may qualify for either percentage tier or neither. The membership rule must run even after a tier has been selected.
# ## 05 · Short-circuit tests
#
# Conditions are evaluated from left to right. With and, a false first test makes the rest unnecessary. With or, a true first test is sufficient. Use this property to protect an operation that is valid only for particular inputs.

# %%
units = 0
print(units > 0 and basket / units > 100)


# %%
units = 5
print(units > 0 and basket / units > 100)


# %%
reply = ""
print(reply or "No response")

# The zero case never attempts division. The second case computes a ₹200 average. The final expression illustrates that or can return an operand directly. This is convenient for an empty label but dangerous when zero is a legitimate measurement.
#
# **Check yourself.** Would quantity or 1 preserve a recorded zero?
#
# **Reasoning.** It changes zero into one. Use an explicit missing-value test if a free sample or cancelled line can legitimately have zero quantity.
# ## 06 · Iterate over transactions
#
# A for loop takes one element at a time from an iterable. The loop variable is rebound on each pass. Initialise a running total once before entering the loop. Keep one print inside the loop while learning so you can follow the state changes.

# %%
baskets = [50, 999, 1000, 1200]
for x in baskets:
    print(x, x >= 1000)


# %%
running = 0
for x in baskets:
    running += x
    print(x, running)


# %%
print(running, sum(baskets))

# ### Read the code
#
# **`sum`**  Adding a collection is meaningful when its entries share a unit and refer to nonoverlapping contributions. For a table or array specify the direction if there is any ambiguity. For incomplete data inspect the missing-value policy.
# After the first two baskets the total is ₹1,049. It reaches ₹3,249 after all four. A final comparison with sum provides an independent check. Resetting the accumulator inside the loop would preserve only the last amount.
#
# **Check yourself.** How would you count qualifying baskets?
#
# **Reasoning.** Start at zero and increment once inside a qualifying branch. The two amounts at or above ₹1,000 should contribute exactly two.
# ## 07 · Generate test inputs
#
# range represents an integer sequence with an excluded stop. Use it to generate inputs around a policy boundary rather than typing many similar cases. A third argument supplies a nonzero step. enumerate supplies a counter alongside actual records.

# %%
print(list(range(998, 1003)))

# ### Read the code
#
# **`list`**  Converting an iterator into a list consumes it and saves the resulting elements. This is handy when inspecting a small sequence twice. It may allocate substantial memory when the source is large.
#
# **`range`**  A range represents integer values from the included start to the excluded stop in increments of the given step. It can represent a large test population without storing a separate list of all those values.

# %%
print(list(range(100, 39, -20)))


# %%
for number, x in enumerate(baskets, start=1):
    print(number, x)

# ### Read the code
#
# **`enumerate`**  This iterator supplies a counter and an item on each pass. A chosen starting number affects the displayed counter, leaving the underlying sequence positions unchanged. Use it to attach line numbers to an exception report.
# The first range tests five consecutive values. The second decreases until another step would cross 39. A display position starting at one helps a cashier identify a test receipt while underlying list positions still start at zero.
#
# **Check yourself.** How do you include paise in a range?
#
# **Reasoning.** Represent the amount in integer paise. The values 99999, 100000 and 100001 lie one paisa either side of the ₹1,000 boundary.
# ## 08 · Repeat until a target is reached
#
# A while loop is appropriate when the number of steps depends on the evolving result. An order packer adds ₹45 products until reaching a target. Identify what must change during each pass and how you know the loop will end.

# %%
subtotal = 880
added = 0
while subtotal < 1000:
    subtotal += 45
    added += 1
print(added, subtotal)


# %%
print(subtotal - 45 < 1000 <= subtotal)


# %%
print(subtotal * 0.9, subtotal * 0.9 - 880)

# Three items take the total to ₹1,015. After the reduction the customer pays ₹913.50. A positive increment guarantees progress in this example. Real inventory can run out, so a production loop also needs a stock limit.
#
# **Check yourself.** What if a free item is repeatedly added?
#
# **Reasoning.** The subtotal would never increase. Reject nonpositive increments or limit the number of attempts before beginning the loop.
# ## 09 · Skip or stop deliberately
#
# Incoming data contains a blank entry and an end marker. continue skips the remainder of one pass. break leaves the nearest loop altogether. The order of the checks matters because adding a text marker to a numeric total would fail.

# %%
feed = [100, None, 200, "END", 500]
accepted = []
for value in feed:
    if value == "END":
        break
    if value is None:
        continue
    accepted.append(value)
print(accepted)

# ### Read the code
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.

# %%
print(sum(accepted))


# %%
print([v for v in feed if isinstance(v, int)])

# ### Read the code
#
# **`isinstance`**  Supply a value and an expected class. This check accepts subclasses too. In Python a Boolean is a kind of integer, so inputs intended only for numerical quantities sometimes require a separate Boolean exclusion.
# The first result respects the marker. A type-only filter includes 500 appearing after the end of the batch. The two approaches implement different rules. Log skipped entries if their absence might affect totals.
#
# **Check yourself.** Why test is None instead of testing for a false value?
#
# **Reasoning.** A zero transaction may be valid. Identity with None singles out this particular missing marker without dropping zeros.
# ## 10 · Explore combinations
#
# Nested loops allow every basket to meet both membership conditions. The inner loop finishes for the first basket before the outer loop advances. A testing matrix exposes combinations that a single demonstration misses.

# %%
pairs = []
for x in [999, 1000]:
    for flag in [False, True]:
        pairs.append((x, flag))
print(pairs)


# %%
print([(x, m) for x in [999, 1000] for m in [False, True]])


# %%
print(len(pairs), len(set(pairs)))

# ### Read the code
#
# **`len`**  Length counts the outermost entries. For text it counts characters, for a list it counts items, for a DataFrame it counts rows and for a dictionary it counts distinct keys. Decide which unit of observation the result represents.
#
# **`set`**  A set keeps unique hashable members. Its iteration order is unsuitable for reconstructing arrival or priority. Use a sorted presentation when the report needs a stable display order.
# Two amounts and two flags give four distinct cases. Adding three membership tiers and five regions would multiply the work. Keep the small tests at decision boundaries and add larger samples for ordinary behaviour.
#
# **Check yourself.** Would zip produce the same four cases?
#
# **Reasoning.** Pairing two lists with zip produces two matched positions. A nested loop generates all combinations, which is what this test requires.
# ## 11 · Define a reusable function
#
# A function packages a rule under a name. A parameter is a placeholder in the definition. An argument supplies a value when the function is called. Definition creates the function. Its body runs each time a caller asks for a result.

# %%
def percentage(total):
    return 0.10 if total >= 1000 else 0


print(percentage(999))


# %%
print(percentage(1000), percentage(1200))


# %%
print([percentage(x) for x in baskets])

# The function returns a rate, so its caller still needs to multiply by the original amount. Choosing a name like percentage or discount_amount helps distinguish a fraction from rupees. Verify a value on each side of the threshold.
#
# **Check yourself.** Why keep the threshold in one place?
#
# **Reasoning.** A policy revision should require a single edit followed by tests. Repeated conditions scattered across reports are easy to update inconsistently.
# ## 12 · Return versus display
#
# Printing communicates with a reader. Returning supplies an object to the caller so another calculation can use it. A function that reaches the end without an explicit return supplies None. Observe the visible number and the stored value separately.

# %%
def announce(x):
    print(x * percentage(x))


result = announce(1000)
print(result)


# %%
def saving(x):
    return x * percentage(x)


print(saving(1000))


# %%
print(sum(saving(x) for x in baskets))

# Both functions can lead to 100 appearing on screen. Only the second returns that amount for aggregation. The four transactions earn ₹220 of percentage savings. The generator expression supplies each result to sum without saving another list.
#
# **Check yourself.** Why does an early return change later steps?
#
# **Reasoning.** Once a return executes the call ends. Any voucher logic below an unconditional return would be unreachable.
# ## 13 · Defaults and keyword arguments
#
# A default supplies a value when a caller omits an argument. Make the ordinary checkout the default and use named arguments for optional benefits. This makes examples such as member=True intelligible without memorising the argument order.

# %%
def checkout(total, member=False, voucher=80):
    due = total - saving(total)
    if member:
        due -= voucher
    return max(0, due)


print(checkout(1000))


# %%
print(checkout(1000, member=True))


# %%
print(checkout(1000, voucher=50, member=True))

# The three calls use identical percentage logic but different voucher amounts. Positional arguments are matched by order. Keyword arguments are matched by name. Keep mutable defaults such as an empty list out of a function signature unless sharing state is intentional.
#
# **Check yourself.** How can a default record list accidentally mix customers?
#
# **Reasoning.** Defaults are evaluated at definition time. Use None and create a fresh list inside each call to isolate its history.
# ## 14 · Local and external state
#
# A name assigned inside a function normally belongs to that call. A function can read an external value, which can create a dependency that is hard to see. Make adjustable business assumptions explicit arguments when comparing policies.

# %%
threshold = 1000


def qualifies(x, threshold):
    return x >= threshold


print(qualifies(950, 900))


# %%
print(threshold, qualifies(950, threshold))


# %%
print([qualifies(950, t) for t in [900, 950, 1000]])

# The first call uses a local threshold of 900. The external variable remains 1000. Changing the input is enough to test an alternative rule. External mutable objects can still be modified through references, so document side effects carefully.
#
# **Check yourself.** Why avoid changing a global threshold halfway through a report?
#
# **Reasoning.** Two identical-looking calls could use different assumptions depending on execution order. Store the threshold alongside each scenario.
# ## 15 · Return an audit trail
#
# A customer may ask how the final amount was calculated. Return a dictionary containing the starting amount, saving actually used and final charge. A voucher cannot remove more than the amount left after the percentage reduction.

# %%
def receipt(x, member=False):
    final = checkout(x, member)
    return {"gross": x, "saved": x - final, "net": final}


print(receipt(50, True))


# %%
print(receipt(1000, True))


# %%
print(sum(receipt(x, True)["saved"] for x in baskets))

# A ₹50 basket can use only ₹50 of a nominal ₹80 voucher. Summing nominal entitlements would exaggerate the campaign cost. The identity gross = saved + net provides an audit check for each receipt.
#
# **Check yourself.** What must the shop decide about the unused ₹30?
#
# **Reasoning.** The example assumes it expires. A carry-forward policy needs customer balances and an additional liability record.
# ## 16 · Validate inputs before calculation
#
# Negative sale values could represent refunds. A checkout function that accepts only purchases should reject them and direct the caller to a separate workflow. Python exceptions communicate that a normal result is unavailable. A meaningful message identifies the violated rule.

# %%
import math


def parse_amount(text):
    x = float(text)
    if not math.isfinite(x) or x < 0:
        raise ValueError("Enter a finite nonnegative basket")
    return x


print(parse_amount(" 95 "))

# ### Read the code
#
# **`import`**  An import makes another module available in the running process. An alias such as np is just a shorter local name. Run the import cell after every restart. If the module is missing, install the package in the environment used by this notebook.
#
# **`float`**  Floating-point conversion is useful for measured quantities and proportions. A successful conversion can still produce a special value such as infinity. Follow conversion with a range and finiteness check when handling external data.
#
# **`isfinite`**  This test rejects NaN and both positive and negative infinity. A valid finite number can still be out of range for the application. Combine the check with a domain constraint such as nonnegative distance.
#
# **`ValueError`**  This exception is appropriate when a value cannot fulfil the expected format or range. Include enough detail to locate the offending record and identify the expected form. Treat rejected records separately from genuine zero outcomes.

# %%
for text in ["-2", "unknown", "nan", "0"]:
    try:
        print(parse_amount(text))
    except ValueError as problem:
        print(text, problem)


# %%
print(checkout(parse_amount("1200"), True))

# Conversion errors and business-rule failures both appear as ValueError here. Catch only the anticipated category and preserve the input that failed. A broad exception handler can hide mistakes in the calculation itself.
#
# **Check yourself.** Why test finiteness separately?
#
# **Reasoning.** Special floating values such as NaN can evade simple comparisons. A cashier cannot collect an undefined or infinite amount.
# ## 17 · Design boundary tests
#
# A good test has a known expected result derived independently of the function under test. Examine the voucher floor, the percentage threshold and a larger basket. Test each with both membership states, then include broad properties that should hold for every ordinary purchase.

# %%
tests = [
    (50, True, 0),
    (999, True, 919),
    (1000, True, 820),
    (1200, False, 1080),
]
for x, m, want in tests:
    assert checkout(x, m) == want
print(len(tests), "examples pass")

# ### Read the code
#
# **`assert`**  An assertion states a condition that should hold if the calculation is correct. A false condition stops the example and points to the failed assumption. Test a known answer independently of the formula and retain explicit checks for invalid user input.

# %%
print(all(0 <= checkout(x, True) <= x for x in range(2001)))

# ### Read the code
#
# **`all`**  A universal check requires every supplied condition to succeed. An empty collection passes this test because no failing example exists. If a nonempty sample is required, test its size separately before reporting success.

# %%
print(all(checkout(x, True) <= checkout(x) for x in range(2001)))

# The first checks exact outcomes. The others cover many more values but test weaker requirements. A function that always returned zero would satisfy both broad checks. Use examples and invariants together.
#
# **Check yourself.** Would you require larger baskets always to cost more?
#
# **Reasoning.** The advertised threshold creates a jump downwards. That property would reject the stated policy. Raise the surprising result with the manager.
# ## 18 · Trace a logic error
#
# A colleague subtracts the voucher first and calculates a percentage using the new subtotal. Compare the two programs with identical inputs. A trace of intermediate values helps explain a difference instead of simply recording a failed test.

# %%
def reversed_rule(x):
    remaining = max(0, x - 80)
    return remaining - saving(remaining)


print(reversed_rule(1000))


# %%
print(
    [
        (x, checkout(x, True), reversed_rule(x))
        for x in [999, 1000, 1080, 1200]
    ]
)


# %%
print(next(x for x in range(2000) if checkout(x, True) != reversed_rule(x)))

# ### Read the code
#
# **`next`**  A call retrieves a single item from an iterator and advances it. With a filtered generator this can find the first counterexample without constructing all matches. Supply a default when the search may return no item.
# At ₹1,000 the reversed rule misses the percentage threshold. At ₹1,080 both rules grant a percentage, but the bases differ by ₹80. The resulting ₹8 discrepancy can persist even far above the threshold.
#
# **Check yourself.** Why find the first disagreement?
#
# **Reasoning.** A minimal counterexample narrows the search to one boundary. It is easier to explain to the manager than a large file of mismatches.
# ## 19 · Use modules and exact currency
#
# A module groups related functions and classes. Import the decimal tools to demonstrate a specified rounding convention. Represent currency from a string to avoid importing an approximate binary representation. Keep the rounding point in the written policy.

# %%
from decimal import Decimal, ROUND_HALF_UP

unit = Decimal("0.01")
print(Decimal("1.005").quantize(unit, rounding=ROUND_HALF_UP))

# ### Read the code
#
# **`Decimal`**  Use a quoted decimal literal when the starting quantity is specified exactly in writing. Constructing the same object from a float can preserve its earlier binary approximation. Decide where to round before calculating an invoice total.
#
# **`quantize`**  Supply a reference decimal with the desired exponent, such as 0.01 for two places. A separate rounding instruction resolves midpoint cases. Test positive charges and refunds if both appear in your workflow.

# %%
def money(x):
    return x.quantize(unit, rounding=ROUND_HALF_UP)


print(money(Decimal("19.95") * Decimal("0.90")))


# %%
print(2 * money(Decimal("1.005")), money(Decimal("1.005") * 2))

# Rounding each line gives 2.02 while rounding their combined amount gives 2.01. The difference comes from timing. Use one monetary representation throughout a production calculation and test the agreed convention on half-paisa cases.
#
# **Check yourself.** Can formatting alone enforce the rule?
#
# **Reasoning.** Formatting changes the string shown to a customer. The next computation still uses the underlying number. Apply the actual rounding operation where the policy requires it.
# ## 20 · Read and write records
#
# The head office receives a small comma-separated file. A context manager closes a file even if processing stops. Use an in-memory text stream for a repeatable example. Replace the stream with an opened local file when working on your own machine.

# %%
import csv
from io import StringIO

source = StringIO("id,total,member\n001,50,Y\n002,1000,N\n")
data = list(csv.DictReader(source))
print(data)

# ### Read the code
#
# **`StringIO`**  An in-memory text stream accepts the same reading and writing operations used by many file parsers. It allows a small reproducible test without depending on a local folder. Position matters if one stream is used for both writing and reading.
#
# **`DictReader`**  A comma-separated file can supply a dictionary for every record using the header names as keys. Check for absent or repeated headings and convert amounts deliberately. Numeric characters start as text under the ordinary reader settings.

# %%
charges = [
    (r["id"], checkout(parse_amount(r["total"]), r["member"] == "Y"))
    for r in data
]
print(charges)


# %%
output = StringIO()
writer = csv.writer(output)
writer.writerow(["id", "due"])
writer.writerows(charges)
print(output.getvalue())

# ### Read the code
#
# **`writerows`**  A CSV writer handles quoting and embedded separators for multiple rows. Supply an iterable of complete rows, with one entry for each field. Verify the exported result by reading it back through the intended parser.
# The reader uses the header as dictionary keys and supplies text fields. IDs keep leading zeros. For a local file use with open("orders.csv", encoding="utf-8", newline="") as source followed by an indented reading step. Validate the allowed membership codes before batch processing.
#
# **Check yourself.** What would happen if the text N were used directly as a Boolean?
#
# **Reasoning.** It is nonempty and therefore truthy. The customer would incorrectly receive a voucher.
# ## 21 · Transfer to delivery charges
#
# A courier charges ₹40 for the first two kilometres and ₹12 for every additional started kilometre. A premium account receives a ₹15 reduction. Convert the phrase “started kilometre” into a rounding rule and keep it separate from the minimum distance.

# %%
def delivery(km, premium=False):
    if km < 0:
        raise ValueError("Negative distance")
    blocks = math.ceil(max(0, km - 2))
    return 40 + 12 * blocks - (15 if premium else 0)


print(delivery(2))

# ### Read the code
#
# **`ceil`**  The ceiling is the smallest integer at least as large as the input. An exact multiple stays unchanged. Test a value just above a whole boundary when a single missing unit could make a plan infeasible.

# %%
print([delivery(k) for k in [1.9, 2, 2.01, 3, 3.01]])


# %%
print(delivery(3.01, premium=True))

# A distance of 3.01 km consumes two additional blocks, producing ₹64 before membership and ₹49 after it. Subtracting two after taking a ceiling can work for an integer allowance, but writing the free portion first communicates the policy more clearly.
#
# **Check yourself.** Which distances should a test suite cover?
#
# **Reasoning.** Include zero, just below and above two and three, an exact threshold, and a negative value that must be rejected.
# ## 22 · Compare policies as inputs
#
# A competitor charges a flat ₹55. The dispatch team wants to compare both policies on the same journeys. Python functions can be passed to another function. This lets us keep the journey population fixed while changing only the pricing rule.

# %%
distances = [1, 2, 2.5, 4, 7]


def flat(km):
    return 55


def quote(rule):
    return [rule(km) for km in distances]


print(quote(delivery))


# %%
print(quote(flat))


# %%
print(sum(quote(delivery)), sum(quote(flat)))

# A single total can hide which customers gain or lose. The flat policy earns more on short routes and less on long routes. A change in the mix of journeys could reverse the comparison even if both functions remain unchanged.
#
# **Check yourself.** How could you make quote more reusable?
#
# **Reasoning.** Pass the list of distances as a second parameter. The caller can then supply another day without editing external state.
# ## 23 · Produce an exception report
#
# A route import contains invalid distances. Keep the input position and reason for each rejection. A rejected route must never silently become a valid zero-distance delivery. Build separate lists for accepted values and errors so that every original entry has a destination.

# %%
routes = ["2", "-1", "unknown", "3.2"]
ok = []
errors = []
for i, text in enumerate(routes):
    try:
        ok.append((i, delivery(parse_amount(text))))
    except ValueError as reason:
        errors.append((i, str(reason)))
print(ok)

# ### Read the code
#
# **`str`**  The string constructor produces text representing a value. This is useful for a label or an ID. A numeric-looking string still follows text operations. Convert it back to a number only after checking the expected format.

# %%
print(errors)


# %%
assert len(routes) == len(ok) + len(errors)
print(sum(value for i, value in ok))

# Only the two accepted routes contribute revenue. The exceptions retain their original positions for correction. Counts balance even though the financial total remains incomplete. Add stable route IDs before combining multiple files.
#
# **Check yourself.** Should the subtotal be published as the whole day?
#
# **Reasoning.** Label it as confirmed charges on accepted routes and quantify the missing cases. Recompute after the dispatcher resolves them.
# ## 24 · Package the handover
#
# A function should state the unit of its inputs, the result and the behaviour for invalid cases. A docstring is the first string in a function body. It is available to a reader even when the function is imported by another program. A compact regression test protects the next change.

# %%
def premium_fee(km):
    """Return whole rupees for a premium trip of km kilometres. Negative distances raise ValueError."""
    return delivery(km, premium=True)


print(premium_fee.__doc__)


# %%
expected = [25, 37, 49]
actual = [premium_fee(x) for x in [2, 2.1, 3.1]]
print(actual)


# %%
assert expected == actual
print("Ready for peer review")

# A production module would keep callable definitions separate from a demonstration that reads files or prints output. A notebook should recreate the same results in a fresh runtime. Save the policy date and test inputs with the report.
#
# **Check yourself.** What if a reviewer proposes a ₹20 discount?
#
# **Reasoning.** Update the specification and the expected outputs independently. The three expected amounts become ₹20, ₹32 and ₹44. A failing old test is evidence of an intentional policy change.
# ## 25 · Watch the discount boundary
#
# The shop grants ten percent off baskets from ₹1,000. Members also receive ₹80 after the percentage calculation. Inspect a narrow band around the threshold. Trace the two paths and locate the one purchase where adding a rupee can reduce the final charge dramatically.
#
# ### How to run the six experiments
#
# Start with the question and make a prediction on paper. In the reader, drag the slider to test it. For a keyboard alternative, focus the slider and press an arrow key. The Python version gives you the full calculation and the data behind the picture.
#
# Each block defines a small calculator called compare. The number in its name identifies the experiment. The input x stands for one proposed setting. The two expressions after return give the two results for that setting, in the same order as the table headings. Try calling the function with one number before reading the diagram.
#
# The supplied plotting code repeats this calculation over a list of settings. The range ends just before its upper bound. Zip gathers the first answers into one series and the second answers into another. The vertical dotted line marks the starting choice. Use the three printed rows to check the low, starting and high settings. The table below includes nearby points so you can spot a sudden change.
#
# **Predict first.** Set basket (inr) to 1000. Estimate ordinary and member before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_1(x):
    return x * (0.9 if x >= 1000 else 1), max(
        0, x * (0.9 if x >= 1000 else 1) - 80
    )


settings = list(range(990, 1011, 1))
results = [compare_1(v) for v in settings]
first_series, second_series = zip(*results)
for v in [990, 1000, 1010]:
    amount_a, amount_b = compare_1(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Ordinary", color="#006b62", lw=2.5)
ax.plot(
    settings, second_series, label="Member", color="#39499b", ls="--", lw=2.2
)
ax.axvline(1000, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Basket (INR)", title="Watch the discount boundary")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Basket (INR) | Ordinary | Member |
# |---:|---:|---:|
# | 990 | 990 | 910 |
# | 999 | 999 | 919 |
# | 1,000 | 900 | 820 |
# | 1,001 | 900.9 | 820.9 |
# | 1,010 | 909 | 829 |
#
# Between settings 999 and 1001, **ordinary** changes by -98.100 and **member** by -98.100.
#
# Both lines fall at the threshold. Eligibility is evaluated on the original amount. The membership gap stays at ₹80 throughout this window. Automatic tests of monotonicity would flag this deliberate jump and need to be reviewed with the policy owner.
#
# **Check yourself.** Why include ₹999 and ₹1,000 in the same test?
#
# **Reasoning.** A greater-than condition can pass ordinary tests on either side and still be wrong at exactly ₹1,000. The member pays ₹919 and ₹820 respectively.
# ## 26 · Find unused voucher value
#
# A customer redeems an ₹80 benefit on a small basket. The coupon is limited to the cost of the goods and unused value expires. Calculate what the customer pays and the part of the nominal voucher they actually receive. Use separate functions when the two quantities feed different reports.
#
# **Predict first.** Set small basket to 50. Estimate final charge and voucher used before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_2(x):
    return max(0, x - 80), min(80, x)


settings = list(range(0, 161, 5))
results = [compare_2(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 50, 160]:
    amount_a, amount_b = compare_2(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Final charge", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Voucher used",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(50, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Small basket", title="Find unused voucher value")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Small basket | Final charge | Voucher used |
# |---:|---:|---:|
# | 0 | 0 | 0 |
# | 45 | 0 | 45 |
# | 50 | 0 | 50 |
# | 55 | 0 | 55 |
# | 80 | 0 | 80 |
# | 160 | 80 | 80 |
#
# Between settings 45 and 55, **final charge** changes by +0.000 and **voucher used** by +10.000.
#
# The two amounts add back to the basket. Below the benefit limit the amount redeemed grows one-for-one with purchases. Above it the voucher remains fixed. A max operation on the final price alone can leave an incorrect report if the discount is always logged as ₹80.
#
# **Check yourself.** How much is actually given away on a ₹35 sale?
#
# **Reasoning.** ₹35. Logging ₹80 would exaggerate campaign expenditure by ₹45. If unused value carries over, create a separate balance.
# ## 27 · Order the conditions
#
# Compare a program that tests eligibility before any benefit with another that subtracts the member voucher before deciding whether to grant a percentage. Use a range wide enough to observe where the second rule starts granting the percentage. Preserve full precision until display.
#
# **Predict first.** Set member basket to 1050. Estimate original first and voucher first before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_3(x):
    return x * (0.9 if x >= 1000 else 1) - 80, (x - 80) * (
        0.9 if x - 80 >= 1000 else 1
    )


settings = list(range(950, 1151, 10))
results = [compare_3(v) for v in settings]
first_series, second_series = zip(*results)
for v in [950, 1050, 1150]:
    amount_a, amount_b = compare_3(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Original first", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Voucher first",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(1050, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Member basket", title="Order the conditions")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Member basket | Original first | Voucher first |
# |---:|---:|---:|
# | 950 | 870 | 870 |
# | 1,040 | 856 | 960 |
# | 1,050 | 865 | 970 |
# | 1,060 | 874 | 980 |
# | 1,150 | 955 | 963 |
#
# Between settings 1040 and 1060, **original first** changes by +18.000 and **voucher first** by +20.000.
#
# From ₹1,000 through just below ₹1,080 the second rule grants only the voucher. Once both grant the percentage a smaller discrepancy remains. The same ten percent is being applied to different bases. Debug the earliest divergent intermediate value before editing code.
#
# **Check yourself.** At ₹1,100 why does the difference remain ₹8?
#
# **Reasoning.** One program calculates ten percent of ₹1,100, the other ten percent of ₹1,020. Ten percent of the ₹80 difference is ₹8.
# ## 28 · Choose one offer or stack them
#
# A manager proposes allowing the single larger eligible benefit. To compare it with the existing rule compute both offers from the original basket, choose the larger one for the new rule and apply the same zero floor in both cases.
#
# **Predict first.** Set member spend to 1200. Estimate stacked and single best before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_4(x):
    return max(0, x - 80 - (0.1 * x if x >= 1000 else 0)), max(
        0, x - max(80, 0.1 * x if x >= 1000 else 0)
    )


settings = list(range(0, 2001, 50))
results = [compare_4(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 1200, 2000]:
    amount_a, amount_b = compare_4(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Stacked", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="Single best",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(1200, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Member spend", title="Choose one offer or stack them")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Member spend | Stacked | Single best |
# |---:|---:|---:|
# | 0 | 0 | 0 |
# | 1,000 | 820 | 900 |
# | 1,150 | 955 | 1,035 |
# | 1,200 | 1,000 | 1,080 |
# | 1,250 | 1,045 | 1,125 |
# | 2,000 | 1,720 | 1,800 |
#
# Between settings 1150 and 1250, **stacked** changes by +90.000 and **single best** by +90.000.
#
# Below eligibility the programs agree. At ₹1,200 the new rule saves the shop the entire ₹80 voucher relative to stacking, provided the customer still purchases. A program comparing historical bills can quantify a price change without predicting how the customer will respond.
#
# **Check yourself.** Can the gap exceed ₹80 with these rules?
#
# **Reasoning.** No. The percentage already exceeds ₹80 at every qualifying basket. The only additional reduction available under stacking is the fixed voucher.
# ## 29 · Charge for a started kilometre
#
# The courier includes the first two kilometres in ₹40 and charges ₹12 for every additional started kilometre. A junior programmer truncates the distance instead. Take distance in tenths of a kilometre to make threshold tests exact. The remainder of division by ten indicates a partially travelled kilometre.
#
# **Predict first.** Set distance in tenths of km to 31. Estimate round upwards and truncate before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_5(x):
    return 40 + 12 * ((max(0, x - 20) + 9) // 10), 40 + 12 * (
        max(0, x - 20) // 10
    )


settings = list(range(10, 61, 1))
results = [compare_5(v) for v in settings]
first_series, second_series = zip(*results)
for v in [10, 31, 60]:
    amount_a, amount_b = compare_5(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Round upwards", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Truncate",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(31, color="#a24a11", lw=1, ls=":")
ax.set(
    xlabel="Distance in tenths of km", title="Charge for a started kilometre"
)
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Distance in tenths of km | Round upwards | Truncate |
# |---:|---:|---:|
# | 10 | 40 | 40 |
# | 30 | 52 | 52 |
# | 31 | 64 | 52 |
# | 32 | 64 | 52 |
# | 35 | 64 | 52 |
# | 60 | 88 | 88 |
#
# Between settings 30 and 32, **round upwards** changes by +12.000 and **truncate** by +0.000.
#
# The two methods agree at exact whole kilometres above the allowance. Just beyond each boundary the truncated calculation undercharges by one complete block. A test suite containing only whole kilometres would miss the defect entirely.
#
# **Check yourself.** Which two adjacent inputs show the first disagreement?
#
# **Reasoning.** At 20 tenths both charge ₹40. At 21 the correct charge is ₹52 while truncation stays at ₹40. State the distance units clearly on the receipt.
# ## 30 · A competing flat fee
#
# A second courier offers a flat ₹55 for eligible trips. Compare it with the regular block pricing. Identify the first distance at which a customer would save money under the flat plan. A range of journey lengths is more informative than comparing the two prices at one average distance.
#
# **Predict first.** Set distance in tenths of km to 40. Estimate block price and flat price before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_6(x):
    return 40 + 12 * ((max(0, x - 20) + 9) // 10), 55


settings = list(range(10, 81, 1))
results = [compare_6(v) for v in settings]
first_series, second_series = zip(*results)
for v in [10, 40, 80]:
    amount_a, amount_b = compare_6(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Block price", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="Flat price",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(40, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Distance in tenths of km", title="A competing flat fee")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Distance in tenths of km | Block price | Flat price |
# |---:|---:|---:|
# | 10 | 40 | 55 |
# | 39 | 64 | 55 |
# | 40 | 64 | 55 |
# | 41 | 76 | 55 |
# | 45 | 76 | 55 |
# | 80 | 112 | 55 |
#
# Between settings 39 and 41, **block price** changes by +12.000 and **flat price** by +0.000.
#
# The block price is ₹52 at exactly three kilometres and ₹64 immediately above it. There is no journey length with a ₹55 block charge. A comparison function should permit the preferred plan to change without requiring an equality case.
#
# **Check yourself.** What changes with a ₹15 reduction on the block plan?
#
# **Reasoning.** The plan remains cheaper through four kilometres, where the premium charge is ₹49. Just above four it reaches ₹61 and the flat fee wins.
# ### Debugging lab · Why did the answer change?
#
# An event organiser sends you a screenshot showing that a hundred tickets cover a room hire of ₹2,000. You can see a ticket price of ₹50 and a printing cost of ₹35. Before you recreate the calculation, estimate the amount one ticket leaves for hire. Each one contributes fifteen rupees. A hundred tickets would therefore leave fifteen hundred rupees and a shortfall of five hundred. How did the organiser get a different answer?
#
# A notebook keeps a working memory of names and values. If you change a number in a cell, the text on the screen changes immediately. The value in memory changes when you execute the cell. Any amounts previously calculated from that name remain in memory until their own lines run again. Recreate that sequence deliberately. Trace each name on paper, crossing out the previous value whenever an assignment runs.

# %%
ticket = 50
printing = 30
left = ticket - printing
printing = 35
print(ticket, printing, left, 100 * left - 2000)

# Read the last two numbers together. The stored contribution is twenty and the stored calculation just covers the hire. The third line ran while printing was thirty. The fourth line updated a single name. Python has no instruction to revisit the third line. Move the calculation below the last change and compare both versions side by side.

# %%
fresh = ticket - printing
print("Stored", left, "Updated", fresh)
print("Difference over 100 tickets", 100 * (fresh - left))
assert fresh + printing == ticket

# The assertion checks an accounting identity. Every rupee in the ticket must go either to printing or to the remaining contribution in this simplified model. Try substituting left for fresh in a copy of the final line. The failure directs attention to an inconsistency before any money is committed. Restore the working version afterwards.
#
# ### Reproduce a disagreement
#
# Take turns with a partner. One person chooses a revised printing cost and runs only the input line. The other records the visible price, stored contribution and expected total independently. Agree on a rule for which cells must run before the team shares a new screenshot. Now restart the session and run the corrected lines in order. A restart removes old variables. It cannot repair a wrong order written into the program.
#
# If you have studied functions, wrap the entire calculation in a function of ticket price, printing cost and attendance. Return the balance after hire and test the boundary where the two sides agree. The smallest check is a hundred tickets at the original printing cost. The revised price is a useful second check because the first alone would pass with a calculator that always returned zero.
# ## 31 · Classroom case
#
# Can two discounts be combined?
# ### Turn a policy into a sequence of decisions
#
# A cashier must answer three questions in order. Is the basket valid? Is the percentage offer earned? Is the customer a member? Try this trace before looking at code.
#
# | Point in the calculation | Value of total | Value of due |
# |---|---:|---:|
# | A member brings a ₹1,200 basket | 1,200 | 1,200 |
# | After the percentage offer | 1,200 | 1,080 |
# | After the member benefit | 1,200 | 1,000 |
#
# Preserving the original total matters because eligibility refers to what was purchased. Changing that input while computing the discount can make a customer fail an eligibility test they had already passed.
#
# ### Learn to read a function call
#
# `def` introduces a named procedure. The names between parentheses are parameters. When you call `bill(1200, True)`, the function receives these two values for this call. A default such as `member=False` saves you from specifying the ordinary case. Variables created inside the function are local. A new call starts its own calculation.
#
# `return` ends the call and hands a value to the caller. `print` merely displays something. If a function only prints a bill, another function cannot use that displayed number as the amount payable. It receives `None` without an explicit return.
#
# **Debug a boundary.** Indenting the membership deduction inside the percentage block would deny membership benefits to a ₹500 basket. An ordinary member with that basket should pay ₹420. Test this case and an invalid negative input separately. A negative input should raise a clear exception, since a refund follows different rules.
# ### Translate a promise
# A comparison produces True or False. The colon opens an indented block. The ≥ boundary matters for customers spending exactly ₹1,000.

# %%
basket = 1000
print(basket >= 1000, basket > 1000)
if basket >= 1000:
    print("Eligible for 10%")

# ### Specify a policy before coding
#
# |Basket (₹)|Member?|Expected bill (₹)|
# |---|---|---|
# |999|No|999|
# |1,000|No|900|
# |1,000|Yes|820|
# |50|Yes|0|
#
# These are acceptance tests. If the owner changes the order of discounts, rewrite expected results before editing the function.
# ### Package the rule
# A function accepts parameters and returns a value to its caller. Two independent if statements allow both discounts. An elif would skip the second test after a successful first one.

# %%
def bill(total, member=False):
    if total < 0:
        raise ValueError("Use the returns workflow")
    due = total
    if total >= 1000:
        due = total * .9
    if member:
        due -= 80
    return round(max(due, 0), 2)

for total in [50,999,1000,1200]:
    print(total, bill(total), bill(total, True))

# A ₹1,000 member pays ₹820. The same order with ₹80 subtracted first and a percentage applied to the remaining ₹920 would cost ₹828 if eligibility were fixed. State the order explicitly.
# ### Test the edges
# An assertion stops execution when its condition fails. Test both sides of the threshold and the floor. Use integer paise or decimal arithmetic for production billing.

# %%
assert bill(999) == 999
assert bill(1000,True) == 820
assert bill(50,True) == 0
print("Three checks passed")
import matplotlib.pyplot as plt
values = list(range(900,1101))
plt.plot(values,[bill(v,True) for v in values])
plt.xlabel("Basket (INR)")
plt.ylabel("Member pays (INR)")
plt.title("A bigger basket can produce a smaller bill")
plt.show()

# A member pays ₹919 at ₹999 but ₹820 at ₹1,000. Discuss whether the shop expects customers to add cheap items to cross the threshold.
# ### In class · 15 minutes
# Replace stacking with the single larger discount. Write a new function and three assertions. At ₹1,000 compare the two policies for a member. Include a basket below ₹80.
#
# **Exit question** · Which condition includes exactly ₹1,000? Choose between “total >= 1000” and “total > 1000”. Defend your answer before checking the interactive reader.
# ## 32 · Independent assignment
#
# Replace the two reductions with the single larger eligible one. Verify a small member purchase, both sides of the threshold and a nonmember transaction. Explain what would change if the policy used the lower discount.
#
# Include your code, a small evidence table and a two-sentence decision. State the assumption that would most change your answer.
#
# **Discussion.** Why can two correctly coded policies disagree even when both use the advertised rates?
# ### Worked solution

# %%
def single(total, member=False):
    percentage = 0.1 * total if total >= 1000 else 0
    voucher = 80 if member else 0
    return max(0, total - max(percentage, voucher))


for x, m, answer in [
    (50, True, 0),
    (999, True, 919),
    (1000, True, 900),
    (1200, False, 1080),
]:
    assert single(x, m) == answer
    print(x, m, answer)

# The member now pays ₹900 on the thousand-rupee basket. The ₹100 percentage saving wins over the voucher. The smaller basket still reaches the floor. Choosing the lower offer would need a rule about eligibility, since an unavailable offer should never win merely because its stored amount is zero.
# ### Method index
#
# |Name|First explained in|
# |---|---|
# |`all`|17 · Design boundary tests|
# |`append`|09 · Skip or stop deliberately|
# |`assert`|17 · Design boundary tests|
# |`ceil`|21 · Transfer to delivery charges|
# |`Decimal`|19 · Use modules and exact currency|
# |`DictReader`|20 · Read and write records|
# |`enumerate`|07 · Generate test inputs|
# |`float`|16 · Validate inputs before calculation|
# |`import`|16 · Validate inputs before calculation|
# |`isfinite`|16 · Validate inputs before calculation|
# |`isinstance`|09 · Skip or stop deliberately|
# |`len`|10 · Explore combinations|
# |`list`|07 · Generate test inputs|
# |`max`|01 · Translate a promise into rules|
# |`next`|18 · Trace a logic error|
# |`print`|01 · Translate a promise into rules|
# |`quantize`|19 · Use modules and exact currency|
# |`range`|07 · Generate test inputs|
# |`set`|10 · Explore combinations|
# |`str`|23 · Produce an exception report|
# |`StringIO`|20 · Read and write records|
# |`sum`|06 · Iterate over transactions|
# |`ValueError`|16 · Validate inputs before calculation|
# |`writerows`|20 · Read and write records|
