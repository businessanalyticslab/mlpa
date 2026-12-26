# Python cell script · P01 · Python foundations
# https://businessanalyticslab.github.io/mlpa/guides/P01.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/P01.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p01-variables-and-break-even/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p01-variables-and-break-even/practice.ipynb)
# # P01 · Python foundations
#
# ### Will the stall cover rent?
#
# A ₹40 drink costs ₹18 to make. After 81 sales, will the club cover ₹1,800 of rent? Try one extra sale.

# %%
print(81 * (40 - 18) - 1800)
print(82 * (40 - 18) - 1800)

# At 81 sales the club is ₹18 short. The next drink adds ₹22 and leaves ₹4. This is why the team needs a whole number of sales.
#
# **Check yourself.** Change the ingredient cost to ₹20. How many drinks now cover rent?
#
# **Reasoning.** You need 90 cups. The smaller contribution has to cover the same fixed payment.
# ![Price minus cost is positive? Yes — Cover fixed rent. No — Revise the offer.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/P01.png)
# ### The full case
#
# A festival stall has one afternoon to recover its rent. What does a Python calculation have to get right before the club can trust a booking decision?
#
# ### Before you begin
#
# No previous programming is assumed. Have a calculator or a piece of paper nearby.
#
# Use the interactive guide to read, search and try the experiments without an account. For editable code, open the lesson in Colab, save a copy and run the first cell with Shift + Enter. The output belongs to the code directly above it. A saved result can remain visible after you disconnect. Run from the beginning whenever you reopen the notebook so that the names in memory match the examples.
#
# In Spyder, open the lesson script, place the cursor in the first block and use Run cell. Work down the file. Compare the console or Plots pane with the illustrated guide. For a local installation use the [course requirements](https://github.com/businessanalyticslab/mlpa/blob/main/requirements.txt). If a module cannot be found, check which Python interpreter your editor uses.
#
# ### Study plan
#
# | Session | Sections | Focus |
# |---|---|---|
# |1|01–06|First commands|
# |2|07–12|Revenue and costs|
# |3|13–18|Test decisions|
# |4|19–24|A film screening|
#
# Finish each session by explaining one output to a classmate without showing the code. After the four sessions, use sections 25–30 to test assumptions and the final assignment to make your own recommendation. In a short class, complete one session and one experiment, then use the worked answers for revision.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 25–31 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p01-variables-and-break-even/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p01-variables-and-break-even/lesson.py)
# ## 01 · A first conversation with Python
#
# A customer hands you ₹100 for two ₹40 drinks. You can already solve the problem. Learning to program means spelling out the operations so another person can change the inputs and reproduce the answer. Python reads an expression, computes a value and passes it to print. Parentheses mark the arguments supplied to that function. Quotation marks keep a message together as text.

# %%
print("Festival café")

# ### Read the code
#
# **`print`**  A print call displays each argument from left to right. A comma separates arguments in the call. Python normally puts a space between displayed values and a newline after the last one. To reuse a calculation, give its value a name before printing it.

# %%
print(2 * 40)


# %%
print("Change in rupees", 100 - 2 * 40)

# The first command displays a label. The second multiplies two numbers. In the third, a comma separates two things to display. The quotation marks disappear because they described the boundary of the text. Multiplication happens before subtraction.
#
# **Check yourself.** What change should you give for three drinks and ₹150?
#
# **Reasoning.** ₹30. Replace both cash received and the number sold. Changing only the quantity would give a misleading negative answer.
# ## 02 · Choose where code runs
#
# A notebook stores blocks of prose and executable cells. The kernel is the running Python process that remembers values. In Colab, open a copy and use Shift+Enter on a code cell. In Spyder open the supplied script, select the first cell between the percent markers and run that cell in the IPython console. A file can survive after its running process has ended.

# %%
import sys

print(sys.version_info.major, sys.version_info.minor)

# ### Read the code
#
# **`import`**  An import makes another module available in the running process. An alias such as np is just a shorter local name. Run the import cell after every restart. If the module is missing, install the package in the environment used by this notebook.

# %%
print("first line")
print("second line")


# %%
print("One", "Two", sep=" → ")

# Your version numbers can differ from the saved example. Two calls usually produce two lines because print adds a newline. The keyword argument sep changes the separator within one call. In a notebook a final bare expression may display automatically. Explicit printing also shows the answer in a script.
#
# **Check yourself.** Why can a page of earlier results be visible after a restart?
#
# **Reasoning.** Outputs were saved with the document. The new process still needs to run the assignments. Run all from the beginning before submitting.
# ## 03 · Names and assignment
#
# A stall has a selling price and a cost per cup. Give them different names because they represent different measurements even when the numbers happen to coincide. The equals sign in an assignment first evaluates its right side, then binds the name on the left. Read it as “let this name refer to that value”.

# %%
price = 40
print(price)


# %%
cost = 18
margin = price - cost
print(margin)


# %%
print(price, cost, margin)

# The margin stores the result 22. It does not store a rule that watches price forever. Names are case sensitive. A descriptive name such as cost_per_cup communicates units better than x when a workbook contains several costs. Start names with a letter or underscore and leave spaces out.
#
# **Check yourself.** Can you put the number 40 on the left of an assignment?
#
# **Reasoning.** A literal already has a fixed meaning. Assign to a name such as price. To ask whether two quantities match use a double equals sign.
# ## 04 · Execution order and stale results
#
# A volunteer updates the poster to ₹45. Your worksheet still says that each cup contributes ₹22. Trace what is in memory after each statement. A notebook can run cells in any order, which is convenient for experimentation and dangerous for an audit.

# %%
new_price = 40
spread = new_price - cost
print(spread)


# %%
new_price = 45
print(new_price, spread)


# %%
spread = new_price - cost
print(new_price, spread)

# The middle output contains 45 and 22 together. Python has followed the commands exactly. Only the final calculation updates the contribution to 27. This is why a teaching notebook places assumptions near the beginning and derived numbers below them.
#
# **Check yourself.** How would you check a notebook handed over by a classmate?
#
# **Reasoning.** Save a copy, restart the runtime, run all cells in order and compare the result with the decision note. A hidden variable from an earlier session will then surface.
# ## 05 · Recognise data types
#
# A type determines what operations a value supports. Use integers for whole counts, floating-point numbers for approximate fractional measurements, strings for text and Boolean values for yes or no. A receipt number is often better kept as a string even though its characters are digits. Leading zeros might identify a register.

# %%
print(type(40), type(40.0))

# ### Read the code
#
# **`type`**  Read a type as a contract for operations. Two objects can print nearly identically while behaving differently under addition or multiplication. Check the actual type of a surprising result before rewriting the surrounding formula.

# %%
print(type("0040"), type(True))


# %%
print(40 + 2, "40" + "2", "40" * 2)

# The same plus symbol adds two numbers and joins two strings. Multiplying a string by two repeats it. A price copied as text can therefore produce a plausible-looking but completely incorrect bill. Inspect types whenever a calculation seems to join digits.
#
# **Check yourself.** Should a phone number be converted to an integer for arithmetic?
#
# **Reasoning.** Keep it as text. Adding phone numbers has no business meaning and conversion could discard a prefix.
# ## 06 · Read user input safely
#
# A call to input pauses for a reply and gives back text. To try it manually, replace the first assignment with reply = input("Cups sold? "). Here a saved reply lets the entire chapter execute unattended. The conversion step is identical. Separate what the user entered from the value used for arithmetic.

# %%
reply = " 08 "
print(repr(reply))

# ### Read the code
#
# **`repr`**  A representation makes invisible features such as leading spaces, line breaks and quote boundaries easier to detect. Compare it with the plain printed text when two names look the same but an equality check fails.

# %%
cups = int(reply.strip())
print(cups, cups * price)

# ### Read the code
#
# **`int`**  The integer constructor parses a whole-number string or truncates a fractional numeric input towards zero. It cannot decide whether rounding up, rounding down or rejecting a fraction suits the business rule. Make that choice explicitly.
#
# **`strip`**  With no arguments this string method removes surrounding whitespace, preserving spaces inside the text. It returns a new string. Passing a string argument removes any of its characters at the ends, which can be surprising when removing a full prefix.

# %%
amount = float("18.75")
print(amount, int(amount))

# ### Read the code
#
# **`float`**  Floating-point conversion is useful for measured quantities and proportions. A successful conversion can still produce a special value such as infinity. Follow conversion with a range and finiteness check when handling external data.
# repr reveals boundaries and whitespace. strip removes surrounding spaces. int converts a valid integer string. Converting a fractional number to int discards the fractional part towards zero. That is dangerous when the quantity needed to cover a cost must be rounded upwards.
#
# **Check yourself.** Would int("8.5") give eight cups?
#
# **Reasoning.** It raises a conversion error. Ask for a whole count. Silently removing half a cup could hide a unit mismatch such as litres entered instead of servings.
# ## 07 · Arithmetic and units
#
# Write the unit beside each input before calculating. Cups times rupees per cup yields rupees. One afternoon’s rent is already in rupees. It enters once. Confusing a total with a per-unit charge can move a project from profitable to apparently impossible.

# %%
rent = 1800
sold = 90
print(sold * price)


# %%
ingredients = sold * cost
print(ingredients, rent + ingredients)


# %%
profit = sold * margin - rent
print(profit)

# Revenue is ₹3,600. Ingredient spending is ₹1,620. With rent the total cost is ₹3,420, leaving ₹180. Reconstruct the same answer by subtracting rent from 90 contributions of ₹22 each. Two independent routes make a useful check.
#
# **Check yourself.** What happens at zero sales?
#
# **Reasoning.** Revenue and ingredient spending fall to zero under our assumptions. Rent remains payable, so the result is a loss of ₹1,800.
# ## 08 · Order of operations
#
# Operators do not all have equal priority. Parentheses let you group a business idea explicitly. Powers bind more tightly than multiplication, then multiplication and division come before addition and subtraction. When operations share a level such as multiplication and division, work from left to right.

# %%
print(90 * 40 - 18)


# %%
print(90 * (40 - 18))


# %%
print(2**3, (2 + 3) ** 2, 2 + 3**2)

# In the first expression only ₹18 has been deducted for the whole afternoon. The second charges that amount on each cup. The last comparison gives 25 and 11. In Python two asterisks mean exponentiation. The caret has a different meaning.
#
# **Check yourself.** Why is 90 × 40 − 90 × 18 also valid?
#
# **Reasoning.** The distributive property spreads the quantity over both prices. Both formulas give ₹1,980 before rent.
# ## 09 · Division and whole packs
#
# Cups come in cartons of twelve. True division tells us the exact ratio. Floor division counts complete groups for nonnegative inputs and the remainder tells us how much is left outside those groups. Decide whether you are packing finished groups or buying enough supplies.

# %%
print(90 / 12, 90 // 12, 90 % 12)


# %%
packs, loose = divmod(90, 12)
print(packs * 12 + loose)

# ### Read the code
#
# **`divmod`**  The two returned numbers satisfy dividend = divisor × quotient + remainder. Use unpacking to give each a meaningful name. For positive quantities, the leftover part must be smaller than the group size.

# %%
import math

print(math.ceil(90 / 12), math.floor(90 / 12))

# ### Read the code
#
# **`ceil`**  The ceiling is the smallest integer at least as large as the input. An exact multiple stays unchanged. Test a value just above a whole boundary when a single missing unit could make a plan infeasible.
#
# **`floor`**  The floor is the greatest integer no larger than the input. For negative values it can differ from truncation. For example, the floor of −1.2 is −2 while integer conversion gives −1.
# Seven full cartons cover 84 cups and leave six unfilled orders. Buying eight cartons covers all 90 and leaves six spare. The equal numbers of uncovered and spare cups here are a coincidence of the chosen demand.
#
# **Check yourself.** What changes at 85 cups?
#
# **Reasoning.** Seven complete cartons and one uncovered cup still require eight cartons. Eleven cups remain spare. Rounding the ratio to the nearest integer would leave the final buyer without a cup.
# ## 10 · Money and precision
#
# Most decimal fractions have no exact finite binary representation. A floating-point calculation can therefore differ from a hand-written decimal by a tiny amount. For an estimate this usually has little effect. For a receipt comparison choose an explicit unit and rounding convention.

# %%
print(0.1 + 0.2, 0.1 + 0.2 == 0.3)


# %%
print(math.isclose(0.1 + 0.2, 0.3), 10 + 20 == 30)

# ### Read the code
#
# **`isclose`**  A tolerance comparison allows small representation differences. For measurements close to zero choose an absolute tolerance in the correct unit. For values of very different scales a relative tolerance can be more meaningful.

# %%
from decimal import Decimal

print(Decimal("0.10") + Decimal("0.20"))

# ### Read the code
#
# **`Decimal`**  Use a quoted decimal literal when the starting quantity is specified exactly in writing. Constructing the same object from a float can preserve its earlier binary approximation. Decide where to round before calculating an invoice total.
# Integer paise keep additions exact. Decimal created from strings represents these decimal amounts directly. isclose asks whether approximate values are within tolerance. For differences close to zero set an absolute tolerance suited to the unit being measured.
#
# **Check yourself.** Does displaying two decimal places fix the stored amount?
#
# **Reasoning.** Formatting changes the presentation. Decide separately whether each line or only the final receipt should be rounded, then apply that rule before reconciliation.
# ## 11 · Build a readable receipt
#
# An f-string contains expressions inside braces. Python evaluates those expressions when it builds the string. A format specification after the colon controls presentation, including decimal places, grouping and alignment. Keep the underlying variables numeric for later analysis.

# %%
print(f"{sold} cups at ₹{price} each")


# %%
print(f"Revenue ₹{sold * price:,.2f}")


# %%
print(f"{'Profit':<12}{profit:>8,.2f}")

# The comma requests thousands grouping and .2f requests two digits after the decimal. The final example reserves space for a left-aligned label and a right-aligned amount. Monospaced text preserves that alignment in a console.
#
# **Check yourself.** Why avoid storing a formatted price as the main price?
#
# **Reasoning.** A currency symbol and grouping comma turn a number into text. Use the numeric variable for calculations and format it only when producing an output.
# ## 12 · Percentages and bases
#
# The café wants to describe its ₹22 contribution as a percentage. A margin rate divides by selling price. A markup rate divides by cost. The numerator is identical but the questions differ. Choose a denominator that corresponds to the audience’s decision.

# %%
print(f"Margin {margin / price:.1%}")


# %%
print(f"Markup {margin / cost:.1%}")


# %%
print(f"After rent {profit / (sold * price):.1%}")

# The café keeps 55% of revenue before rent and 5% after rent at 90 sales. Markup exceeds 100% because the contribution is larger than the ingredient cost. Percentage formatting already multiplies the fraction by 100.
#
# **Check yourself.** If a rate goes from 5% to 6%, how large is the change?
#
# **Reasoning.** It increases by one percentage point, equivalent to 20% relative to its original value. Specify which expression your report uses.
# ## 13 · Ask a yes or no question
#
# A comparison produces a Boolean. Compare revenue with all costs to ask whether the event covers its commitments. Use equality when testing an exact match, inequality for a difference and an inclusive comparison when the threshold itself qualifies.

# %%
print(profit > 0, profit == 0, profit != 0)


# %%
capacity = 100
print(0 <= sold <= capacity)


# %%
print(profit >= 0 and sold <= capacity)

# Chained comparisons express a range. The final expression combines the financial and operational constraints. A model can predict a surplus at 130 cups, but the current cart cannot produce them. Always pair a numeric target with its feasibility conditions.
#
# **Check yourself.** Would you accept exactly zero profit?
#
# **Reasoning.** A break-even rule includes it. A rule requiring a surplus uses a strict greater-than comparison. Record the rule before inspecting the numbers.
# ## 14 · Combine conditions
#
# The organiser will open only when a permit exists and either the stall has a roof or the weather is dry. Separate measurements from the final decision. This makes it possible to see which assumption blocked a launch.

# %%
permit = True
roof = False
rain = True
print(not rain)


# %%
print(roof or not rain)


# %%
print(permit and (roof or not rain))

# The weather condition fails even though the permit exists. Parentheses keep the alternatives together. For Boolean inputs and requires both sides, or allows either, and not reverses the truth value. A nonempty string such as "False" is truthy. Convert text responses explicitly.
#
# **Check yourself.** What if rain stops but the permit expires?
#
# **Reasoning.** The final decision stays false. Omitting the parentheses would let a dry day bypass the permit because and binds more tightly than or.
# ## 15 · Translate a target into cups
#
# A positive margin gives every sale a fixed role in recovering rent. Divide the fixed amount by that margin to find a continuous crossing, then move to the first feasible whole number. Check the last losing sale as well as the first winning one.

# %%
crossing = rent / margin
print(crossing)


# %%
needed = math.ceil(crossing)
print(needed, needed * margin - rent)


# %%
print((needed - 1) * margin - rent, needed <= capacity)

# The graph would cross zero between cups 81 and 82. At 81 the stall loses ₹18. At 82 it earns ₹4. A common mistake is to use int, which cuts the fraction away and selects the losing quantity.
#
# **Check yourself.** What must be true before dividing?
#
# **Reasoning.** The unit margin must be positive to recover positive rent through sales. At zero the division fails. With a negative margin every additional sale worsens the loss.
# ## 16 · Reverse a calculation
#
# A venue asks how much the club can afford to pay. Instead of solving for quantity, fix an expected volume and a required surplus. The contribution from those buyers must cover both. Subtract the target from total contribution to get the rent limit.

# %%
target = 250
limit = sold * margin - target
print(limit)


# %%
print(sold * margin - limit, sold * margin - (limit + 1))


# %%
print(cost + (rent + target) / sold)

# At 90 cups the club can pay ₹1,730 while keeping ₹250. Paying one rupee extra leaves ₹249. The final expression asks the equivalent pricing question at the original rent. A minimum whole-rupee price must be rounded upwards.
#
# **Check yourself.** Can the club promise ₹250 at the quoted rent and price?
#
# **Reasoning.** At ₹40 it would need 94 sales. That fits capacity but exceeds the 90 buyers in our scenario. Feasibility and expected demand are different claims.
# ## 17 · Trace a changing total
#
# During the afternoon the cashier receives an update every hour. An augmented assignment reads the old value and stores the result of an operation under the same name. Start with the money already committed. Treat the three hourly counts as additional sales.

# %%
balance = -rent
balance += 30 * margin
print(balance)


# %%
balance += 35 * margin
print(balance)


# %%
balance += 25 * margin
print(balance, balance == profit)

# The balance begins at −1,800 and ends at 180. The second update represents 35 new cups. If the cashier reported a cumulative count of 65, adding 65 after 30 would double count the first hour. Rerunning only an update cell also changes the result.
#
# **Check yourself.** How would you recover from a duplicate update?
#
# **Reasoning.** Restart at the opening balance and replay each verified hourly sale once. Then compare the closing amount with the independent total-volume calculation.
# ## 18 · A first conditional expression
#
# A sign on a dashboard should say whether the club can cover rent. A conditional expression chooses one value when a test succeeds and a second value otherwise. Only the chosen expression is evaluated. This also lets us avoid an undefined division when a supplier price changes.

# %%
status = "Covered" if profit >= 0 else "Short"
print(status)


# %%
m = price - 40
print(math.ceil(rent / m) if m > 0 else "No recovery")


# %%
m = price - 23
print(math.ceil(rent / m) if m > 0 else "No recovery")

# A margin of zero produces the explanatory message. With a ₹17 margin the target becomes 106. That is a mathematically valid number beyond the current capacity. A later chapter develops named functions for rules with several branches.
#
# **Check yourself.** Why avoid reporting zero cups for zero margin?
#
# **Reasoning.** Zero would imply that rent is already covered. The current business terms provide no sales quantity that recovers positive rent.
# ## 19 · Read an error message
#
# When an execution stops, read the final line of the traceback to identify the exception category, then inspect the indicated statement. A syntax error means the text cannot be parsed. A runtime error arises while executing a valid statement. A logic error can return a perfectly ordinary number.

# %%
print("40" + "2")


# %%
try:
    print("40" + 2)
except TypeError as error:
    print(type(error).__name__, str(error))

# ### Read the code
#
# **`str`**  The string constructor produces text representing a value. This is useful for a label or an ID. A numeric-looking string still follows text operations. Convert it back to a number only after checking the expected format.

# %%
print(int("40") + 2)

# The first expression is legal string joining. The second mixes incompatible inputs. The indented handler catches only this anticipated error so the notebook can continue. The last expression performs arithmetic. A red message can be easier to diagnose than a silent logic error.
#
# **Check yourself.** What happens when a misspelt name refers to a value from an old session?
#
# **Reasoning.** Python may use the old value without warning. A fresh run exposes the missing definition. Check spelling and case before changing the calculation.
# ## 20 · Document and test assumptions
#
# A comment begins with a hash outside a string. Use comments to identify units, assumptions or the source of an input. An assertion evaluates a condition and raises an error when it fails. Choose test values that a second person can verify independently.

# %%
# Costs are per cup in whole rupees
assert price > cost
print("Positive margin")

# ### Read the code
#
# **`assert`**  An assertion states a condition that should hold if the calculation is correct. A false condition stops the example and points to the failed assumption. Test a known answer independently of the formula and retain explicit checks for invalid user input.

# %%
assert (needed - 1) * margin < rent <= needed * margin
print("Boundary verified")


# %%
assert 90 * (40 - 18) - 1800 == 180
print("Worked example verified")

# The first check protects the division, the second proves the crossing and the third fixes an example with an independently known answer. An assertion is a development check. Use explicit validation for user inputs because Python can run with assertions disabled.
#
# **Check yourself.** Why test the quantity immediately below the target?
#
# **Reasoning.** Many quantities make money. Only checking the proposed quantity cannot establish that it is the smallest one.
# ## 21 · Transfer to a cinema night
#
# A film society has a 60-seat room. Screening rights cost ₹2,400, tickets sell for ₹75 and each guest receives ₹15 of refreshments. Write the problem in units before copying any formula. The venue has a capacity even if advance demand is stronger.

# %%
rights = 2400
ticket = 75
snacks = 15
seats = 60
print(ticket - snacks)


# %%
minimum = math.ceil(rights / (ticket - snacks))
print(minimum, f"{minimum / seats:.1%}")


# %%
bookings = 72
guests = min(bookings, seats)
print(guests * (ticket - snacks) - rights)

# ### Read the code
#
# **`min`**  For several inputs this returns the smallest. For an iterable it can also choose the element with the smallest value of a supplied key function. That distinction lets you retrieve a decision such as production quantity rather than its cost.
# Each ticket contributes ₹60, so exactly forty paying guests recover the rights fee. At full occupancy the society earns ₹1,200 before any other costs. The min function prevents twelve unseated people from contributing imaginary revenue.
#
# **Check yourself.** What if ten seats are complimentary and everyone eats?
#
# **Reasoning.** Fifty tickets generate ₹3,750. All sixty guests require ₹900 of refreshments. After rights the surplus is ₹450. Paying guests and people served are now separate variables.
# ## 22 · Model a step in cost
#
# The society needs an extra attendant above forty guests. Costs now jump at a threshold. The straight-line argument used earlier only holds within each staffing range. Evaluate nearby cases before using a single break-even figure.

# %%
fee = 300
print(40 * 60 - rights)


# %%
print(41 * 60 - rights - fee)


# %%
print(45 * 60 - rights - fee, 46 * 60 - rights - fee)

# Forty guests break even. Adding one triggers a ₹300 shift, giving a ₹240 loss. Forty-five guests restore break-even, and the next guest generates a surplus. A single crossing is an assumption about the cost structure, not a universal law.
#
# **Check yourself.** What would you tell the booking team at 42 confirmed guests?
#
# **Reasoning.** Seek at least three more paying guests or renegotiate the staffing arrangement. The projected gap is ₹180 and each extra ticket recovers ₹60.
# ## 23 · Communicate uncertainty
#
# A forecast of attendance is an estimate. Build a short range of plausible outcomes before treating the estimate as a commitment. Keep staffing and capacity assumptions explicit. Compare losses and gains in the same units so a decision maker can challenge them.

# %%
low = 32 * 60 - rights
print("Quiet", low)


# %%
middle = 42 * 60 - rights - fee
print("Expected attendance case", middle)


# %%
high = 60 * 60 - rights - fee
print("Full", high)

# The three scenarios give −480, −180 and 900 rupees. Their simple average would assume equal likelihoods without justification. A capacity case is an upper bound under these prices, while a quiet evening could fall below our chosen low case.
#
# **Check yourself.** Which assumption would you investigate first?
#
# **Reasoning.** Advance sales near the staffing threshold have particular value. A confirmed group booking can change which range applies and whether a second attendant is affordable.
# ## 24 · Build a reproducible decision note
#
# A useful handover separates the assumption, formula, output and recommendation. Give the unit, date or period and scope. A future reader should be able to replace one assumption and regenerate every dependent sentence. Use a new set of names to keep the screening case separate from the café.

# %%
attendance = 46
staffing = fee if attendance > 40 else 0
print(staffing)


# %%
net = attendance * (ticket - snacks) - rights - staffing
print(net)


# %%
print(
    f"At {attendance} paid seats the screening leaves ₹{net:,} after staffing."
)

# The note states a conditional result. Its ₹60 cushion disappears if one person cancels while staffing remains. A worked analysis should identify which costs remain committed after a cancellation and which assumptions the team can still change.
#
# **Check yourself.** How would you test the handover?
#
# **Reasoning.** Have a partner set attendance to 40, 41 and 45 in a fresh session. Expected results are zero, −240 and zero. Review the boundary logic if any one differs.
# ## 25 · What does the till remember?
#
# A cashier enters the listed price once. A helper calculates the margin at ₹40 and copies it to a second register. The supplier cost stays at ₹18. A later price revision updates the poster but leaves the copied value untouched. Compare a fresh calculation with that stored result before trusting a shared workbook.
#
# ### How to run the six experiments
#
# Start with the question and make a prediction on paper. In the reader, drag the slider to test it. For a keyboard alternative, focus the slider and press an arrow key. The Python version gives you the full calculation and the data behind the picture.
#
# Each block defines a small calculator called compare. The number in its name identifies the experiment. The input x stands for one proposed setting. The two expressions after return give the two results for that setting, in the same order as the table headings. Try calling the function with one number before reading the diagram.
#
# The supplied plotting code repeats this calculation over a list of settings. The range ends just before its upper bound. Zip gathers the first answers into one series and the second answers into another. The vertical dotted line marks the starting choice. Use the three printed rows to check the low, starting and high settings. The table below includes nearby points so you can spot a sudden change.
#
# **Predict first.** Set posted price (inr) to 45. Estimate fresh margin and copied margin before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_1(x):
    return x - 18, 40 - 18


settings = list(range(30, 51, 1))
results = [compare_1(v) for v in settings]
first_series, second_series = zip(*results)
for v in [30, 45, 50]:
    amount_a, amount_b = compare_1(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Fresh margin", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Copied margin",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(45, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Posted price (INR)", title="What does the till remember?")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Posted price (INR) | Fresh margin | Copied margin |
# |---:|---:|---:|
# | 30 | 12 | 22 |
# | 40 | 22 | 22 |
# | 44 | 26 | 22 |
# | 45 | 27 | 22 |
# | 46 | 28 | 22 |
# | 50 | 32 | 22 |
#
# Between settings 44 and 46, **fresh margin** changes by +2.000 and **copied margin** by +0.000.
#
# At the original price the two methods agree. Testing only that setting would miss the defect. Each rupee added to the price should flow through to margin. A horizontal response reveals that a dependency has been lost. In a notebook rerun the assignment that creates the derived value and then the cells that use it.
#
# **Check yourself.** What test exposes both directions of the mistake?
#
# **Reasoning.** At ₹35 the old register overstates contribution by ₹5 per cup. At ₹45 it understates it by the same amount. At ninety cups either error changes the day’s projection by ₹450.
# ## 26 · Plan the carton order
#
# The supplier sells cartons of twelve cups. The kitchen cannot order a fraction of a carton. Compare a purchasing rule that divides and rounds down with one that always buys enough cartons. The fee is per carton and there is no emergency supply during the event. Count the number of cups the delivery actually provides.
#
# **Predict first.** Set requested cups to 85. Estimate floor rule and cover all before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_2(x):
    return 12 * (x // 12), 12 * ((x + 11) // 12)


settings = list(range(60, 97, 1))
results = [compare_2(v) for v in settings]
first_series, second_series = zip(*results)
for v in [60, 85, 96]:
    amount_a, amount_b = compare_2(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Floor rule", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="Cover all",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(85, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Requested cups", title="Plan the carton order")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Requested cups | Floor rule | Cover all |
# |---:|---:|---:|
# | 60 | 60 | 60 |
# | 78 | 72 | 84 |
# | 84 | 84 | 84 |
# | 85 | 84 | 96 |
# | 86 | 84 | 96 |
# | 96 | 96 | 96 |
#
# Between settings 84 and 86, **floor rule** changes by +0.000 and **cover all** by +12.000.
#
# Adding eleven before whole-number division implements round-up for positive integer requests. At exact multiples both formulas agree. Just above a multiple the cheaper-looking rule immediately creates a shortage. Infer the cost of that shortage only after checking what stock can be carried over.
#
# **Check yourself.** Which demands require exactly seven cartons?
#
# **Reasoning.** From 73 through 84 inclusive. Six cartons supply only 72 cups. At 85 the next carton becomes necessary even though eleven of its cups may be unused.
# ## 27 · Price a cancelled order
#
# The club produces 100 drinks before opening. Another club prepares each drink only after payment. The price is ₹40 and ingredients cost ₹18. Assume prepared drinks cannot be resold later. Both clubs pay ₹1,800 rent. Compare their exposure to a sudden fall in demand.
#
# **Predict first.** Set buyers to 75. Estimate prepared in advance and made to order before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_3(x):
    return 40 * x - 1800 - 18 * 100, 22 * x - 1800


settings = list(range(40, 101, 1))
results = [compare_3(v) for v in settings]
first_series, second_series = zip(*results)
for v in [40, 75, 100]:
    amount_a, amount_b = compare_3(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings,
    first_series,
    label="Prepared in advance",
    color="#006b62",
    lw=2.5,
)
ax.plot(
    settings,
    second_series,
    label="Made to order",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(75, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Buyers", title="Price a cancelled order")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Buyers | Prepared in advance | Made to order |
# |---:|---:|---:|
# | 40 | -2,000 | -920 |
# | 70 | -800 | -260 |
# | 74 | -640 | -172 |
# | 75 | -600 | -150 |
# | 76 | -560 | -128 |
# | 100 | 400 | 400 |
#
# Between settings 74 and 76, **prepared in advance** changes by +80.000 and **made to order** by +44.000.
#
# The first club has committed ₹3,600. Every buyer recovers ₹40. The second commits rent, then gains ₹22 for each sale. The two lines meet only when the entire batch sells. This distinction explains why identifying fixed and variable costs depends on when the decision is made.
#
# **Check yourself.** What risk does the second model ignore?
#
# **Reasoning.** Making drinks after payment can slow service. At seventy-five buyers the ingredient saving is ₹450. Lost sales or extra labour could consume that advantage.
# ## 28 · A wholesale discount
#
# The wholesaler offers a price of ₹16 per cup on the whole invoice once the order reaches ninety. Below ninety the price stays ₹18. Compare this with a contract charging ₹16 only on units above the first ninety. Read the offer literally before translating it.
#
# **Predict first.** Set cups purchased to 90. Estimate whole invoice and marginal tier before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_4(x):
    return x * (16 if x >= 90 else 18), 18 * min(x, 90) + 16 * max(0, x - 90)


settings = list(range(80, 101, 1))
results = [compare_4(v) for v in settings]
first_series, second_series = zip(*results)
for v in [80, 90, 100]:
    amount_a, amount_b = compare_4(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Whole invoice", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Marginal tier",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(90, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Cups purchased", title="A wholesale discount")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Cups purchased | Whole invoice | Marginal tier |
# |---:|---:|---:|
# | 80 | 1,440 | 1,440 |
# | 89 | 1,602 | 1,602 |
# | 90 | 1,440 | 1,620 |
# | 91 | 1,456 | 1,636 |
# | 100 | 1,600 | 1,780 |
#
# Between settings 89 and 91, **whole invoice** changes by -146.000 and **marginal tier** by +34.000.
#
# The first contract has a step. Buying ninety can cost less than buying eighty-nine. In the second contract only the slope changes at the threshold. Confusing the two leads to a substantial purchasing error even when the per-unit prices are typed correctly.
#
# **Check yourself.** Why include 89, 90 and 91 in your check?
#
# **Reasoning.** At 89 both invoices total ₹1,602. At 90 they diverge to ₹1,440 and ₹1,620. At 91 both increase by ₹16. Testing far from the boundary can hide the precise rule.
# ## 29 · Screening with a steward
#
# The film society has sixty seats. A rule requires a ₹300 steward when attendance exceeds forty. The hall charge is ₹2,400 and each paying guest contributes ₹60 after refreshments. The organiser mistakenly treats all costs as continuous. Reconstruct both statements and locate the narrow loss region.
#
# **Predict first.** Set paid seats to 41. Estimate including steward and ignoring steward before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_5(x):
    return 60 * x - 2400 - 300 * (x > 40), 60 * x - 2400


settings = list(range(32, 61, 1))
results = [compare_5(v) for v in settings]
first_series, second_series = zip(*results)
for v in [32, 41, 60]:
    amount_a, amount_b = compare_5(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings,
    first_series,
    label="Including steward",
    color="#006b62",
    lw=2.5,
)
ax.plot(
    settings,
    second_series,
    label="Ignoring steward",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(41, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Paid seats", title="Screening with a steward")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Paid seats | Including steward | Ignoring steward |
# |---:|---:|---:|
# | 32 | -480 | -480 |
# | 40 | 0 | 0 |
# | 41 | -240 | 60 |
# | 42 | -180 | 120 |
# | 46 | 60 | 360 |
# | 60 | 900 | 1,200 |
#
# Between settings 40 and 42, **including steward** changes by -180.000 and **ignoring steward** by +120.000.
#
# Look at the first difference between successive values. Ordinary increments are ₹60. From forty to forty-one the net change is negative ₹240. A straight-line forecast misses the extra shift because the additional worker serves several customers together.
#
# **Check yourself.** Which attendance levels make exactly zero?
#
# **Reasoning.** Forty covers the original cost and forty-five covers the higher one. A break-even analysis with changing costs can have more than one valid boundary.
# ## 30 · Count the complimentary seats
#
# A sponsor requests free tickets for guests. Every seat will be occupied. Each free ticket displaces a ₹75 ticket and still receives the same ₹15 snack. Include the steward because the headcount is sixty. Compare with a hurried estimate that removes refreshments whenever the ticket is free.
#
# **Predict first.** Set free seats to 10. Estimate actual surplus and snacks omitted before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_6(x):
    return 75 * (60 - x) - 60 * 15 - 2700, 60 * (60 - x) - 2700


settings = list(range(0, 21, 1))
results = [compare_6(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 10, 20]:
    amount_a, amount_b = compare_6(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Actual surplus", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Snacks omitted",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(10, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Free seats", title="Count the complimentary seats")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Free seats | Actual surplus | Snacks omitted |
# |---:|---:|---:|
# | 0 | 900 | 900 |
# | 9 | 225 | 360 |
# | 10 | 150 | 300 |
# | 11 | 75 | 240 |
# | 20 | -600 | -300 |
#
# Between settings 9 and 11, **actual surplus** changes by -150.000 and **snacks omitted** by -120.000.
#
# The correct surplus falls by ₹75 per complimentary guest. The other calculation falls by only ₹60 because it silently removes a snack. At ten seats the difference is ₹150. The deciding variable for refreshments is attendance, while the deciding variable for receipts is payment.
#
# **Check yourself.** How many free tickets can the society offer without a loss?
#
# **Reasoning.** Twelve. The initial ₹900 surplus covers twelve lost ticket payments. At thirteen the society loses ₹75. This assumes every free seat would otherwise be sold.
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
# Can the festival café break even?
# ### Before you run the till
#
# A program is a set of instructions you can repeat with different inputs. Keep the givens, the calculation and the decision separate. If a supplier changes the price of lime, you should be able to change one number and calculate the entire budget again.
#
# **Read the symbols aloud.** In `price = 40`, Python gives the name on the left the value on the right. In `price == 40`, Python asks a question with a True or False answer. The text `"40"` looks like a number but adding two copies joins them into `"4040"`. Use `int("40")` for a whole number or `float("40.50")` for a decimal. The hash sign begins a comment that Python ignores.
#
# ### Trace the state of the notebook
#
# Imagine you have already run `margin = price - cost`. Now run only `price = 35`. The stored margin still says 22. A notebook remembers the result of an earlier calculation. It has no automatic dependency tracking like a spreadsheet. Rerun the margin and profit cells after any change, then restart and run all to confirm the notebook works without leftover values.
#
# Multiplication and division happen before addition and subtraction. With 10 orders, `10 * price - cost` deducts ingredients once. `10 * (price - cost)` deducts ingredients ten times. Write both on paper before using Python.
#
# **Check yourself.** With a price of ₹40 and a unit cost of ₹18, which expression overstates contribution, and by how much?
#
# **Check your reasoning.** The first gives ₹382 and the second gives ₹220. Nine missed ingredient charges explain the ₹162 gap. If your output differs, inspect the current values with `print(price, cost)`.
# ### Run your first cell
# In Colab click the triangle beside the code or press Shift+Enter. In Spyder open the script and press F5. Python reads from top to bottom. The equals sign stores the result on the right under a name on the left. Quotation marks mark text. Numbers without quotes can participate in arithmetic.

# %%
item = "Lime soda"
fixed = 1800
price = 40
cost = 18
margin = price - cost
print(item, margin, type(price), type(item))

# ### Read the units before using the formula
#
# |Quantity|Per cup (₹)|For 20 cups (₹)|
# |---|---|---|
# |Price|40|800|
# |Ingredients|18|360|
# |Available towards rent|22|440|
#
# The ₹1,800 rent stays fixed. Selling 20 cups leaves ₹1,360 of rent to recover. Try exchanging the two price numbers and predict the sign of profit.
# ### Cover the rent
# Each cup contributes ₹22 after ingredients. At q cups, profit in rupees is q × (price − cost) − rent. Break-even is the smallest whole quantity with non-negative profit. Division gives a fraction. Rounding down here would leave a loss.

# %%
import math
needed = math.ceil(fixed / margin)
print("Exact ratio", fixed / margin)
print("Cups", needed, "Profit", needed * margin - fixed)
print("One fewer", (needed - 1) * margin - fixed)

# At 81 cups you lose ₹18. At 82 you keep ₹4. If cost reaches price, division by zero raises an error. With a negative margin each sale increases the loss.
# ### Stress the price
# The plotting library draws a straight line between two endpoints because every additional cup adds the same amount. The horizontal line marks zero profit.

# %%
import matplotlib.pyplot as plt
plt.plot([0,100],[-fixed,100*margin-fixed], lw=3)
plt.axhline(0,color="grey",ls="--")
plt.scatter(needed, needed*margin-fixed,color="#D55E00",s=90)
plt.xlabel("Cups sold")
plt.ylabel("Profit (INR)")
plt.title("Rent is recovered on cup 82 at the original price")
plt.show()

# Change price to 35 and run from the top. The new margin is ₹17. Even 100 cups leave a ₹100 loss. Editing a cell alone leaves the old values in memory until you run it.
# ### In class · 15 minutes
# A competitor sets a ₹38 price ceiling. With 90 customers and cost ₹19, calculate the largest rent you could accept. Demonstrate what happens ₹1 above the limit. Then test a ₹2 cost increase.
#
# **Exit question** · Why must 81.82 be rounded up? Choose between “The next whole cup covers rent” and “Nearest integer always works”. Defend your answer before checking the interactive reader.
# ## 32 · Independent assignment
#
# At ₹38 per cup the stall expects ninety buyers. Cost is ₹19 per serving. Find the highest affordable rent and repeat after cost rises by two rupees. Show the result at your proposed limit and one rupee above it.
#
# Include your code, a small evidence table and a two-sentence decision. State the assumption that would most change your answer.
#
# **Discussion.** Explain the difference between a feasible break-even point and a forecast that customers will arrive.
# ### Worked solution

# %%
for unit_cost in [19, 21]:
    limit = 90 * (38 - unit_cost)
    print(unit_cost, limit, 90 * (38 - unit_cost) - (limit + 1))

# The first ceiling is ₹1,710 and the second is ₹1,530. Each extra rupee per serving lowers affordable rent by ninety rupees. The calculation assumes all ninety sales occur. Ask for a refundable booking or a lower commitment if attendance is uncertain.
# ### Method index
#
# |Name|First explained in|
# |---|---|
# |`assert`|20 · Document and test assumptions|
# |`ceil`|09 · Division and whole packs|
# |`Decimal`|10 · Money and precision|
# |`divmod`|09 · Division and whole packs|
# |`float`|06 · Read user input safely|
# |`floor`|09 · Division and whole packs|
# |`import`|02 · Choose where code runs|
# |`int`|06 · Read user input safely|
# |`isclose`|10 · Money and precision|
# |`min`|21 · Transfer to a cinema night|
# |`print`|01 · A first conversation with Python|
# |`repr`|06 · Read user input safely|
# |`str`|19 · Read an error message|
# |`strip`|06 · Read user input safely|
# |`type`|05 · Recognise data types|
