# Python cell script · P02 · Collections and text
# https://businessanalyticslab.github.io/mlpa/guides/P02.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/P02.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p02-collections-and-auctions/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p02-collections-and-auctions/practice.ipynb)
# # P02 · Collections and text
#
# ### Who is actually winning?
#
# Asha bids ₹500, Neel bids ₹620 and Asha returns with ₹700. How many people bid, and what evidence must the organiser keep?

# %%
bids = [("Asha", 500), ("Neel", 620), ("Asha", 700)]
print(len(bids), len({"Asha", "Neel"}))
print(bids[-1])

# Three events came from two names. The last bid also happens to be the highest here. A time-ordered list preserves the evidence needed to check that coincidence.
#
# **Check yourself.** Neel adds a later bid of ₹600. Has the winner changed?
#
# **Reasoning.** No. The last record changed, but the highest recorded offer remains ₹700. Confirm identities using bidder IDs before payment.
# ![Must we replay every bid? Yes — Keep a list of events. No — Look up by bidder ID.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/P02.png)
# ### The full case
#
# Four bids appear on the screen. The organiser says four people participated. Can a different choice of Python collection change the winner?
#
# ### Before you begin
#
# Know how to assign a value, print a result and compare two numbers. Read a for expression as one operation repeated for each record.
#
# Use the interactive guide to read, search and try the experiments without an account. For editable code, open the lesson in Colab, save a copy and run the first cell with Shift + Enter. The output belongs to the code directly above it. A saved result can remain visible after you disconnect. Run from the beginning whenever you reopen the notebook so that the names in memory match the examples.
#
# In Spyder, open the lesson script, place the cursor in the first block and use Run cell. Work down the file. Compare the console or Plots pane with the illustrated guide. For a local installation use the [course requirements](https://github.com/businessanalyticslab/mlpa/blob/main/requirements.txt). If a module cannot be found, check which Python interpreter your editor uses.
#
# ### Study plan
#
# | Session | Sections | Focus |
# |---|---|---|
# |1|01–06|Text and records|
# |2|07–12|Edit and inspect|
# |3|13–18|Identity and lookup|
# |4|19–24|Auction and admissions|
#
# Finish each session by explaining one output to a classmate without showing the code. After the four sessions, use sections 25–30 to test assumptions and the final assignment to make your own recommendation. In a short class, complete one session and one experiment, then use the worked answers for revision.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 25–31 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/p02-collections-and-auctions/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/p02-collections-and-auctions/lesson.py)
# ## 01 · Strings preserve identity
#
# The auction desk receives a name with an extra space. A string is an ordered sequence of characters. Its length includes spaces. Two entries can look alike on a projector while comparing unequal. Before treating names as keys, examine the representation that exposes those invisible differences.

# %%
raw = " Asha "
print(repr(raw), len(raw))

# ### Read the code
#
# **`print`**  A print call displays each argument from left to right. A comma separates arguments in the call. Python normally puts a space between displayed values and a newline after the last one. To reuse a calculation, give its value a name before printing it.
#
# **`repr`**  A representation makes invisible features such as leading spaces, line breaks and quote boundaries easier to detect. Compare it with the plain printed text when two names look the same but an equality check fails.
#
# **`len`**  Length counts the outermost entries. For text it counts characters, for a list it counts items, for a DataFrame it counts rows and for a dictionary it counts distinct keys. Decide which unit of observation the result represents.

# %%
print(raw == "Asha", raw.strip() == "Asha")

# ### Read the code
#
# **`strip`**  With no arguments this string method removes surrounding whitespace, preserving spaces inside the text. It returns a new string. Passing a string argument removes any of its characters at the ends, which can be surprising when removing a full prefix.

# %%
print(raw.strip().casefold() == "asha")

# ### Read the code
#
# **`casefold`**  Case folding prepares text for comparisons across upper and lower case, including some letter forms handled differently by ordinary lowercasing. Preserve the original for display. Agreement after normalisation only creates a candidate match.
# strip removes whitespace at the ends. casefold creates a form suitable for case-insensitive comparison. Neither operation changes the original string. Preserve the spelling used by the bidder alongside a separate matching key.
#
# **Check yourself.** Would two matching names prove a shared identity?
#
# **Reasoning.** Two people can share a name. Use issued bidder IDs when available. Name matching is an explicit assumption in this small exercise.
# ## 02 · Characters and slices
#
# A bidder code embeds the registration year and counter. Positions start at zero. A slice includes its start and excludes its stop, so adjacent slices can share a boundary without duplicating a character. Negative positions count backwards from the right.

# %%
code = "26-E-017"
print(code[0], code[-1])


# %%
print(code[:2], code[3], code[5:])


# %%
print(code[::-1], code[::2])

# The middle character identifies the counter. The last three characters remain text, preserving the two leading digits 01. A negative step walks backwards. A slice past the end can return fewer characters without an error, so check length separately.
#
# **Check yourself.** Would these positions work for a four-digit registration year?
#
# **Reasoning.** Every later field would shift. Where separators are reliable, splitting at the separator is less fragile.
# ## 03 · Split and join text
#
# A message arrives as three fields separated by a slash. split divides one string into a list. join takes an iterable of strings and inserts its separator between neighbours. Convert numbers only after separating the fields so you can diagnose a malformed message.

# %%
message = "017/ Asha /700"
parts = message.split("/")
print(parts)

# ### Read the code
#
# **`split`**  Splitting with a specified separator returns a list of fields. Adjacent separators can create empty fields. Splitting without a separator treats runs of whitespace as a single break. Inspect the length before unpacking.

# %%
bidder, name, amount = parts
print(bidder, name.strip(), int(amount))

# ### Read the code
#
# **`int`**  The integer constructor parses a whole-number string or truncates a fractional numeric input towards zero. It cannot decide whether rounding up, rounding down or rejecting a fraction suits the business rule. Make that choice explicitly.

# %%
print(" · ".join([bidder, name.strip(), amount]))

# Here the actual delimiter is a slash. Three names on the left unpack exactly three values in sequence. A missing field changes the number of values and raises an error. For quoted commas and embedded delimiters use a file parser.
#
# **Check yourself.** How do you handle a slash within the name?
#
# **Reasoning.** Agree on quoting or escaping with the sender. A naïve split cannot tell punctuation from a field boundary.
# ## 04 · Create an event list
#
# A list keeps arrival order and permits repeated values. Each element can be another object, including a pair that keeps a name and amount together. Each bid is an event. It would be premature to keep only the highest amount before checking the log.

# %%
events = [(" Asha", 500), ("Neel", 620), ("asha", 700), ("Ravi", 650)]
print(events)


# %%
print(len(events), events[0], events[-1])


# %%
print(events[2][0], events[2][1])

# Read nested indexing from left to right. First select the third event. Then select its name or its amount. A nested structure needs a stable convention about the meaning of each position. Write that convention next to the data source.
#
# **Check yourself.** Why avoid two separately sorted lists of names and amounts?
#
# **Reasoning.** Independent sorting can attach the best bid to the wrong person. Move the whole event as a unit.
# ## 05 · Slice an event window
#
# The host wants the opening two events, the closing two events and every other event for an audit. Work with slices so that the original sequence remains available. A list slice makes a new outer list. Mutable objects inside it may still be shared.

# %%
print(events[:2], events[2:])


# %%
print(events[-2:], events[::2])


# %%
print(events[1:3], events[3:1:-1])

# The first two slices reassemble the original when joined. With a negative step the stop is still excluded. An empty list usually means the requested direction could never reach the selected range. Look carefully at both endpoints.
#
# **Check yourself.** What would events[2:2] contain?
#
# **Reasoning.** It is empty because the start equals the excluded stop. A one-event slice is events[2:3] and retains a list wrapper.
# ## 06 · Append, extend and insert
#
# One late bid arrives followed by a batch from another desk. append adds one object at the end. extend consumes an iterable and adds each member. insert adds one object before a chosen position. Work on a copy so the original sequence remains an audit record.

# %%
later = events.copy()
later.append(("Ira", 540))
print(later[-1])

# ### Read the code
#
# **`copy`**  Create a separate object before trying a destructive change. The exact sharing rules depend on the object. In particular a copied Python list can still point to the same mutable inner objects. Test independence at the level you plan to edit.
#
# **`append`**  A list grows by one element, regardless of the size of the object appended. Appending a list therefore creates a nested entry. The original container changes and the method returns None.

# %%
later.extend([("Ali", 680), ("Zoya", 590)])
print(len(later))

# ### Read the code
#
# **`extend`**  The source iterable is consumed item by item. A string contributes characters and a dictionary supplies keys by default. Use a list of complete records when each added element should remain a unit.

# %%
later.insert(0, ("Test", 0))
print(later[:2])

# ### Read the code
#
# **`insert`**  For a list, supply a position and the new element. Later elements shift to the right. For a DataFrame, the signature also requires the new column name and its values. Look at the receiving object before interpreting the call.
# Appending the entire second batch would create a nested list in one position. Extending with a single pair would instead insert a name and an amount separately. Both mistakes alter the shape of future events in ways a loop may fail to unpack.
#
# **Check yourself.** Why avoid assigning the result of append back to later?
#
# **Reasoning.** It modifies the existing list and returns None. The assignment would discard the name pointing to the list.
# ## 07 · Update and withdraw entries
#
# A test event must be removed and a correction applied to a pending entry. pop removes by position and returns the removed item. remove searches for a matching value and removes its first occurrence. del deletes a position or slice. A real audit log should preserve the original alongside corrections.

# %%
removed = later.pop(0)
print(removed, later[0])

# ### Read the code
#
# **`pop`**  A list removes an item by position, using the final position by default. The result is the removed element. This makes it possible to preserve the extracted record in a separate audit list.

# %%
later[-1] = ("Zoya", 610)
print(later[-1])


# %%
later.remove(("Ira", 540))
del later[-2:]
print(later == events)

# ### Read the code
#
# **`remove`**  The first equal list element is removed. If several records share the same value, removing by value may affect the wrong one. Prefer an explicit event ID when identity matters.
# We recovered the original sequence. Removing a nonexistent value raises ValueError and popping an invalid position raises IndexError. When two equal entries exist a value match alone does not tell us which event was withdrawn.
#
# **Check yourself.** How would you make a withdrawal traceable?
#
# **Reasoning.** Give each event a distinct identifier. Keep a separate cancellation record referring to that identifier and reconstruct the active set when needed.
# ## 08 · Copying and shared references
#
# Assignment gives a second name to the same object. A shallow copy builds a separate outer container but keeps references to the contents. To see the difference use lists of lists with editable amounts, then make one correction through each route.

# %%
original = [["Neel", 620], ["Ravi", 650]]
alias = original
print(alias is original)


# %%
shallow = original.copy()
shallow[0][1] = 625
print(original, shallow is original)


# %%
import copy

deep = copy.deepcopy(original)
deep[0][1] = 630
print(original, deep)

# ### Read the code
#
# **`import`**  An import makes another module available in the running process. An alias such as np is just a shorter local name. Run the import cell after every restart. If the module is missing, install the package in the environment used by this notebook.
#
# **`deepcopy`**  A recursive copy can separate nested mutable records. It often uses more memory than copying only the outer list. Check the smallest level where editing is actually required before copying a large dataset.
# The first correction reaches the shared inner list. The second changes only the deep copy. Equality compares content while is asks whether two names reference the same object. Immutable tuples of names and numbers reduce the risk of hidden inner edits.
#
# **Check yourself.** Why can repeating a list create a surprising table?
#
# **Reasoning.** Repeating one mutable row repeats references to it. Build each row independently when later editing individual cells.
# ## 09 · Tuples and unpacking
#
# A tuple fixes which objects occupy each position. Use it for a record with a stable structure. The comma is what forms a tuple. Parentheses mainly group the expression. Unpacking gives meaningful local names to positions that would otherwise require repeated indexing.

# %%
event = ("Neel", 620)
person, value = event
print(person, value)


# %%
print(type(("Neel")), type(("Neel",)))

# ### Read the code
#
# **`type`**  Read a type as a contract for operations. Two objects can print nearly identically while behaving differently under addition or multiplication. Check the actual type of a surprising result before rewriting the surrounding formula.

# %%
first, *middle, last = events
print(first, middle, last)

# The starred name receives a list of the intervening events. A tuple cannot have its amount replaced in place, although it can contain a mutable object. Build a replacement record when correcting a simple tuple of strings and numbers.
#
# **Check yourself.** Could an empty event list support this unpacking?
#
# **Reasoning.** The pattern requires first and last. Check the length before applying it to a day that may have had no bids.
# ## 10 · Search and membership
#
# A volunteer wants to know whether a particular bid appears, where it first appears and how frequently an amount occurs. Membership and indexing operate on whole elements. A list of pairs contains pairs, even though each pair contains a name.

# %%
amounts = [500, 620, 700, 650, 620]
print(620 in amounts, amounts.count(620))

# ### Read the code
#
# **`count`**  A list count tallies occurrences equal to the supplied value. A pandas count instead measures present observations. Always read the object before the dot. Similar method names can answer different questions.

# %%
print(amounts.index(620), "Neel" in events)

# ### Read the code
#
# **`index`**  A sequence search locates the first matching value. It raises an error if that value is absent. When absence is expected, check membership first or build a list of every matching position.

# %%
print(("Neel", 620) in events, max(amounts) - min(amounts))

# ### Read the code
#
# **`max`**  When applied to a sequence this retrieves its largest element under the chosen ordering. Matched maxima can be important even though one result is returned. Check for a tie before assigning a single winner.
#
# **`min`**  For several inputs this returns the smallest. For an iterable it can also choose the element with the smallest value of a supplied key function. That distinction lets you retrieve a decision such as production quantity rather than its cost.
# index returns the first matching position and raises an exception for an absent value. count reports both occurrences. Testing a bare string against a list of tuples misses a name that exists inside a pair.
#
# **Check yourself.** How could you find every position of 620?
#
# **Reasoning.** Pair positions with amounts using enumerate and retain the positions for which the value equals 620. Here the answers are one and four.
# ## 11 · Comprehensions and conditions
#
# A comprehension describes how to build a fresh list. Begin by reading the for clause, then any condition, then the expression at the front. Each event is unpacked into a name and amount. Cleaning the names leaves the original event list untouched.

# %%
keys = [n.strip().casefold() for n, v in events]
print(keys)


# %%
print([v for n, v in events if v >= 600])


# %%
print([(n.strip(), v - 500) for n, v in events if v > 500])

# The second example retains qualifying amounts. The third constructs a pair of display name and excess over the reserve. A strict comparison excludes exactly 500. Choose a loop with named steps if several nested conditions obscure the rule.
#
# **Check yourself.** Why clean names before counting bidders?
#
# **Reasoning.** Two spellings that differ by spaces or case otherwise form separate keys. Keep the raw strings to investigate unexpected matches.
# ## 12 · Position and pairing
#
# The host records arrival order starting at one. enumerate supplies a position with each event. zip walks through several sequences together. When the inputs should describe the same people, insist on equal length so an omitted record cannot silently disappear.

# %%
print(list(enumerate(events, start=1)))

# ### Read the code
#
# **`list`**  Converting an iterator into a list consumes it and saves the resulting elements. This is handy when inspecting a small sequence twice. It may allocate substantial memory when the source is large.
#
# **`enumerate`**  This iterator supplies a counter and an item on each pass. A chosen starting number affects the displayed counter, leaving the underlying sequence positions unchanged. Use it to attach line numbers to an exception report.

# %%
values = [v for n, v in events]
print(list(zip(keys, values, strict=True)))

# ### Read the code
#
# **`zip`**  The first result contains the first element of each supplied iterable, and so on. Ordinary pairing ends at the shortest input. A strict check is useful when missing entries would silently exclude a transaction.

# %%
print(list(zip(keys, values[:-1])))

# The final example deliberately omits a value. Ordinary zip stops at the shorter input. Strict pairing in modern Python raises an error in this situation. Equal lengths alone still cannot establish that two lists have the same ordering.
#
# **Check yourself.** Why did we put list around zip?
#
# **Reasoning.** It provides a stream of pairs. Converting to a list materialises the sequence for inspection. A consumed iterator must be recreated before a second pass.
# ## 13 · Sets and uniqueness
#
# A set keeps one occurrence of each distinct hashable value. Use it for membership and overlap when order and frequency do not answer the question. Sorting a set for display makes the result easy to reproduce. Empty braces create a dictionary, so use set() for an empty set.

# %%
active = set(keys)
print(sorted(active), len(active))

# ### Read the code
#
# **`set`**  A set keeps unique hashable members. Its iteration order is unsuitable for reconstructing arrival or priority. Use a sorted presentation when the report needs a stable display order.
#
# **`sorted`**  The result is a fresh list. A key function extracts the comparison value from each record. Sorting is stable, so equal comparison keys preserve the relative input order. Check whether that input order itself carries meaning.

# %%
active.add("asha")
print(len(active))


# %%
active.discard("unknown")
print(sorted(active))

# Adding an existing participant leaves the count unchanged. discard tolerates an absent member. remove would raise an exception if absence violated a rule. A list cannot serve as a set element because its contents could change after insertion.
#
# **Check yourself.** What information is lost if only the set survives?
#
# **Reasoning.** Arrival order, repeat activity, raw spelling and all bid amounts. Derive the set from the complete event record when needed.
# ## 14 · Compare two registers
#
# The registration desk has a list of permitted bidders. An intersection finds registered people who bid. A difference is directional. A union collects everyone on either list. The symmetric difference isolates membership disagreements in both directions.

# %%
registered = {"asha", "neel", "ira"}
print(sorted(active & registered))


# %%
print(sorted(active - registered), sorted(registered - active))


# %%
print(sorted(active.union(registered)), sorted(active ^ registered))

# Ravi appears in the bids only. Ira registered without bidding. The two cases need different follow-up. An audit based on the shared names alone would hide both. Test subset membership when every active bidder must have registered.
#
# **Check yourself.** Should an unmatched person be disqualified immediately?
#
# **Reasoning.** Check delayed registrations, spelling and IDs first. A discrepancy is reason to verify the record before making a decision.
# ## 15 · Dictionaries and defaults
#
# A dictionary maps a unique key to a value. Use one when retrieving information by identity is the main task. Square brackets demand that a key exists. get allows you to supply a value when the key is absent. Choose that default deliberately.

# %%
offers = {"asha": 500, "neel": 620}
print(offers["asha"])


# %%
print(offers.get("ravi"), offers.get("ravi", 0))

# ### Read the code
#
# **`get`**  A dictionary lookup with a default leaves the dictionary unchanged when a key is missing. A good default should be distinguishable from every value that carries a substantive meaning, unless the calculation explicitly treats absence as that value.

# %%
offers["asha"] = 700
offers.update({"ravi": 650})
print(offers)

# A second assignment replaces the previous value for that key. This is correct for a current status table. It would lose history in an event log. Zero can stand in for an absent best bid only when valid amounts are positive.
#
# **Check yourself.** Why might None be a better default for survey answers?
#
# **Reasoning.** It preserves the distinction between an unknown response and a recorded numerical zero. Decide how each should enter later averages.
# ## 16 · Keys, values and items
#
# A dictionary offers views of its keys, values and paired items. A view reflects later changes to the underlying dictionary. Make a list when you need a snapshot. Iterating over the dictionary by itself visits keys in insertion order.

# %%
view = offers.keys()
snapshot = list(view)
print(snapshot)


# %%
offers["ira"] = 540
print(list(view), snapshot)


# %%
print(sum(offers.values()), list(offers.items())[:2])

# ### Read the code
#
# **`sum`**  Adding a collection is meaningful when its entries share a unit and refer to nonoverlapping contributions. For a table or array specify the direction if there is any ambiguity. For incomplete data inspect the missing-value policy.
#
# **`items`**  Each dictionary entry is exposed as a key and value pair. A loop can unpack the two parts directly. The view reflects subsequent changes to the mapping. Save a snapshot before modifying the collection during inspection.
# The new participant appears in the live view but was absent when the snapshot was created. The sum represents potential offers across people, which would overstate the proceeds from selling one lot. An available summary can answer the wrong business question.
#
# **Check yourself.** How could you find the top amount without losing names?
#
# **Reasoning.** Find the maximum of values and filter the paired items for equality. Preserve everyone tied at the maximum.
# ## 17 · Build a dictionary from records
#
# A dictionary comprehension can invert or transform a mapping. Before creating one ask whether the proposed key is unique. Duplicate keys collapse silently to a final value. This can create incorrect winners if a bidder submits a lower amount later.

# %%
updates = list(zip(keys, values)) + [("asha", 550)]
print(updates)


# %%
latest = {k: v for k, v in updates}
print(latest)


# %%
print({k: v for k, v in latest.items() if v >= 600})

# The later 550 replaces Asha’s earlier 700. Filtering the resulting dictionary removes a genuine contender under a highest-offer policy. Whether that is correct depends on whether the rules use the latest offer or the highest eligible offer.
#
# **Check yourself.** What if the auction accepts only increasing bids?
#
# **Reasoning.** Reject or flag each decrease during processing. Do not infer compliance from a dictionary that has already discarded the preceding amount.
# ## 18 · Group a history by person
#
# For an audit, keep a list of bids for each person. setdefault creates a fresh list for a missing key and returns the existing list for a known key. Appending places the new event at the end of that person’s history. The original log remains the source of global order.

# %%
history = {}
for k, v in updates:
    history.setdefault(k, []).append(v)
print(history)

# ### Read the code
#
# **`setdefault`**  A missing key is inserted with the supplied default. An existing key keeps its current value. The method returns the object now associated with the key, allowing a list of observations to grow in place.

# %%
peak = {k: max(vs) for k, vs in history.items()}
print(peak)


# %%
print({k: len(vs) for k, vs in history.items()})

# Asha has three recorded events and a maximum of 700. A history can answer questions about both engagement and the winning amount. A single highest-value dictionary can recover only the latter.
#
# **Check yourself.** How do you reconcile the grouped history?
#
# **Reasoning.** Sum the lengths of the per-person lists and compare with the five input events. Then check at least one person’s amounts in arrival order.
# ## 19 · Sort with a business rule
#
# sorted returns a new list. A list’s sort method changes that list in place. The key function tells Python which part of a record to compare. Equal keys retain their original relative order under a stable sort, so the choice of input sequence matters.

# %%
print(sorted(peak.items()))


# %%
table = sorted(peak.items(), key=lambda pair: pair[1], reverse=True)
print(table)


# %%
table.sort(key=lambda pair: pair[0])
print(table)

# ### Read the code
#
# **`sort`**  A Python list’s sort method changes the list in place. The NumPy function np.sort returns a sorted copy. Check the form of the call before expecting an unchanged source or a returned sequence.
# Sorting pairs directly compares the names first. The lambda picks the second position, the amount. reverse requests a descending ranking. A later in-place alphabetical sort replaces the displayed leaderboard, while the dictionary stays available.
#
# **Check yourself.** Can the first row alone prove there was a unique winner?
#
# **Reasoning.** Inspect every entry equal to the highest amount. Stable ordering supplies a display order, which may differ from the tie rule promised to participants.
# ## 20 · Ties and empty auctions
#
# Add a second maximum. A trustworthy report distinguishes the set of leaders from the method used to allocate a single item. max normally requires at least one value. A default handles a cancelled or empty auction without creating a phantom winning offer.

# %%
tie = dict(peak, ravi=700)
high = max(tie.values(), default=None)
print(high)

# ### Read the code
#
# **`dict`**  Constructing a mapping from pairs keeps one value per key. A repeated key receives the later value. Preserve a list of events if earlier submissions have an independent audit purpose.

# %%
print(sorted(k for k, v in tie.items() if v == high))


# %%
empty = {}
print(max(empty.values(), default=None))

# The expression inside sorted is a generator. It yields qualifying names one at a time. Both Asha and Ravi qualify. If time priority determines allocation, recover the first valid occurrence of the winning amount from the original log.
#
# **Check yourself.** Would the first person to bid necessarily win a time tie?
#
# **Reasoning.** They may have reached the winning amount later. Compare the times of the qualifying offers and have a rule for simultaneous timestamps.
# ## 21 · Count participation
#
# A library can encode a frequently used pattern clearly. Counter stores frequencies by key. Its most_common method returns pairs ordered by frequency. Use it to distinguish the most active bidder from the person willing to pay the highest price.

# %%
from collections import Counter

freq = Counter(k for k, v in updates)
print(freq.most_common())

# ### Read the code
#
# **`Counter`**  This specialised mapping tabulates hashable entries. Missing keys return a count of zero. To count an attribute of a record, supply a sequence of that attribute rather than a sequence of whole records.

# %%
print(freq["absent"], sum(freq.values()))


# %%
print(sorted(freq.items(), key=lambda p: (-p[1], p[0])))

# A missing Counter key gives zero. The final key is a tuple. Its negative frequency orders higher counts first and its second element resolves frequency ties alphabetically. That ordering serves presentation, without selecting an auction winner.
#
# **Check yourself.** How could activity and value disagree?
#
# **Reasoning.** A participant can make ten small bids while another offers a high amount once. Count events and measure peak value separately.
# ## 22 · Transfer to event registration
#
# A workshop accepts one place per student ID. Attendees may update their choice of session. The desk promises that the latest submission counts. Here overwriting earlier values is exactly the required policy. Keep the original list to investigate disputes.

# %%
forms = [("007", "AM"), ("008", "PM"), ("007", "PM"), ("009", "AM")]
print(len(forms))


# %%
final = dict(forms)
print(final)


# %%
print(Counter(final.values()))

# Four forms produce three bookings. Two people want the afternoon and one wants the morning. A Counter applied directly to all four forms would count a withdrawn morning place. Leading zeros remain part of the identifiers.
#
# **Check yourself.** What if a session has only one afternoon place?
#
# **Reasoning.** The final mapping identifies demand. It does not encode when each student switched to that session. Consult the form sequence before applying a first-come rule.
# ## 23 · Reconcile attendance
#
# Door scans contain repeat visits. Compare unique visitors with confirmed bookings and report repeat scans separately. The difference between counts alone cannot reveal a missing guest replaced by an unregistered visitor. Use the identities to reconcile both sides.

# %%
scans = ["008", "008", "009", "011"]
seen = set(scans)
print(len(scans), len(seen))


# %%
print(sorted(set(final) - seen), sorted(seen - set(final)))


# %%
print(Counter(scans).most_common(1))

# There are three unique scans and three bookings. ID 007 is absent and ID 011 requires investigation. The totals balance by accident. The repeat scan for 008 might be re-entry, a faulty reader or ticket sharing.
#
# **Check yourself.** Which number would you use to order lunches?
#
# **Reasoning.** Use expected unique people including verified walk-ins. Door workload might instead depend on the number of scans. State whether re-entry receives a second meal.
# ## 24 · Choose a storage design
#
# A manager wants the raw sequence, a searchable current register, a roster of unique visitors and a list of outstanding issues. Preserve the log once and derive the other structures. Make a small test that fails if a future change loses confirmed guests.

# %%
matched = seen.intersection(final)
print(sorted(matched))


# %%
audit = {
    "confirmed": len(final),
    "matched": len(matched),
    "missing": len(set(final) - seen),
}
print(audit)


# %%
assert audit["confirmed"] == audit["matched"] + audit["missing"]
print("Reconciled")

# ### Read the code
#
# **`assert`**  An assertion states a condition that should hold if the calculation is correct. A false condition stops the example and points to the failed assumption. Test a known answer independently of the formula and retain explicit checks for invalid user input.
# The left side counts bookings. On the right every registered person belongs to exactly one of two groups. Unregistered scans have their own exception list. This kind of disjoint partition is a powerful check before graduating to joins on larger tables.
#
# **Check yourself.** Which object should be saved for a future investigation?
#
# **Reasoning.** Save the event log, time information and rule version. A final summary alone cannot reconstruct who changed sessions or when.
# ## 25 · Trace an event prefix
#
# The auction host receives four ordinary bids followed by a correction from Asha and a matching bid from Ravi. Replay the list from the beginning. At each step ask whether a new person entered or a known person sent another event. Use the cleaned spellings for comparison while keeping the source log.
#
# ### How to run the six experiments
#
# Start with the question and make a prediction on paper. In the reader, drag the slider to test it. For a keyboard alternative, focus the slider and press an arrow key. The Python version gives you the full calculation and the data behind the picture.
#
# Each block defines a small calculator called compare. The number in its name identifies the experiment. The input x stands for one proposed setting. The two expressions after return give the two results for that setting, in the same order as the table headings. Try calling the function with one number before reading the diagram.
#
# The supplied plotting code repeats this calculation over a list of settings. The range ends just before its upper bound. Zip gathers the first answers into one series and the second answers into another. The vertical dotted line marks the starting choice. Use the three printed rows to check the low, starting and high settings. The table below includes nearby points so you can spot a sudden change.
#
# **Predict first.** Set events processed to 4. Estimate raw names and clean names before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_1(x):
    return len(
        set([" Asha", "Neel", "asha", "Ravi", "asha", "Ravi"][:x])
    ), len(set(["asha", "neel", "asha", "ravi", "asha", "ravi"][:x]))


settings = list(range(0, 7, 1))
results = [compare_1(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 4, 6]:
    amount_a, amount_b = compare_1(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Raw names", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="Clean names",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(4, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Events processed", title="Trace an event prefix")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Events processed | Raw names | Clean names |
# |---:|---:|---:|
# | 0 | 0 | 0 |
# | 3 | 3 | 2 |
# | 4 | 4 | 3 |
# | 5 | 4 | 3 |
# | 6 | 4 | 3 |
#
# Between settings 3 and 5, **raw names** changes by +1.000 and **clean names** by +1.000.
#
# The empty prefix contains no people. The third submission creates a fourth-looking spelling problem before Ravi arrives. Once both spellings become asha, the third event changes the price history but leaves the number of distinct people unchanged. A running view catches the exact event at which a count diverges.
#
# **Check yourself.** Why keep the raw name after creating a matching key?
#
# **Reasoning.** Two people might share the same simplified spelling. An organiser can inspect the source evidence and verify bidder IDs before merging their histories permanently.
# ## 26 · Move a slice boundary
#
# The auctioneer audits bids in two consecutive batches. The cut is the first event belonging to the second batch. Build the prefix with an excluded stop and the suffix with an included start. The two subtotals describe the sum of offers submitted, a workload check independent of the winning price.
#
# **Predict first.** Set split position to 2. Estimate before cut and after cut before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_2(x):
    return sum([500, 620, 700, 650, 550][:x]), sum(
        [500, 620, 700, 650, 550][x:]
    )


settings = list(range(0, 6, 1))
results = [compare_2(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 2, 5]:
    amount_a, amount_b = compare_2(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Before cut", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="After cut",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(2, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Split position", title="Move a slice boundary")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Split position | Before cut | After cut |
# |---:|---:|---:|
# | 0 | 0 | 3,020 |
# | 1 | 500 | 2,520 |
# | 2 | 1,120 | 1,900 |
# | 3 | 1,820 | 1,200 |
# | 5 | 3,020 | 0 |
#
# Between settings 1 and 3, **before cut** changes by +1,320.000 and **after cut** by -1,320.000.
#
# Moving the cut by one transfers one amount from the suffix to the prefix. Their combined total remains ₹3,020 even when one side is empty. A repeated or omitted event would violate this conservation check. This is the same boundary convention used by many array operations.
#
# **Check yourself.** How could totals balance despite a mistake?
#
# **Reasoning.** Two equal-valued events could be swapped or substituted. Reconcile unique event IDs and the order of the reconstructed list as well as monetary totals.
# ## 27 · A later lower offer
#
# Asha has bid ₹700 and then submits one more amount. Neel’s best remains ₹620 and Ravi’s remains ₹650. Compare a dictionary updated by simple assignment with a dictionary that records the highest valid amount. Track Asha’s entry first before selecting a winner across the room.
#
# **Predict first.** Set last asha offer to 550. Estimate latest entry and highest entry before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_3(x):
    return x, max(700, x)


settings = list(range(500, 801, 10))
results = [compare_3(v) for v in settings]
first_series, second_series = zip(*results)
for v in [500, 550, 800]:
    amount_a, amount_b = compare_3(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Latest entry", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Highest entry",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(550, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Last Asha offer", title="A later lower offer")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Last Asha offer | Latest entry | Highest entry |
# |---:|---:|---:|
# | 500 | 500 | 700 |
# | 540 | 540 | 700 |
# | 550 | 550 | 700 |
# | 560 | 560 | 700 |
# | 650 | 650 | 700 |
# | 800 | 800 | 800 |
#
# Between settings 540 and 560, **latest entry** changes by +20.000 and **highest entry** by +0.000.
#
# At ₹550 the latest-entry dictionary would send the prize to Ravi while the maximum policy retains Asha. Above the old record both rules agree. This is a case where a technically correct dictionary update can implement the wrong agreement.
#
# **Check yourself.** When is simple assignment appropriate?
#
# **Reasoning.** Use it for a rule in which later instructions explicitly replace earlier ones, such as a workshop preference. For bids, agree on cancellations and decreases before choosing the aggregation.
# ## 28 · Test a tie rule
#
# Two bids have been verified at ₹700 and ₹620. Ravi may enter an amount close to either. The auction requires the complete leader list to be published before any tie-break. Compare the number of people at the highest amount with the number that clear a reserve of ₹650.
#
# **Predict first.** Set ravi offer to 700. Estimate joint leaders and reserve met before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_4(x):
    return [700, 620, x].count(max(700, 620, x)), sum(
        v >= 650 for v in [700, 620, x]
    )


settings = list(range(600, 751, 10))
results = [compare_4(v) for v in settings]
first_series, second_series = zip(*results)
for v in [600, 700, 750]:
    amount_a, amount_b = compare_4(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Joint leaders", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Reserve met",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(700, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Ravi offer", title="Test a tie rule")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Ravi offer | Joint leaders | Reserve met |
# |---:|---:|---:|
# | 600 | 1 | 1 |
# | 680 | 1 | 2 |
# | 690 | 1 | 2 |
# | 700 | 2 | 2 |
# | 710 | 1 | 2 |
# | 750 | 1 | 2 |
#
# Between settings 690 and 710, **joint leaders** changes by +0.000 and **reserve met** by +0.000.
#
# A tie at the very top occurs at one setting. At ₹620 Ravi matches a lower offer and there is still only one leader. A comparison between the first two unsorted names could miss the true tie. The reserve count answers a separate eligibility question.
#
# **Check yourself.** Would stable sorting settle the prize fairly?
#
# **Reasoning.** Only when the announced procedure gives the earlier qualifying offer priority and the input order actually represents that event time. Otherwise preserve the tie for the published rule.
# ## 29 · Reconstruct a preference change
#
# A workshop desk receives five session preferences. Student 007 switches from morning to afternoon. A second person later changes in the opposite direction. Each identifier may own only one current booking. Compare the count of all submitted morning choices with the count surviving in the final mapping.
#
# **Predict first.** Set forms read to 3. Estimate morning forms and current am before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_5(x):
    return ["AM", "PM", "PM", "AM", "AM"][:x].count("AM"), list(
        dict(
            [
                ("007", "AM"),
                ("008", "PM"),
                ("007", "PM"),
                ("009", "AM"),
                ("008", "AM"),
            ][:x]
        ).values()
    ).count("AM")


settings = list(range(0, 6, 1))
results = [compare_5(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 3, 5]:
    amount_a, amount_b = compare_5(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Morning forms", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Current AM",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(3, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Forms read", title="Reconstruct a preference change")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Forms read | Morning forms | Current AM |
# |---:|---:|---:|
# | 0 | 0 | 0 |
# | 2 | 1 | 1 |
# | 3 | 1 | 0 |
# | 4 | 2 | 1 |
# | 5 | 3 | 2 |
#
# Between settings 2 and 4, **morning forms** changes by +1.000 and **current am** by +0.000.
#
# The third form can decrease the current count even though no form is deleted from the source list. The two views support different tasks. A clerk handling every revision needs the first history. The person setting up chairs needs the latest valid preference for each ID.
#
# **Check yourself.** Why retain identifiers as strings?
#
# **Reasoning.** Leading zeros may be part of an issued identifier. Keep their representation consistent across systems so a typed change actually replaces the intended registration.
# ## 30 · Verify door scans
#
# Three people booked. The scanner records one repeated visitor, two further identities and finally a late arrival. Use set intersections to count verified guests and set differences to count people needing registration checks. Keep the repeated scan in the event log for workload analysis.
#
# **Predict first.** Set scans received to 4. Estimate verified guests and id checks before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_6(x):
    return len(
        set(["008", "008", "009", "011", "007"][:x]) & {"007", "008", "009"}
    ), len(
        set(["008", "008", "009", "011", "007"][:x]) - {"007", "008", "009"}
    )


settings = list(range(0, 6, 1))
results = [compare_6(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 4, 5]:
    amount_a, amount_b = compare_6(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Verified guests", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="ID checks",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(4, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Scans received", title="Verify door scans")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Scans received | Verified guests | ID checks |
# |---:|---:|---:|
# | 0 | 0 | 0 |
# | 3 | 2 | 0 |
# | 4 | 2 | 1 |
# | 5 | 3 | 1 |
#
# Between settings 3 and 5, **verified guests** changes by +1.000 and **id checks** by +1.000.
#
# A second scan by 008 changes neither count. At four scans there are three unique people but only two verified guests. The last arrival resolves the missing confirmed guest without resolving the unmatched 011. Equal totals never substitute for an identity-level comparison.
#
# **Check yourself.** How many recorded events still require evidence after the last scan?
#
# **Reasoning.** The unmatched ID needs registration evidence. The repeat scan is a separate operational question if re-entry was restricted. Do not treat those issues as the same event.
# ## 31 · Classroom case
#
# Who won the auction?
# ### How should the auction remember a bid?
#
# Think of the auctioneer reading a message aloud. The name and amount belong together. That pair is a **tuple**. A chronological list of these pairs records what happened. A dictionary answers a different question quickly, such as “What is Ravi’s best offer?” A set of names answers “How many distinct people are here?” You can derive those summaries from events. You cannot reconstruct the original events from a set.
#
# | Operation | Read it as | Watch out for |
# |---|---|---|
# | `bids[1]` | Second event | Indexing starts at zero |
# | `bids[1][0]` | Name on the second event | The second index enters the tuple |
# | `bids[-2:]` | Last two events | Slicing returns a new list |
# | `bids.append(("Ravi", 750))` | Add an event | This changes the existing list |
#
# ### Decode a loop before the shorthand
#
# `for name, amount in bids` takes one pair at a time and assigns its two values to two variables. The lines indented below it run once per pair. In a list comprehension such as `[amount for name, amount in bids]`, the expression at the front tells Python what to save after each pass. Try reading the part after “for” first.
#
# A string method creates a cleaned value. The raw spelling survives in the source list. Sorting with `key=lambda pair: pair[1]` gives Python a tiny function whose answer is the field to compare. Sorting entire tuples without this instruction compares names first.
#
# **Self-check.** Two “Asha” accounts have different customer numbers. Would trimming the name and keeping only the higher bid be valid? No. Normalise spelling for display, but use the customer number as the key when identity matters.
# ### Preserve the evidence
# A list keeps order. Each tuple pairs a name with a rupee bid. Index 0 means the first entry and −1 the last. A slice stops just before its second index.

# %%
bids = [(" Asha",500), ("Neel",620), ("asha",700), ("Ravi",650)]
print(bids[0], bids[-1], bids[1:3])
print(bids[0][1])

# ### Track a changing record
#
# |Event|Key|Best so far (₹)|
# |---|---|---|
# |First Asha bid|asha|500|
# |Second Asha bid|asha|700|
# |Hypothetical later bid|asha|700|
#
# Suppose the last bid was ₹550. A running maximum keeps the ₹700 record. A blind update would overwrite it.
# ### Decide what counts as the same bidder
# A set retains distinct values. Strip outer spaces and fold case before counting. Two people can still share a name, so a real auction would need bidder IDs.

# %%
names = [name.strip().casefold() for name, amount in bids]
print(names)
print("Unique bidders", len(set(names)))

# The expression inside the brackets creates one cleaned string per pair. The result keeps all four events for audit.
# ### Rank without losing the winning bid
# A dictionary associates a unique key with a value. Each iteration visits a pair. For positive bids, zero is a safe starting value. Taking the maximum prevents a later lower bid from replacing an earlier one.

# %%
best = {}
for name, amount in bids:
    key = name.strip().casefold()
    best[key] = max(best.get(key, 0), amount)
ranking = sorted(best.items(), key=lambda pair: pair[1], reverse=True)
print(ranking)
winners = [key for key in best if best[key] == max(best.values())]
print("Winners", winners)

# The sorting key extracts the amount. Returning every name at the maximum avoids a silent tie-break.

# %%
import matplotlib.pyplot as plt
plt.barh(list(best),list(best.values()), color="#006B62")
plt.xlabel("Best bid (INR)")
plt.title("Four bid events produce three contenders")
plt.show()

# Asha wins at ₹700. Append a bid of ₹600 from Asha. Predict which answer would change if you used simple assignment instead of max.
# ### In class · 15 minutes
# Add a ₹700 bid from Ravi followed by ₹550 from Asha. Return all tied winners. Propose a fair tie rule and show that reversing the input leaves the winning amount unchanged.
#
# **Exit question** · Which structure preserves every bid in arrival order? Choose between “List of pairs” and “Set of names”. Defend your answer before checking the interactive reader.
# ## 32 · Independent assignment
#
# Append Ravi at ₹700 followed by Asha at ₹550 to the original four events. Recover every joint leader under the highest-bid rule, then reverse arrival order and check the result again.
#
# Include your code, a small evidence table and a two-sentence decision. State the assumption that would most change your answer.
#
# **Discussion.** Which operations preserve the evidence needed to investigate a disputed bid?
# ### Worked solution

# %%
def leaders(log):
    best = {}
    for name, amount in log:
        key = name.strip().casefold()
        best[key] = max(best.get(key, 0), amount)
    return sorted(k for k, v in best.items() if v == max(best.values()))


log = [
    (" Asha", 500),
    ("Neel", 620),
    ("asha", 700),
    ("Ravi", 650),
    ("Ravi", 700),
    ("Asha", 550),
]
print(leaders(log), leaders(log[::-1]))

# Asha and Ravi both qualify at ₹700 in either direction. The set of leaders is invariant to event order for this rule. A secondary rule based on time would still depend on the actual log. Retain the original before attempting the reverse-order audit.
# ### Method index
#
# |Name|First explained in|
# |---|---|
# |`append`|06 · Append, extend and insert|
# |`assert`|24 · Choose a storage design|
# |`casefold`|01 · Strings preserve identity|
# |`copy`|06 · Append, extend and insert|
# |`count`|10 · Search and membership|
# |`Counter`|21 · Count participation|
# |`deepcopy`|08 · Copying and shared references|
# |`dict`|20 · Ties and empty auctions|
# |`enumerate`|12 · Position and pairing|
# |`extend`|06 · Append, extend and insert|
# |`get`|15 · Dictionaries and defaults|
# |`import`|08 · Copying and shared references|
# |`index`|10 · Search and membership|
# |`insert`|06 · Append, extend and insert|
# |`int`|03 · Split and join text|
# |`items`|16 · Keys, values and items|
# |`len`|01 · Strings preserve identity|
# |`list`|12 · Position and pairing|
# |`max`|10 · Search and membership|
# |`min`|10 · Search and membership|
# |`pop`|07 · Update and withdraw entries|
# |`print`|01 · Strings preserve identity|
# |`remove`|07 · Update and withdraw entries|
# |`repr`|01 · Strings preserve identity|
# |`set`|13 · Sets and uniqueness|
# |`setdefault`|18 · Group a history by person|
# |`sort`|19 · Sort with a business rule|
# |`sorted`|13 · Sets and uniqueness|
# |`split`|03 · Split and join text|
# |`strip`|01 · Strings preserve identity|
# |`sum`|16 · Keys, values and items|
# |`type`|09 · Tuples and unpacking|
# |`zip`|12 · Position and pairing|
