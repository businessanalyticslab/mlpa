# Python cell script · V01 · Matplotlib from first marks to figures
# https://businessanalyticslab.github.io/mlpa/guides/V01.html
from IPython.display import display
# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/V01.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v01-matplotlib/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v01-matplotlib/practice.ipynb)
# # V01 · Matplotlib from first marks to figures
#
# ### When does capacity run out?
#
# A café can take 45 orders per hour. Compare three successive counts of 32, 58 and 72. Which shift deserves cover first?

# %%
import matplotlib.pyplot as plt

hours = [11, 12, 13]
orders = [32, 58, 72]
plt.bar(hours, orders, color=["#00695c", "#b34b19", "#b34b19"])
plt.axhline(45, color="#444590", ls="--", label="Capacity 45")
plt.xticks(hours, ["11 am", "Noon", "1 pm"])
plt.ylabel("Orders in the hour")
plt.legend()
plt.show()

# The 1 pm hour exceeds capacity by 27 orders. Noon is also above capacity. The horizontal reference turns a count chart into a staffing decision.
#
# **Check yourself.** Does this prove the café lost 40 sales?
#
# **Reasoning.** No. The queue might absorb some demand. You need observed abandonment to estimate lost sales.
# ![Does the horizontal order matter? Time — Connect adjacent hours. Groups — Use separate bars.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/V01.png)
# ### The full case
#
# The café has eight hourly counts, a staffing target and room for one figure in the meeting. How can a chart reveal exactly when capacity runs out?
#
# ### Before you begin
#
# Bring a basic NumPy vocabulary. Each figure is created from numbers inside this chapter. Run the setup before experimenting with later panels.
#
# Use the interactive guide to read, search and try the experiments without an account. For editable code, open the lesson in Colab, save a copy and run the first cell with Shift + Enter. The output belongs to the code directly above it. A saved result can remain visible after you disconnect. Run from the beginning whenever you reopen the notebook so that the names in memory match the examples.
#
# In Spyder, open the lesson script, place the cursor in the first block and use Run cell. Work down the file. Compare the console or Plots pane with the illustrated guide. For a local installation use the [course requirements](https://github.com/businessanalyticslab/mlpa/blob/main/requirements.txt). If a module cannot be found, check which Python interpreter your editor uses.
#
# ### Study plan
#
# | Session | Sections | Focus |
# |---|---|---|
# |1|01–06|Canvas and axes|
# |2|07–12|Marks and comparisons|
# |3|13–18|Distributions and scales|
# |4|19–24|Design and export|
#
# Finish each session by explaining one output to a classmate without showing the code. After the four sessions, use sections 25–30 to test assumptions and the final assignment to make your own recommendation. In a short class, complete one session and one experiment, then use the worked answers for revision.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 25–31 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v01-matplotlib/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/v01-matplotlib/lesson.py)
# ## 01 · Start with a comparison
#
# A manager wants to know when to call in extra staff. A list of hourly orders shows magnitude. A line between successive counts reveals how demand builds and recedes. Decide first whether connecting observations has a meaning. Hours have a sequence. Products on a shelf generally do not.

# %%
import numpy as np
import matplotlib.pyplot as plt

hours = np.arange(9, 17)
orders = np.array([12, 18, 32, 58, 72, 49, 31, 20])
print(list(zip(hours, orders)))

# ### Read the code
#
# **`import`**  An import makes another module available in the running process. An alias such as np is just a shorter local name. Run the import cell after every restart. If the module is missing, install the package in the environment used by this notebook.
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.
#
# **`print`**  A print call displays each argument from left to right. A comma separates arguments in the call. Python normally puts a space between displayed values and a newline after the last one. To reuse a calculation, give its value a name before printing it.
#
# **`list`**  Converting an iterator into a list consumes it and saves the resulting elements. This is handy when inspecting a small sequence twice. It may allocate substantial memory when the source is large.
#
# **`zip`**  The first result contains the first element of each supplied iterable, and so on. Ordinary pairing ends at the shortest input. A strict check is useful when missing entries would silently exclude a transaction.

# %%
print(hours[orders.argmax()], orders.max(), orders.sum())

# ### Read the code
#
# **`argmax`**  An index of a maximum is useful for locating the associated observation. If several positions share that value, the first can be returned. On a multidimensional array a flattened position needs conversion back to coordinates.
#
# **`max`**  When applied to a sequence this retrieves its largest element under the chosen ordering. Matched maxima can be important even though one result is returned. Check for a tie before assigning a single winner.
#
# **`sum`**  Adding a collection is meaningful when its entries share a unit and refer to nonoverlapping contributions. For a table or array specify the direction if there is any ambiguity. For incomplete data inspect the missing-value policy.

# %%
plt.plot(hours, orders, "o-")
plt.xlabel("Hour of day")
plt.ylabel("Orders during hour")
plt.show()

# ### Read the code
#
# **`plot`**  A line follows the supplied sequence. Sort by the intended horizontal coordinate if position represents progression. Markers reveal where observations actually exist. Lines between observations can imply values that were never measured.
# The peak is 72 orders in the hour beginning at 13. The straight segments connect counts for adjacent hours. They do not reveal exactly what happened at 12.30. An hourly total is an interval measurement drawn here at its starting hour.
#
# **Check yourself.** What would you plot to compare only three menu items?
#
# **Reasoning.** Use bars or points on a category axis. Connecting arbitrary categories would imply an ordering that the business did not define.
# ## 02 · Figure, Axes and artists
#
# A Figure is the complete canvas. An Axes is one plotting area containing marks and scales. An Axis manages a coordinate direction with its ticks. Each line, label or patch is an artist. Retain references so later instructions modify the intended object, especially when a report contains several charts.

# %%
fig, ax = plt.subplots(figsize=(7, 3))
print(type(fig).__name__, type(ax).__name__)
plt.close(fig)

# ### Read the code
#
# **`subplots`**  This constructor returns the whole Figure and either a single Axes or an array of panels. Use the Figure for export and shared layout, then address each panel by its reference. The shape of the returned axes depends on the grid.
#
# **`type`**  Read a type as a contract for operations. Two objects can print nearly identically while behaving differently under addition or multiplication. Check the actual type of a surprising result before rewriting the surrounding formula.

# %%
fig, ax = plt.subplots()
(line,) = ax.plot(hours, orders)
print(type(line).__name__, len(fig.axes))
plt.close(fig)

# ### Read the code
#
# **`len`**  Length counts the outermost entries. For text it counts characters, for a list it counts items, for a DataFrame it counts rows and for a dictionary it counts distinct keys. Decide which unit of observation the result represents.

# %%
fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
(line,) = ax.plot(hours, orders)
line.set_color("#006b62")
ax.set(xlabel="Hour", ylabel="Orders", title="The lunch rush peaks at 13")
plt.show()

# ### Read the code
#
# **`set`**  A set keeps unique hashable members. Its iteration order is unsuitable for reconstructing arrival or priority. Use a sorted presentation when the report needs a stable display order.
# plot returns a list even when you drew one line. The comma after line unpacks the only item. The first examples close the canvas after inspection. The final example displays it. This avoids leaving many empty figures in memory.
#
# **Check yourself.** Why use ax.plot instead of relying on the current axes?
#
# **Reasoning.** The explicit receiver identifies the target. It prevents the next series from landing in whichever panel happened to be active.
# ## 03 · Size, layout and pixels
#
# Figure dimensions are given in inches. Raster resolution is measured in dots per inch. Multiplying each physical dimension by the resolution gives the planned pixel dimensions before cropping. A notebook viewer can rescale the displayed result independently of those values.

# %%
fig, ax = plt.subplots(figsize=(6, 3), dpi=120)
print(fig.get_size_inches(), fig.dpi)
plt.close(fig)


# %%
print(np.array([6, 3]) * 120, np.array([6, 3]) * 240)


# %%
fig, ax = plt.subplots(figsize=(8, 2.7), layout="constrained")
ax.plot(hours, orders)
ax.set(
    title="An hourly operating profile",
    xlabel="Opening hour of interval",
    ylabel="Order count",
)
plt.show()

# Doubling dpi doubles width and height in pixels and approximately quadruples the number of pixels. It will not rescue an overcrowded legend, a tiny type size or the wrong aspect ratio. Constrained layout reserves space for titles and labels.
#
# **Check yourself.** What if a report will be read on a narrow phone?
#
# **Reasoning.** Test the physical display width, reduce unnecessary text and prefer vertically stacked panels. A wide screenshot can make labels unreadable even with high resolution.
# ## 04 · Line styles and reference series
#
# Compare demand with the number of orders one team can handle. A capacity line represents a policy assumption, so give it a different style and label. The marker locates the observed hour. The line guides the eye. Colour and line style should still distinguish the series in a monochrome printout.

# %%
capacity = 45
print(hours[orders > capacity])


# %%
print(np.maximum(orders - capacity, 0))


# %%
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(hours, orders, color="#354a91", lw=2.5, marker="o", label="Orders")
ax.axhline(capacity, ls="--", color="#b54b00", label="One team")
ax.set(xlabel="Hour", ylabel="Orders per hour")
ax.legend(frameon=False)
plt.show()

# ### Read the code
#
# **`axhline`**  The y coordinate uses the plotted quantity while the default endpoints stretch across the axes. A constant service promise belongs here. State the comparison direction and whether equality satisfies the rule.
#
# **`legend`**  Labels identify plotted artists. Keep the order and styling consistent with the reader’s task. Place a legend outside a dense area when it covers evidence, or label a small number of series directly.
# Three hourly counts exceed 45. A horizontal line uses a y value in data coordinates and spans the panel by default. A legend identifies the two meanings. The gap is an estimate of workload beyond capacity, not observed lost orders.
#
# **Check yourself.** Can you conclude that one extra employee would solve the rush?
#
# **Reasoning.** Only with a defensible estimate of additional throughput. Kitchen capacity, queues and how long orders wait can change the result.
# ## 05 · Scales and explicit ticks
#
# Ticks translate visual positions into meaningful values. Increasing the number of ticks can make a short chart harder to read. Set positions and labels together. Choose limits that keep every observation visible and leave space for a label above the peak.

# %%
ticks = hours[::2]
print(ticks)


# %%
labels = [f"{h:02d}:00" for h in ticks]
print(labels)


# %%
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(hours, orders, "o-")
ax.set_xticks(ticks, labels)
ax.set(ylim=(0, 85), ylabel="Orders", xlabel="Time")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
plt.show()

# The tick positions are numeric hours even though the display labels are clock strings. A light grid supports comparison against the y scale. Dense vertical lines would compete with the steep rise we want readers to notice.
#
# **Check yourself.** Why avoid relabelling without matching positions?
#
# **Reasoning.** An automatic locator can change the positions after resizing. The same text could then describe a different coordinate.
# ## 06 · Annotate a decision
#
# An annotation connects a short statement to evidence. Use the calculated location of the maximum so that an updated series moves the arrow. Put the target in data coordinates and offset the text in points so its distance from the marker remains legible.

# %%
i = int(orders.argmax())
peak = (hours[i], orders[i])
print(peak)

# ### Read the code
#
# **`int`**  The integer constructor parses a whole-number string or truncates a fractional numeric input towards zero. It cannot decide whether rounding up, rounding down or rejecting a fraction suits the business rule. Make that choice explicitly.

# %%
print(f"{peak[1]} orders at {peak[0]}:00")


# %%
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(hours, orders, "o-", color="#006b62")
ax.set(xlabel="Hour", ylabel="Orders", ylim=(0, 98))
ax.annotate(
    f"Peak of {peak[1]}",
    xy=peak,
    xytext=(-85, 18),
    textcoords="offset points",
    arrowprops={"arrowstyle": "->"},
)
plt.show()

# ### Read the code
#
# **`annotate`**  The target xy and label position xytext can use different coordinate systems. Attach the target to calculated data values and move the words by a small screen-space offset. Check readability after resizing and export.
# The arrow tip remains attached to the peak. The text position is relative to the point. The extra headroom prevents clipping. Prefer one decision-relevant annotation over labelling every observation when the aim is to locate the busiest hour.
#
# **Check yourself.** What if two hours tie?
#
# **Reasoning.** argmax identifies the first. Use all positions equal to the maximum and describe a peak window or annotate both without overlap.
# ## 07 · Show time windows and excess
#
# A shaded interval can identify a staffing shift. Shading between curves can show the magnitude by which one quantity exceeds another. For counts covering hourly intervals a step representation better describes when a constant hourly value applies.

# %%
edges = np.r_[hours, 17]
print(edges)


# %%
excess = np.maximum(orders - capacity, 0)
print(excess.sum())


# %%
fig, ax = plt.subplots(figsize=(7, 3))
ax.stairs(orders, edges, baseline=None, color="#354a91")
ax.axvspan(12, 15, color="#006b62", alpha=0.1)
ax.axhline(capacity, ls="--", color="#b54b00")
ax.set(
    xlabel="Hour",
    ylabel="Orders",
    title="Three hours beyond one-team capacity",
)
plt.show()

# ### Read the code
#
# **`axvspan`**  The start and end use horizontal data coordinates. A shaded interval can identify a selected comparison window. Use transparency so the underlying observations remain visible and state why those boundaries were chosen.
# Eight intervals require nine edges. The final edge closes the 16 to 17 interval. The shaded window covers noon through the end of the 14 hour. The total excess is 44 orders if surplus capacity elsewhere cannot be transferred into that window.
#
# **Check yourself.** Could the morning team prepare ahead?
#
# **Reasoning.** Some tasks can move earlier while made-to-order items cannot. The graphic should state which capacity assumption underlies the claim.
# ## 08 · Scatter plots and pairs
#
# A scatter plot uses two measured coordinates per observation. Keep each wait paired with its own volume. A line through points sorted by volume would hide their original time order and might look like a fitted relationship. Begin by showing observations alone.

# %%
wait = np.array([2, 3, 5, 10, 14, 8, 6, 4])
print(list(zip(orders, wait)))


# %%
print(np.corrcoef(orders, wait)[0, 1].round(3))

# ### Read the code
#
# **`corrcoef`**  The off-diagonal entry of a two-variable correlation matrix describes their paired linear association. Each diagonal is one for a nonconstant variable. A constant variable has zero spread and cannot yield an ordinary correlation coefficient.

# %%
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.scatter(orders, wait, s=65, alpha=0.8, color="#006b62")
ax.set(
    xlabel="Orders per hour",
    ylabel="Mean wait (minutes)",
    title="Busier hours also have longer waits",
)
plt.show()

# ### Read the code
#
# **`scatter`**  Each mark represents a paired observation when the two coordinate arrays refer to the same rows. Opacity can reveal overlap, but a darker patch cannot recover an exact count. Use a supporting summary for counts.
# The points rise together in these eight simulated hours. The association is descriptive. Staffing and order complexity can affect both variables. A scatter plot can expose curvature, gaps and outliers before any fitted model imposes a shape.
#
# **Check yourself.** Why inspect corresponding lengths before drawing?
#
# **Reasoning.** Every x needs its own y measurement. Equal lengths are necessary but incorrect ordering can still pair different hours.
# ## 09 · Encode a third measurement
#
# Colour can add a measured dimension to a scatter plot. Here it shows the hour so we can tell rising demand from the afternoon decline. A sequential colour map has an ordered progression. A colour bar translates the shades back to numbers.

# %%
print(hours.min(), hours.max())

# ### Read the code
#
# **`min`**  For several inputs this returns the smallest. For an iterable it can also choose the element with the smallest value of a supplied key function. That distinction lets you retrieve a decision such as production quantity rather than its cost.

# %%
print([(h, w) for h, w in zip(hours, wait) if w >= 8])


# %%
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
dots = ax.scatter(orders, wait, c=hours, cmap="viridis", s=85)
fig.colorbar(dots, ax=ax, label="Hour")
ax.set(xlabel="Orders", ylabel="Wait (minutes)")
plt.show()

# The scatter artist carries both its colours and numerical scale. Passing it to colorbar links them. A marker size s specifies area in squared points. If area represents sales, scale s in proportion to sales and include a size key.
#
# **Check yourself.** Would the same colour scale suit store names?
#
# **Reasoning.** Names have no numerical order. Use distinct category colours and labels or separate panels for stores.
# ## 10 · Rank with horizontal bars
#
# Bars communicate values through length. A common zero baseline makes a bar twice as long correspond to twice the quantity. Sort the labels and values by one shared index. Horizontal bars leave space for descriptive names and align the numbers vertically.

# %%
items = np.array(["Chai", "Wrap", "Cold brew"])
sold = np.array([15, 7, 6])
print(items, sold)


# %%
idx = np.argsort(sold)
print(items[idx], sold[idx])

# ### Read the code
#
# **`argsort`**  The result contains the original positions in sorted order. Use it as a shared ordering for measurements, labels and other aligned fields. This avoids losing the link between a high numerical value and its owner.

# %%
fig, ax = plt.subplots(figsize=(6, 2.7), layout="constrained")
bars = ax.barh(
    items[idx], sold[idx], color=["#b6c7d4", "#b6c7d4", "#006b62"]
)
ax.bar_label(bars, padding=4)
ax.set(xlim=(0, 18), xlabel="Units sold")
plt.show()

# ### Read the code
#
# **`barh`**  Horizontal bars leave space for category names. The first category normally appears near the bottom of a Matplotlib axis. Reverse the order or invert that axis when the report should start with the largest value.
#
# **`bar_label`**  The bar container records the plotted rectangles. Labels can display their values directly. Reserve room beyond the tallest or longest mark so that a numeric label is not clipped at the frame boundary.
# Ascending order appears with the largest bar at the top because the first category is drawn at the bottom. The labels supply exact values, while colour identifies the leader. Always verify the sorted order after changing the data.
#
# **Check yourself.** How would you handle a tie for first?
#
# **Reasoning.** Derive the colour from equality to the maximum for each value. A fixed final highlight assumes a unique winner.
# ## 11 · Group comparable measures
#
# Revenue and contribution are both rupee amounts. Put them against the same numeric axis with two bars centred around each category. The gap between a pair represents ingredient costs. A different unit such as number of buyers belongs on a separate scale.

# %%
revenue = sold * np.array([30, 120, 100])
profit = sold * np.array([18, 45, 60])
print(revenue, profit)


# %%
x = np.arange(len(items))
width = 0.36
print(x - width / 2, x + width / 2)


# %%
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(x - width / 2, revenue, width, label="Revenue", color="#354a91")
ax.bar(x + width / 2, profit, width, label="Contribution", color="#007763")
ax.set_xticks(x, items)
ax.set_ylabel("INR")
ax.legend(frameon=False)
plt.show()

# ### Read the code
#
# **`bar`**  Vertical bars compare lengths from a baseline. When using several series give each a consistent offset or grouping rule. Before stacking, verify that components share units and can legitimately be added.
# The shift is half a bar width on either side of the category centre. The two bars touch inside each group while whitespace separates groups. Wraps collect the most cash but cold brew leaves more towards rent.
#
# **Check yourself.** Why avoid adding these two measures in a stack?
#
# **Reasoning.** Contribution is already part of revenue. Stacking them would double count part of each sale.
# ## 12 · Stack parts of a whole
#
# A valid stack needs mutually exclusive components that add to its total. Split revenue into ingredient expense and contribution. Use the bottom argument to start the second component at the height of the first. Read the complete height as the collected amount.

# %%
expense = revenue - profit
print(expense, expense + profit)


# %%
print((100 * profit / revenue).round(1))


# %%
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.bar(items, expense, label="Ingredients", color="#adbed3")
ax.bar(items, profit, bottom=expense, label="Contribution", color="#006b62")
ax.set(ylabel="Revenue (INR)", ylim=(0, 1100))
ax.legend(ncols=2, frameon=False)
plt.show()

# Only the lower segment shares the zero baseline. To compare upper components precisely, use separate bars. For a composition chart divide each component by its own group total and make the complete bars equally high.
#
# **Check yourself.** What does a 100% stack hide?
#
# **Reasoning.** The total amount collected. A small product and a major product can show equal proportions while contributing very different rupee amounts.
# ## 13 · When a pie chart works
#
# A pie represents a single whole divided into mutually exclusive parts. It can help a reader see whether one category dominates. Similar angles are difficult to compare precisely. Keep the number of slices small and supply values or a better alternative for close differences.

# %%
print(sold.sum(), (100 * sold / sold.sum()).round(1))


# %%
print(np.round(360 * sold / sold.sum(), 1))


# %%
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.pie(
    sold,
    labels=items,
    autopct="%.1f%%",
    startangle=90,
    colors=["#a5d9cc", "#9bb1dc", "#f1bc78"],
)
ax.set_title("Share of 28 units")
plt.show()

# Chai represents slightly more than half of all units. The difference between wraps and cold brew is one item. Bars make that small gap easier to read. The percentage labels may differ from a perfect total by rounding.
#
# **Check yourself.** Would a pie of profit and loss by product be meaningful?
#
# **Reasoning.** Negative components have no simple share of a positive whole. Use a signed bar chart around zero to show gains and losses.
# ## 14 · Histograms and bins
#
# A histogram counts observations inside numeric intervals. Adjacent bars touch because the measurement scale is continuous. Bin choices matter especially for small samples. Compare the numerical counts before interpreting a gap or a second peak.

# %%
times = np.array(
    [
        16,
        17,
        18,
        19,
        19,
        20,
        21,
        22,
        22,
        23,
        23,
        24,
        24,
        25,
        26,
        27,
        28,
        51,
        60,
        80,
    ]
)
print(np.histogram(times, bins=[10, 30, 50, 70, 90]))

# ### Read the code
#
# **`histogram`**  The numerical histogram returns counts and bin boundaries. There is one more boundary than count. Check that all observations lie inside the chosen range before using the returned total as the denominator.

# %%
print(np.histogram(times, bins=np.arange(10, 91, 10))[0])


# %%
fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(
    times, bins=np.arange(10, 91, 10), color="#354a91", edgecolor="white"
)
ax.axvline(45, color="#b54b00", ls="--")
ax.set(xlabel="Journey duration (minutes)", ylabel="Trips")
plt.show()

# ### Read the code
#
# **`axvline`**  The x position uses the measured horizontal scale. A vertical reference helps identify a deadline or a distribution centre. A line drawn through a bin cannot reveal how many observations lie on each side within that bin.
# Seventeen trips finish in under thirty minutes. Three long waits appear to the right of the 45-minute promise. When bin widths differ, a density scale makes area meaningful. Counts alone would give wide intervals extra visual weight.
#
# **Check yourself.** Which bin contains a wait exactly at sixty?
#
# **Reasoning.** With these edges it enters the interval from sixty up to seventy. The final interval includes the rightmost boundary.
# ## 15 · Box plots and raw observations
#
# The box spans the middle half of the data. A line inside marks the median. By default whiskers reach observed points within the conventional interquartile fences. Overlay the individual observations so readers can check how much information supports each summary.

# %%
old = np.array(
    [
        21,
        22,
        25,
        26,
        27,
        27,
        28,
        29,
        30,
        30,
        31,
        31,
        32,
        32,
        33,
        34,
        35,
        37,
        39,
        43,
    ]
)
print(np.quantile(old, [0.25, 0.5, 0.75]))

# ### Read the code
#
# **`quantile`**  The probability argument is a fraction between zero and one. With linear interpolation the result can lie between observations. Keep the chosen interpolation method consistent across groups and report how many measurements support the estimate.

# %%
print(np.quantile(times, [0.25, 0.5, 0.75]))


# %%
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.boxplot([old, times], showfliers=False)
ax.set_xticks([1, 2], ["Before", "After"])
ax.set_ylabel("Minutes")
for j, vals in enumerate([old, times], 1):
    ax.scatter(
        j + np.random.default_rng(j).uniform(-0.08, 0.08, len(vals)),
        vals,
        s=16,
        alpha=0.7,
        color="#006b62",
    )
plt.show()

# ### Read the code
#
# **`boxplot`**  A box describes the quartiles and median. Default whiskers usually end at observations within the interquartile fences. Points beyond the whiskers can be genuine measurements. Hiding flier marks changes the display, not the source.
#
# **`enumerate`**  This iterator supplies a counter and an item on each pass. A chosen starting number affects the displayed counter, leaving the underlying sequence positions unchanged. Use it to attach line numbers to an exception report.
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
# The scatter layer already includes all observations. Turning off the boxplot’s own flier marks avoids drawing extreme trips twice. The small random horizontal offsets help reveal ties. They have no quantitative meaning.
#
# **Check yourself.** Which period has the lower median and larger maximum?
#
# **Reasoning.** The second. A chart of means alone would hide the coexistence of quick typical service and severe delays.
# ## 16 · Build a heatmap
#
# A numerical grid can be read as an image. Give each cell a colour and label the two dimensions explicitly. Here rows represent outlets and columns represent periods. A common colour scale lets us compare every cell with the same reference.

# %%
matrix = np.array([[12, 24, 19, 11], [14, 38, 22, 12], [11, 18, 20, 15]])
print(matrix)


# %%
print(np.unravel_index(matrix.argmax(), matrix.shape))


# %%
fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=40, aspect="auto")
ax.set_xticks(range(4), ["Morning", "Lunch", "Tea", "Evening"])
ax.set_yticks(range(3), ["East", "West", "Central"])
fig.colorbar(image, ax=ax, label="Orders")
for (i, j), v in np.ndenumerate(matrix):
    ax.text(
        j,
        i,
        str(v),
        ha="center",
        va="center",
        color="white" if v > 25 else "black",
    )
plt.show()

# ### Read the code
#
# **`imshow`**  The first array axis normally runs from the top row down and the second runs left to right. Set common limits for colour when comparing several matrices. Independent automatic scaling can conceal a drop in intensity.
#
# **`range`**  A range represents integer values from the included start to the excluded stop in increments of the given step. It can represent a large test population without storing a separate list of all those values.
#
# **`str`**  The string constructor produces text representing a value. This is useful for a label or an ID. A numeric-looking string still follows text operations. Convert it back to a number only after checking the expected format.
# The maximum is at row one, column one in zero-based array positions. On the chart it is West at lunch. Notice that text coordinates are supplied as horizontal j then vertical i, the reverse of matrix indexing.
#
# **Check yourself.** Why provide the numbers too?
#
# **Reasoning.** Readers can recover exact counts without matching similar shades by eye. A small labelled matrix remains useful in grayscale printing.
# ## 17 · Logarithmic scales
#
# A sales comparison includes businesses operating at very different scales. On a logarithmic axis equal distances represent equal ratios. The gap from ten to one hundred matches the gap from one hundred to one thousand. This is useful for growth factors but easy to misread as an absolute change.

# %%
income = np.array([10, 100, 1000, 10000])
print(np.diff(income))

# ### Read the code
#
# **`diff`**  A first difference compares adjacent values in their current order. A sequence of differences therefore depends on sorting. A pandas result keeps the initial position with a missing value, while a NumPy difference normally shortens that axis.

# %%
print(np.diff(np.log10(income)))


# %%
fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
for ax, scale in zip(axes, ["linear", "log"]):
    ax.plot(range(1, 5), income, "o-")
    ax.set(
        yscale=scale,
        title=scale.capitalize(),
        xlabel="Month",
        ylabel="Revenue (INR)",
    )
    ax.set_xticks(range(1, 5))
plt.show()

# The same growth looks curved on the ordinary scale and straight on the log scale. The latter is evidence of a constant multiplier in these invented data. A logarithm requires positive inputs. Inspect zeros before choosing this display.
#
# **Check yourself.** Should zero-sales months simply disappear?
#
# **Reasoning.** No. Explicitly display them with an alternative scale or a separate panel. Excluding them changes the history presented to the reader.
# ## 18 · Show uncertainty honestly
#
# A point estimate often needs context about variation. Error bars can represent standard deviation, standard error or interval bounds. Compute the quantity before drawing and name it in the chart. Here the bars represent the middle half of observed journeys, which need not be symmetric around the median.

# %%
q = np.quantile(np.stack([old, times]), [0.25, 0.5, 0.75], axis=1)
print(q)

# ### Read the code
#
# **`stack`**  NumPy stacking creates a new axis and requires matching input shapes. Pandas stacking instead moves a column level to the index. Inspect the shape and labels after the operation to see what has become a row.

# %%
err = np.vstack([q[1] - q[0], q[2] - q[1]])
print(err)


# %%
fig, ax = plt.subplots(figsize=(5, 3))
ax.errorbar(
    ["Before", "After"], q[1], yerr=err, fmt="o", capsize=6, color="#006b62"
)
ax.set(
    ylabel="Minutes", title="Median and middle 50% of trips", ylim=(10, 40)
)
plt.show()

# ### Read the code
#
# **`errorbar`**  Supply uncertainty distances from the displayed coordinate. A two-row input can specify different lower and upper distances. Show the interval definition beside the graphic to distinguish variability of observations from uncertainty about an estimate.
# The first row of errors contains lower distances and the second contains upper distances. Passing quartile coordinates directly as lengths would exaggerate the interval. These marks describe the distribution of individual trips.
#
# **Check yourself.** Can you infer statistical significance from these bars?
#
# **Reasoning.** No. They are quartile ranges. A test or interval for a difference in medians requires its own assumptions and calculation.
# ## 19 · Draw a comparison band
#
# A planning team supplies low, central and high sales scenarios. Use fill_between to depict the space between the outer curves. Validate that each low value lies below its corresponding high value. A shaded range needs a statement about how its bounds were chosen.

# %%
low = orders * 0.8
high = orders * 1.2
print(low.round(1))


# %%
print(np.all(low <= orders), np.all(high >= orders))

# ### Read the code
#
# **`all`**  A universal check requires every supplied condition to succeed. An empty collection passes this test because no failing example exists. If a nonempty sample is required, test its size separately before reporting success.

# %%
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.fill_between(
    hours, low, high, color="#a5d9cc", alpha=0.7, label="±20% scenario"
)
ax.plot(hours, orders, color="#006b62", label="Base")
ax.set(xlabel="Hour", ylabel="Orders")
ax.legend(frameon=False)
plt.show()

# The band is wider around the peak because it is a percentage of a larger number. It has no calibrated probability of containing the next day. Keep the word scenario in the legend to prevent an accidental confidence claim.
#
# **Check yourself.** How would a constant ten-order error look?
#
# **Reasoning.** The upper and lower curves would stay a fixed distance apart except where a lower bound is truncated at zero.
# ## 20 · Arrange small multiples
#
# Several panels can hold one visual argument. Share a scale when the panels measure the same quantity. Use independent axes with clear units when the measures differ. A shared horizontal axis lets the reader align events in time without introducing a second vertical scale on one plot.

# %%
print(np.column_stack([hours, orders, wait]))


# %%
print(hours[orders.argmax()], hours[wait.argmax()])


# %%
fig, axes = plt.subplots(
    2, 1, sharex=True, figsize=(7, 4.6), layout="constrained"
)
axes[0].bar(hours, orders, color="#354a91")
axes[1].plot(hours, wait, "o-", color="#006b62")
axes[0].set_ylabel("Orders")
axes[1].set(xlabel="Hour", ylabel="Wait (min)")
fig.suptitle("Order volume and waiting time peak together")
plt.show()

# The panels align at hour thirteen. They reveal a coincident peak while keeping minutes separate from counts. A shared time axis does not prove that volume alone created the delay. Compare staffing and order complexity before acting.
#
# **Check yourself.** When would sharey be useful?
#
# **Reasoning.** Comparing the same hourly sales measure for two outlets. A common y scale prevents an automatic zoom from making a small outlet look equally busy.
# ## 21 · Colour, contrast and accessibility
#
# Choose colour according to the meaning of the variable. Ordered values need a lightness progression. Deviations around a target benefit from a diverging scale centred on zero. Nominal groups need distinct labels or patterns. Add redundant cues for readers who cannot reliably distinguish hues.

# %%
delta = orders - capacity
print(delta)


# %%
print(np.where(delta > 0, "Over", "Within"))

# ### Read the code
#
# **`where`**  With a condition and two alternatives, the result uses the first alternative at true positions and the second elsewhere. Both argument expressions can be evaluated before selection. Use a guarded numerical operation when an invalid division is possible.

# %%
fig, ax = plt.subplots(figsize=(7, 3.3))
bars = ax.bar(hours, delta, color=np.where(delta > 0, "#b54b00", "#354a91"))
for bar, value in zip(bars, delta):
    if value > 0:
        bar.set_hatch("//")
ax.axhline(0, color="black", lw=0.9)
ax.set(
    xlabel="Hour",
    ylabel="Orders above capacity",
    title="Hatched bars identify excess demand",
)
plt.show()

# The sign, hatch and colour each help identify a breach. Bars below zero indicate unused hourly capacity. A person reading the chart without colour should still locate the three overloaded hours.
#
# **Check yourself.** How would you describe this chart aloud?
#
# **Reasoning.** Orders exceed the 45-order limit from noon through the hour starting at 14. The largest gap occurs at 13 and equals 27 orders.
# ## 22 · Export and inspect
#
# Save the Figure object that contains the final design. Raster formats store coloured pixels. Vector formats can retain paths and text as scalable objects. Use an in-memory file to verify export without writing over a previous report. Replace the buffer with a new file name to save locally.

# %%
from io import BytesIO

fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
ax.plot(hours, orders, "o-")
ax.set(xlabel="Hour", ylabel="Orders")
png = BytesIO()
fig.savefig(png, format="png", dpi=160)
print(png.getvalue()[:8])
plt.close(fig)

# ### Read the code
#
# **`savefig`**  Give the file a format appropriate to the delivery channel. Save through a retained Figure reference and inspect the exported result. A tight crop may change the final pixel dimensions compared with the original drawing canvas.

# %%
svg = BytesIO()
fig.savefig(svg, format="svg")
print(b"<svg" in svg.getvalue())


# %%
from IPython.display import display, Image

display(Image(data=png.getvalue(), width=600))

# A closed figure can still be saved through a retained Python reference. Saving before display is a simple habit that avoids empty output in interactive backends. Inspect exported labels at their intended size and preserve a source file for later revision.
#
# **Check yourself.** Which format would you give a printer?
#
# **Reasoning.** Ask for the accepted format and final dimensions. A vector PDF suits many line graphics. Dense image content may still require an appropriate raster resolution.
# ## 23 · Transfer to a cumulative report
#
# The owner needs to know when the hundredth item was sold. A cumulative line answers a different question from hourly order counts. Use the closing edge of each interval because totals become known at the end. Include the opening value of zero.

# %%
total = np.r_[0, orders.cumsum()]
print(total)


# %%
print(edges[np.flatnonzero(total >= 100)[0]])


# %%
fig, ax = plt.subplots(figsize=(7, 3.3))
ax.step(edges, total, where="post", color="#006b62")
ax.axhline(100, color="#b54b00", ls="--")
ax.set(
    xlabel="Clock hour",
    ylabel="Completed hourly counts",
    title="Cumulative orders recorded at hour end",
)
plt.show()

# At noon the completed count is 62. By 13 it is 120. The hundredth order arrived somewhere within that interval. The step records when the summary was updated. It cannot establish the precise transaction minute.
#
# **Check yourself.** What would allow an exact answer?
#
# **Reasoning.** A timestamped transaction log and a rule for handling cancellations and simultaneous orders. Interpolation would add an assumption about arrivals within each hour.
# ## 24 · Build a management figure
#
# Finish with the decision rather than every chart you learned. Show observed demand against the staffing assumption, then show the resulting hourly shortfall. A reader should be able to reproduce the highlighted number from one visible pair of values and the stated capacity.

# %%
print(dict(zip(hours.tolist(), excess.tolist())))

# ### Read the code
#
# **`dict`**  Constructing a mapping from pairs keeps one value per key. A repeated key receives the later value. Preserve a list of events if earlier submissions have an independent audit purpose.

# %%
print(f"Peak shortfall {excess.max()} orders, total {excess.sum()}")


# %%
fig, (top, bottom) = plt.subplots(
    2,
    1,
    figsize=(8, 5),
    sharex=True,
    layout="constrained",
    height_ratios=[2, 1],
)
top.plot(hours, orders, "o-", color="#354a91")
top.axhline(capacity, ls="--", color="black", label="Capacity 45")
top.legend(frameon=False)
top.set_ylabel("Orders")
bottom.bar(hours, excess, color="#b54b00")
bottom.set(xlabel="Hour", ylabel="Excess")
fig.suptitle("The 12 to 15 shift faces 44 orders beyond assumed capacity")
plt.show()

# The lower panel is derived from the upper one, so it provides a calculation aid and no independent evidence. The figure supports a targeted staffing trial. It cannot establish lost revenue unless unserved customers and their purchases are recorded.
#
# **Check yourself.** How would you challenge the recommendation?
#
# **Reasoning.** Redraw both panels at capacities of 50 and 60. The excess totals become 30 and 12. A conclusion that survives a plausible range deserves more confidence.
# ## 25 · Size a raster for publication
#
# The café newsletter reserves a six-inch-wide space with a three-inch height. A second channel lets the chart use nine inches. Compare the pixel widths of both exports as you change the rendering resolution. Keep font sizes in physical points fixed while reasoning about samples.
#
# ### How to run the six experiments
#
# Start with the question and make a prediction on paper. In the reader, drag the slider to test it. For a keyboard alternative, focus the slider and press an arrow key. The Python version gives you the full calculation and the data behind the picture.
#
# Each block defines a small calculator called compare. The number in its name identifies the experiment. The input x stands for one proposed setting. The two expressions after return give the two results for that setting, in the same order as the table headings. Try calling the function with one number before reading the diagram.
#
# The supplied plotting code repeats this calculation over a list of settings. The range ends just before its upper bound. Zip gathers the first answers into one series and the second answers into another. The vertical dotted line marks the starting choice. Use the three printed rows to check the low, starting and high settings. The table below includes nearby points so you can spot a sudden change.
#
# **Predict first.** Set dots per inch to 120. Estimate six inches and nine inches before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_1(x):
    return 6 * x, 9 * x


settings = list(range(60, 301, 10))
results = [compare_1(v) for v in settings]
first_series, second_series = zip(*results)
for v in [60, 120, 300]:
    amount_a, amount_b = compare_1(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Six inches", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="Nine inches",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(120, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Dots per inch", title="Size a raster for publication")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Dots per inch | Six inches | Nine inches |
# |---:|---:|---:|
# | 60 | 360 | 540 |
# | 110 | 660 | 990 |
# | 120 | 720 | 1,080 |
# | 130 | 780 | 1,170 |
# | 180 | 1,080 | 1,620 |
# | 300 | 1,800 | 2,700 |
#
# Between settings 110 and 130, **six inches** changes by +120.000 and **nine inches** by +180.000.
#
# Doubling resolution doubles both pixel dimensions. A six-by-three-inch picture at 120 dpi has 720 by 360 samples. The same figure at 240 dpi has four times the number of image samples. Check the final display width before committing to a larger file.
#
# **Check yourself.** Will higher dpi make a six-point label easier to read in print?
#
# **Reasoning.** It can improve sharpness but cannot increase the physical character height. Enlarge the type or reduce content when labels are too small.
# ## 26 · Reconstruct cumulative counts
#
# The shift runs from nine until seventeen. Choose how many complete hours have elapsed and compare the running number of orders with the cumulative output a team could have supplied at 45 orders per hour. An hourly measure and a running quantity tell different stories.
#
# **Predict first.** Set completed hours to 4. Estimate orders received and potential service before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_2(x):
    return int(orders[:x].sum()), 45 * x


settings = list(range(0, 9, 1))
results = [compare_2(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 4, 8]:
    amount_a, amount_b = compare_2(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Orders received", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Potential service",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(4, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Completed hours", title="Reconstruct cumulative counts")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Completed hours | Orders received | Potential service |
# |---:|---:|---:|
# | 0 | 0 | 0 |
# | 3 | 62 | 135 |
# | 4 | 120 | 180 |
# | 5 | 192 | 225 |
# | 8 | 292 | 360 |
#
# Between settings 3 and 5, **orders received** changes by +130.000 and **potential service** by +90.000.
#
# By the end of the day cumulative capacity exceeds cumulative demand. That can coexist with a severe lunch queue. The calculation would transfer unused capacity from the morning to lunchtime even for tasks that cannot be done ahead. Label any carryover assumption explicitly.
#
# **Check yourself.** Why might the cumulative chart miss a lunchtime problem?
#
# **Reasoning.** Its large initial reserve of quiet hours masks later overload. Add a separate panel of interval-level demand and capacity.
# ## 27 · Select a staffing capacity
#
# A reference line can change the size and duration of an apparent service problem. Compare the sum of positive gaps across eight hours with the largest hourly shortfall. Consider each hour separately with no transfer of spare capacity or customers to neighbouring hours.
#
# **Predict first.** Set orders per hour to 45. Estimate total excess and peak excess before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_3(x):
    return int(np.maximum(orders - x, 0).sum()), max(
        0, int(orders.max()) - x
    )


settings = list(range(20, 81, 1))
results = [compare_3(v) for v in settings]
first_series, second_series = zip(*results)
for v in [20, 45, 80]:
    amount_a, amount_b = compare_3(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Total excess", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Peak excess",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(45, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Orders per hour", title="Select a staffing capacity")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Orders per hour | Total excess | Peak excess |
# |---:|---:|---:|
# | 20 | 142 | 52 |
# | 44 | 47 | 28 |
# | 45 | 44 | 27 |
# | 46 | 41 | 26 |
# | 50 | 30 | 22 |
# | 80 | 0 | 0 |
#
# Between settings 44 and 46, **total excess** changes by -6.000 and **peak excess** by -2.000.
#
# The first curve changes slope whenever the line crosses an observed count. Beyond 72 the team can meet every observed hour. At capacity 45 three gaps add to 44 while the peak gap is 27. A manager planning a single intervention should know which quantity is being targeted.
#
# **Check yourself.** Can the chart measure actual abandonment?
#
# **Reasoning.** Only if lost customers are recorded. Excess demand can be served late or handled by another station. Use an explicit outcome field before claiming missed purchases.
# ## 28 · Compare share with angle
#
# A designer proposes a pie chart for a menu board. Keep seven wraps and six cold brews fixed and change the number of chais. Follow the share of units for chai and wraps on a common percentage scale. Multiply any share by 3.6 to get the slice angle in degrees.
#
# **Predict first.** Set chai units to 15. Estimate chai share (%) and wrap share (%) before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_4(x):
    return 100 * x / (x + 13), 700 / (x + 13)


settings = list(range(0, 31, 1))
results = [compare_4(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 15, 30]:
    amount_a, amount_b = compare_4(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Chai share (%)", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Wrap share (%)",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(15, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Chai units", title="Compare share with angle")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Chai units | Chai share (%) | Wrap share (%) |
# |---:|---:|---:|
# | 0 | 0 | 53.8462 |
# | 14 | 51.8519 | 25.9259 |
# | 15 | 53.5714 | 25 |
# | 16 | 55.1724 | 24.1379 |
# | 30 | 69.7674 | 16.2791 |
#
# Between settings 14 and 16, **chai share (%)** changes by +3.321 and **wrap share (%)** by -1.788.
#
# When chai grows, the wrap share falls even though exactly seven wraps still sell. A percentage graphic makes this mechanical relationship look like a change in demand. Report the number of units beside the distribution if viewers may infer changes in volume.
#
# **Check yourself.** At what quantity does chai take exactly half the circle?
#
# **Reasoning.** Thirteen units equal the combined volume of the other products. The full circle then represents twenty-six items and the chai arc covers 180 degrees.
# ## 29 · Inspect how bins change the view
#
# A chart compares a new service period with an old one. Choose a dividing time and collect the observations either side of that boundary. Use a strict lower interval and an inclusive upper interval so the two categories account for every journey. Compare the heights of the first bars.
#
# **Predict first.** Set first bin stops at to 30. Estimate old below and new below before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_5(x):
    return int((old < x).sum()), int((times < x).sum())


settings = list(range(15, 66, 1))
results = [compare_5(v) for v in settings]
first_series, second_series = zip(*results)
for v in [15, 30, 65]:
    amount_a, amount_b = compare_5(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Old below", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="New below",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(30, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="First bin stops at", title="Inspect how bins change the view")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | First bin stops at | Old below | New below |
# |---:|---:|---:|
# | 15 | 0 | 0 |
# | 29 | 7 | 17 |
# | 30 | 8 | 17 |
# | 31 | 10 | 17 |
# | 40 | 19 | 17 |
# | 65 | 20 | 19 |
#
# Between settings 29 and 31, **old below** changes by +3.000 and **new below** by +0.000.
#
# A one-minute adjustment at a heavily repeated value can move several trips. With twenty observations, each trip moves the share by five points. A bin-count panel can be checked by summing the resulting bars and comparing the total with the sample count.
#
# **Check yourself.** Why is this different from on-time performance at the same cutoff?
#
# **Reasoning.** A journey ending exactly at the promise is normally on time. Here it belongs to the second bin. Label the boundary rule before interpreting a chart.
# ## 30 · Identify intervals beyond a waiting target
#
# The owner asks how many hours exceed a customer wait limit. Compare that count with the number of those hours that also exceed the assumed 45-order capacity. Vary the tolerated wait while holding the hourly observations fixed. Both series count whole intervals.
#
# **Predict first.** Set wait limit in minutes to 7. Estimate wait breaches and also overloaded before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_6(x):
    return int((wait > x).sum()), int(((wait > x) & (orders > 45)).sum())


settings = list(range(0, 16, 1))
results = [compare_6(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 7, 15]:
    amount_a, amount_b = compare_6(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Wait breaches", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Also overloaded",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(7, color="#a24a11", lw=1, ls=":")
ax.set(
    xlabel="Wait limit in minutes",
    title="Identify intervals beyond a waiting target",
)
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Wait limit in minutes | Wait breaches | Also overloaded |
# |---:|---:|---:|
# | 0 | 8 | 3 |
# | 6 | 3 | 3 |
# | 7 | 3 | 3 |
# | 8 | 2 | 2 |
# | 15 | 0 | 0 |
#
# Between settings 6 and 8, **wait breaches** changes by -1.000 and **also overloaded** by -1.000.
#
# The second count cannot exceed the first because it applies an additional condition. A gap means some long waits occur even with apparently sufficient capacity. Check product mix or equipment problems before expanding the whole shift. These data are hourly means, which can mask variation within each interval.
#
# **Check yourself.** Can the same graph tell us how many customers waited too long?
#
# **Reasoning.** No. Knowing the hourly mean and order count does not identify the distribution of individual waits. Obtain event-level observations.
# ## 31 · Independent assignment
#
# Staff estimate capacity is 50 orders per hour. Rebuild the two-panel report with that reference. Compare the operating shortfall with the original 45 and a stretch capacity of 60. Mark the hours still overloaded at 60.
#
# Include your code, a small evidence table and a two-sentence decision. State the assumption that would most change your answer.
#
# **Discussion.** Where does a capacity shortfall stop being a defensible measure of lost sales?
# ### Worked solution

# %%
for limit in [45, 50, 60]:
    over = np.maximum(orders - limit, 0)
    print(limit, over.sum(), hours[over > 0])
fig, axes = plt.subplots(
    2, 1, figsize=(7, 4), sharex=True, layout="constrained"
)
axes[0].plot(hours, orders, "o-")
axes[0].axhline(50, ls="--")
axes[0].set_ylabel("Orders")
axes[1].bar(
    hours,
    np.maximum(orders - 50, 0),
    color=np.where(orders > 60, "#b54b00", "#006b62"),
)
axes[1].set(
    xlabel="Hour", ylabel="Above 50", title="Orange marks demand above 60"
)
plt.show()

# At 45 the sum is 44, at 50 it falls to 30 and at 60 it is 12. Only the 13 to 14 interval exceeds 60. A chart that keeps the old reference after changing the scenario would invalidate the recommendation. Verify both the line and the lower bars.
# ### Method index
#
# |Name|First explained in|
# |---|---|
# |`all`|19 · Draw a comparison band|
# |`annotate`|06 · Annotate a decision|
# |`arange`|01 · Start with a comparison|
# |`argmax`|01 · Start with a comparison|
# |`argsort`|10 · Rank with horizontal bars|
# |`array`|01 · Start with a comparison|
# |`axhline`|04 · Line styles and reference series|
# |`axvline`|14 · Histograms and bins|
# |`axvspan`|07 · Show time windows and excess|
# |`bar`|11 · Group comparable measures|
# |`bar_label`|10 · Rank with horizontal bars|
# |`barh`|10 · Rank with horizontal bars|
# |`boxplot`|15 · Box plots and raw observations|
# |`corrcoef`|08 · Scatter plots and pairs|
# |`default_rng`|15 · Box plots and raw observations|
# |`dict`|24 · Build a management figure|
# |`diff`|17 · Logarithmic scales|
# |`enumerate`|15 · Box plots and raw observations|
# |`errorbar`|18 · Show uncertainty honestly|
# |`histogram`|14 · Histograms and bins|
# |`import`|01 · Start with a comparison|
# |`imshow`|16 · Build a heatmap|
# |`int`|06 · Annotate a decision|
# |`legend`|04 · Line styles and reference series|
# |`len`|02 · Figure, Axes and artists|
# |`list`|01 · Start with a comparison|
# |`max`|01 · Start with a comparison|
# |`min`|09 · Encode a third measurement|
# |`plot`|01 · Start with a comparison|
# |`print`|01 · Start with a comparison|
# |`quantile`|15 · Box plots and raw observations|
# |`range`|16 · Build a heatmap|
# |`savefig`|22 · Export and inspect|
# |`scatter`|08 · Scatter plots and pairs|
# |`set`|02 · Figure, Axes and artists|
# |`stack`|18 · Show uncertainty honestly|
# |`str`|16 · Build a heatmap|
# |`subplots`|02 · Figure, Axes and artists|
# |`sum`|01 · Start with a comparison|
# |`type`|02 · Figure, Axes and artists|
# |`where`|21 · Colour, contrast and accessibility|
# |`zip`|01 · Start with a comparison|
