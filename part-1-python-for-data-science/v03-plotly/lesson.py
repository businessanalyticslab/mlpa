# Python cell script · V03 · Interactive visualisation with Plotly
# https://businessanalyticslab.github.io/mlpa/guides/V03.html
from IPython.display import display
import plotly.io as pio
from pathlib import Path
from tempfile import NamedTemporaryFile
panels = []
def save_panel(chart):
    panels.append(pio.to_html(chart, full_html=False, include_plotlyjs=not panels))

# [Course](https://businessanalyticslab.github.io/mlpa/) · [Interactive guide](https://businessanalyticslab.github.io/mlpa/guides/V03.html) · [Run in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v03-plotly/lesson.ipynb) · [Practice](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v03-plotly/practice.ipynb)
# # V03 · Interactive visualisation with Plotly
#
# ### Which delivery needs a call?
#
# Three trips take 22, 39 and 53 minutes. Which trip ID belongs to the point above the forty-minute promise? Read its label or hover on the marker.

# %%
import pandas as pd
import plotly.express as px
sample = pd.DataFrame({'trip': ['T11', 'T12', 'T13'], 'km': [2, 6, 7], 'minutes': [22, 39, 53]})
fig = px.scatter(sample, x='km', y='minutes', text='trip', hover_name='trip')
fig.update_traces(textposition='bottom center', marker_size=12)
fig.add_hline(y=40, line_dash='dash')
save_panel(fig)

# T13 took 53 minutes and missed the promise by 13 minutes. Showing the identifier directly also makes the printed chart useful.
#
# **Check yourself.** Would a hover-only chart work in a printed report?
#
# **Reasoning.** No. Include the key label and a small evidence table in a static handout.
# ![What must stay visible in a screenshot? Essential — Show it on the chart. Detail — Reveal it on demand.](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/assets/diagrams/V03.png)
# ### The full case
#
# A supervisor wants to filter a route report in a browser, inspect individual trips and send the result to a colleague. How can you keep every displayed state tied to a verified number?
#
# ### Before you begin
#
# Use P05 and V01 first. In the browser, move over marks for details. In a notebook run the plotting cells. The Python script collects charts into an HTML report.
#
# Use the interactive guide to read, search and try the experiments without an account. For editable code, open the lesson in Colab, save a copy and run the first cell with Shift + Enter. The output belongs to the code directly above it. A saved result can remain visible after you disconnect. Run from the beginning whenever you reopen the notebook so that the names in memory match the examples.
#
# In Spyder, open the lesson script, place the cursor in the first block and use Run cell. Work down the file. Compare the console or Plots pane with the illustrated guide. For a local installation use the [course requirements](https://github.com/businessanalyticslab/mlpa/blob/main/requirements.txt). If a module cannot be found, check which Python interpreter your editor uses.
#
# ### Study plan
#
# | Session | Sections | Focus |
# |---|---|---|
# |1|01–06|Figure anatomy|
# |2|07–12|Inspect the data|
# |3|13–18|Build controls|
# |4|19–24|Publish and audit|
#
# Finish each session by explaining one output to a classmate without showing the code. After the four sessions, use sections 25–30 to test assumptions and the final assignment to make your own recommendation. In a short class, complete one session and one experiment, then use the worked answers for revision.
# ### How to study this chapter
#
# Run the notebook from the top. The visual guide lets you explore the same examples without running Python. Sections 25–31 are optional. You can go straight to the assignment after the main case.
#
# [Practice in Colab](https://colab.research.google.com/github/businessanalyticslab/mlpa/blob/main/part-1-python-for-data-science/v03-plotly/practice.ipynb) · [Python script](https://raw.githubusercontent.com/businessanalyticslab/mlpa/main/part-1-python-for-data-science/v03-plotly/lesson.py)
# ## 01 · Plan the interaction
#
# A dispatch supervisor wants to find delayed journeys without reading six hundred rows. Decide which questions should stay visible and which details can appear on demand. A good initial view shows the comparison, hover reveals one record, and a control lets the user request another view. Preserve a numerical summary for people reading a static copy.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(27)
n = 600
km = rng.uniform(1, 12, n).round(1)
rain = rng.binomial(1, 0.22, n)
zone = rng.choice(["Central", "Outer"], n)
later = np.arange(n) >= 450
minutes = np.round(
    9
    + 3 * km
    + 6 * rain
    + rng.normal(0, 3, n)
    + later * (zone == "Outer") * 11,
    1,
)
df = pd.DataFrame(
    dict(
        km=km,
        rain=rain,
        zone=zone,
        minutes=minutes,
        support=(minutes > 40).astype(int),
        batch=np.where(later, "New", "Old"),
    )
)
print(df.head().to_string(index=False))

# ### Read the code
#
# **`import`**  An import makes another module available in the running process. An alias such as np is just a shorter local name. Run the import cell after every restart. If the module is missing, install the package in the environment used by this notebook.
#
# **`default_rng`**  This constructs a generator with its own internal state. A seed allows the sequence to be recreated. Keep the same input draws across competing policies when you want the observed difference to reflect the policies alone.
#
# **`binomial`**  One draw is a count of successes in a fixed number of trials at a specified probability. A size argument repeats that experiment. Verify the simulated mean against the product of trial count and probability before exploring extremes.
#
# **`choice`**  Random draws come from a sequence or an integer range. A size tuple specifies the output shape. Replacement permits repeated positions, an essential feature in ordinary bootstrap resampling.
#
# **`arange`**  Specify start, excluded stop and step in that order. With noninteger increments the representation of the end can be surprising. Choose linspace when the exact number of samples is the main requirement.
#
# **`DataFrame`**  A dictionary of same-length columns builds one row per position. Check that values in corresponding positions actually describe the same event. A Series inside the dictionary can align by its own index, which is useful when keys are reliable.
#
# **`dict`**  Constructing a mapping from pairs keeps one value per key. A repeated key receives the later value. Preserve a list of events if earlier submissions have an independent audit purpose.
#
# **`astype`**  This conversion asks for a representation, not a cleaning strategy. A narrow integer type may discard fractional detail or overflow. Test both the range before conversion and a small round trip afterwards.
#
# **`where`**  With a condition and two alternatives, the result uses the first alternative at true positions and the second elsewhere. Both argument expressions can be evaluated before selection. Use a guarded numerical operation when an invalid division is possible.
#
# **`print`**  A print call displays each argument from left to right. A comma separates arguments in the call. Python normally puts a space between displayed values and a newline after the last one. To reuse a calculation, give its value a name before printing it.

# %%
import plotly.express as px
import plotly.graph_objects as go

df["weather"] = df.rain.map({0: "Dry", 1: "Rain"})
df["trip"] = np.arange(1, len(df) + 1)
print(df.groupby("zone").minutes.agg(["size", "mean"]))

# ### Read the code
#
# **`map`**  A dictionary mapping replaces each known input with its associated output and typically yields a missing value for an absent key. List the unmapped source values before using the result as a grouping variable.
#
# **`len`**  Length counts the outermost entries. For text it counts characters, for a list it counts items, for a DataFrame it counts rows and for a dictionary it counts distinct keys. Decide which unit of observation the result represents.
#
# **`groupby`**  Grouping defines which records belong together. A reduction returns one result per group, a transformation keeps the original grain, and a filter keeps or removes entire groups. Check whether missing grouping keys should be retained.
#
# **`agg`**  Supply a list of calculations for a compact statistical report or named pairs to specify fields separately. The function associated with a field must suit its unit. A date can have a minimum but cannot meaningfully be added across customers.

# %%
fig = px.scatter(df, x='km', y='minutes', title='Each dot is a journey')
save_panel(fig)

# ### Read the code
#
# **`scatter`**  Each mark represents a paired observation when the two coordinate arrays refer to the same rows. Opacity can reveal overlap, but a darker patch cannot recover an exact count. Use a supporting summary for counts.
# Hover on a long journey to read its coordinates. Drag a rectangle to zoom, then double-click the plot area to restore the initial view. In the browser reader the chart is interactive. A saved image cannot expose a hidden detail, so important findings also appear in the text.
#
# **Check yourself.** What would be a poor use of hover?
#
# **Reasoning.** Hiding the unit, population or main decision entirely inside tooltips. A reader should understand the question before touching the graph.
# ## 02 · Inspect a figure
#
# Plotly Express converts a table and mapping instructions into a figure. The figure contains traces describing observations and a layout describing presentation. A trace represents a collection of marks with shared behaviour. Frames can describe alternative states for animation. Inspect these objects before changing them.

# %%
print(type(fig).__name__, len(fig.data), len(fig.frames))

# ### Read the code
#
# **`type`**  Read a type as a contract for operations. Two objects can print nearly identically while behaving differently under addition or multiplication. Check the actual type of a surprising result before rewriting the surrounding formula.

# %%
print(fig.data[0].type, list(fig.data[0].x[:4]), fig.layout.title.text)

# ### Read the code
#
# **`list`**  Converting an iterator into a list consumes it and saves the resulting elements. This is handy when inspecting a small sequence twice. It may allocate substantial memory when the source is large.

# %%
print(sorted(fig.to_plotly_json().keys()))

# ### Read the code
#
# **`sorted`**  The result is a fresh list. A key function extracts the comparison value from each record. Sorting is stable, so equal comparison keys preserve the relative input order. Check whether that input order itself carries meaning.
# The first figure has one scatter trace and no animation frames. Each distance and duration belongs to one position inside that trace. Layout changes can alter a title without touching the underlying measurements. Trace updates can change marker opacity while leaving the axes intact.
#
# **Check yourself.** Why check trace count before adding a dropdown?
#
# **Reasoning.** A visibility list needs one entry per trace. Mapping a new category to colour can split one collection into several and invalidate the original control.
# ## 03 · Give the user a legend
#
# Map weather to colour and symbol. A discrete category creates separate traces. The legend can now hide a group by clicking its label or isolate it by double-clicking. A fixed mapping keeps Dry and Rain consistent across panels even when one group disappears.

# %%
colors = {"Dry": "#006b62", "Rain": "#b54b00"}
labels = {
    "km": "Distance (km)",
    "minutes": "Delivery time (min)",
    "weather": "Weather",
}
print(df.weather.value_counts())

# ### Read the code
#
# **`value_counts`**  A frequency table counts observed occurrences, normally in descending frequency order. Pass dropna=False to expose missing entries. With normalize=True the denominator depends on which records survived the selection.

# %%
weather = px.scatter(
    df,
    x="km",
    y="minutes",
    color="weather",
    symbol="weather",
    labels=labels,
    color_discrete_map=colors,
    opacity=0.62,
)
print([(t.name, len(t.x)) for t in weather.data])


# %%
weather.update_layout(title='Select weather in the legend')
save_panel(weather)

# ### Read the code
#
# **`update_layout`**  Layout controls titles, axes, margins, legends and interactive menus. Updating a layout does not recalculate the original data. A heading that describes a selected subset needs to change together with the user’s selection.
# The two traces contain 486 dry and 114 rainy journeys. Hiding one trace changes the visible evidence but does not filter the original DataFrame. Any summary beside the chart must say whether it describes the full data or the selected subset.
#
# **Check yourself.** How could a static screenshot become misleading?
#
# **Reasoning.** A hidden trace can leave the reader thinking all journeys were dry. Include the active filter and denominator in a shared caption.
# ## 04 · Design useful hover text
#
# Coordinates alone rarely identify the case a supervisor needs. Give each simulated journey an ID. A hover label should reveal the decision-relevant context without exposing unrelated information. Data sent to the browser is accessible even when a particular field is invisible in the chart.

# %%
print(
    df.nlargest(3, "minutes")[["trip", "zone", "weather", "km", "minutes"]]
)


# %%
detail = px.scatter(
    df,
    x="km",
    y="minutes",
    color="weather",
    color_discrete_map=colors,
    hover_name="trip",
    hover_data={
        "zone": True,
        "batch": True,
        "km": ":.1f",
        "minutes": ":.1f",
    },
    labels=labels,
)
print(detail.data[0].hovertemplate)


# %%
detail.update_layout(title='Identify a long trip, then check its zone and period')
save_panel(detail)

# The template controls which fields are shown and how they are formatted. One decimal place matches the simulated measurements. A row number created for teaching should not be mistaken for a permanent operational identifier when an extract is reordered.
#
# **Check yourself.** Would hiding a confidential column from the legend protect it?
#
# **Reasoning.** Remove confidential fields before constructing a public figure. Only pass the fields needed for the public analysis.
# ## 05 · Build a custom tooltip
#
# Graph objects provide lower-level control over trace arrays. customdata carries additional row-aligned fields. Inside a template the first extra column is numbered zero. A wrong column order can produce an attractive but incorrect tooltip, so verify the first point manually.

# %%
recent = df[df.batch == "New"].copy()
extra = recent[["trip", "zone"]].to_numpy()
print(extra[0], recent.iloc[0].minutes)

# ### Read the code
#
# **`copy`**  Create a separate object before trying a destructive change. The exact sharing rules depend on the object. In particular a copied Python list can still point to the same mutable inner objects. Test independence at the level you plan to edit.

# %%
trace = go.Scatter(
    x=recent.km,
    y=recent.minutes,
    customdata=extra,
    mode="markers",
    hovertemplate="Trip %{customdata[0]} · %{customdata[1]}<br>%{x:.1f} km · %{y:.1f} min<extra></extra>",
)
print(trace.mode)


# %%
custom = go.Figure(trace)
custom.update_layout(title='Recent journeys', xaxis_title='Distance (km)', yaxis_title='Minutes')
save_panel(custom)

# ### Read the code
#
# **`Figure`**  A graph-object figure stores data traces and layout separately. Use the resulting Python object to inspect arrays and control state before handing it to a browser. A new figure starts without the earlier chart’s custom controls.
# The empty extra block removes the secondary trace-name box. It does not remove the trace itself. Because the arrays were taken from the same filtered table, each tooltip refers to the correct journey. Retain that pairing through sorting and sampling.
#
# **Check yourself.** Why would separately sorting the distance array be dangerous?
#
# **Reasoning.** The first coordinate could then describe a different trip from the duration and tooltip. Sort rows before extracting any arrays.
# ## 06 · Add a promise line
#
# A buyer is promised delivery within forty minutes. A horizontal reference line turns a scatter plot into an operational comparison. Make the boundary visible and compute the number strictly beyond it from the same population. A reference line alone cannot distinguish coincident points.

# %%
recent["late"] = recent.minutes.gt(40)
print(recent.late.value_counts())


# %%
print(recent.groupby("zone").late.agg(["sum", "size", "mean"]))


# %%
custom.add_hline(y=40, line_dash='dash', line_color='#b54b00', annotation_text='40-minute promise')
custom.update_traces(marker={'size': 7, 'opacity': 0.64})
save_panel(custom)

# ### Read the code
#
# **`add_hline`**  A horizontal layout shape marks a measured value. It usually stays visible when data traces are hidden. In a multi-panel report specify which rows and columns the threshold belongs to and check the units on each.
#
# **`update_traces`**  Trace updates change marks already present in the figure. Without a selector they can affect several series. Review line, marker and hover settings separately when the report combines different types of trace.
# The reference remains at forty as you zoom. Points directly on the line meet the stated deadline. Confirm that the denominator is the recent period before comparing to an earlier summary. Rerunning add_hline on the same object can add another shape.
#
# **Check yourself.** How would you show a target band?
#
# **Reasoning.** Use an annotated horizontal rectangle with stated lower and upper values. Explain whether it represents an operating range, a tolerance or a statistical interval.
# ## 07 · Distinguish labels from numbers
#
# A numeric flag often belongs in a categorical legend. A measured duration belongs on an ordered scale. Assign distance to the x axis, time to y and signed lateness to colour. Use a diverging midpoint at the promise. Understand which encodings add information and which intentionally reinforce it.

# %%
recent["gap"] = recent.minutes - 40
print(recent.gap.agg(["min", "max"]))


# %%
print(recent.gap.gt(0).sum(), recent.late.sum())

# ### Read the code
#
# **`sum`**  Adding a collection is meaningful when its entries share a unit and refer to nonoverlapping contributions. For a table or array specify the direction if there is any ambiguity. For incomplete data inspect the missing-value policy.

# %%
shade = px.scatter(recent, x='km', y='minutes', color='gap', color_continuous_scale='RdBu_r', range_color=[-35, 35], labels={**labels, 'gap': 'Minutes beyond 40'})
shade.add_hline(y=40)
save_panel(shade)

# Positive and negative values have different colours around zero. Because gap is calculated from minutes, the colour repeats the vertical position relative to the promise. This redundancy can focus attention but supplies no new predictor.
#
# **Check yourself.** Why choose symmetric limits?
#
# **Reasoning.** A five-minute early and five-minute late trip should have similar visual emphasis on opposite sides. A skewed automatic range can make unequal gaps look equally severe.
# ## 08 · Summarise before drawing bars
#
# A bar chart should show a deliberate aggregation. Plotly Express can draw one mark for each source record. If several rows share a category, an accidental stack may look like a calculated total. Prepare the comparison table explicitly, then inspect every group count.

# %%
df["late"] = df.minutes.gt(40)
rates = df.groupby(["zone", "batch"], as_index=False).agg(
    trips=("trip", "size"), late=("late", "sum")
)
print(rates)


# %%
rates["pct"] = 100 * rates.late / rates.trips
print(rates.round(1))


# %%
bars = px.bar(rates, x='zone', y='pct', color='batch', barmode='group', text_auto='.1f', hover_data=['late', 'trips'], range_y=[0, 100], category_orders={'batch': ['Old', 'New']}, labels={'pct': 'Late (%)'})
save_panel(bars)

# ### Read the code
#
# **`bar`**  Vertical bars compare lengths from a baseline. When using several series give each a consistent offset or grouping rule. Before stacking, verify that components share units and can legitimately be added.
# Each bar has one row behind it. The recent outer group contains 84 trips and about 63% missed the promise. The old outer group contains 220 trips. Do not add percentages from these groups to produce an overall rate.
#
# **Check yourself.** How do you recover an overall late percentage?
#
# **Reasoning.** Sum the late counts and divide by the combined trip count. Check against the Boolean mean on the source file.
# ## 09 · Order points before connecting them
#
# A line joins observations in their supplied order. A route log with trips arranged by ID can zigzag across distance. Calculate a meaningful summary by distance band, include group size for inspection and sort within each period before connecting neighbouring levels.

# %%
df["band"] = df.km.round().astype(int)
line_data = df.groupby(["batch", "band"], as_index=False).agg(
    avg=("minutes", "mean"), n=("trip", "size")
)
print(line_data.head())


# %%
line_data = line_data.sort_values(["batch", "band"])
print(line_data.groupby("batch").n.sum())

# ### Read the code
#
# **`sort_values`**  Supply the ordering columns in priority order, with a direction for each. Choose a deterministic tie-breaker when selecting a top group. Retain original identifiers while rearranging rows for display.

# %%
save_panel(px.line(line_data, x='band', y='avg', color='batch', markers=True, hover_data=['n'], labels={'band': 'Rounded distance (km)', 'avg': 'Mean delivery time (min)'}))

# Markers are average times in rounded distance groups. A line is a visual guide between group summaries. The number of observations varies by position. A single sparse group may create a misleading bend. Check n before interpreting it.
#
# **Check yourself.** What if a middle band is absent?
#
# **Reasoning.** Reindex to include all expected bands and use a missing value for the absent group. Otherwise a segment may bridge a gap without indicating that no trips were observed.
# ## 10 · Interactive distributions
#
# A histogram answers how journeys fill intervals. When comparing a long period with a short one, a count plot will naturally be dominated by the longer period. Normalise within period and give the reader a legend to isolate either distribution. Choose a consistent bin width.

# %%
print(df.groupby("batch").minutes.describe().round(1))

# ### Read the code
#
# **`describe`**  A numerical summary includes a count, location, spread and quantiles. Check which fields were included automatically and remove identifiers from substantive interpretation. Text and categorical summaries have different output fields.

# %%
hist = px.histogram(
    df,
    x="minutes",
    color="batch",
    histnorm="percent",
    barmode="overlay",
    opacity=0.55,
    labels=labels,
)
hist.update_traces(xbins={"start": 0, "end": 70, "size": 5}, autobinx=False)
print(hist.data[0].xbins.size)

# ### Read the code
#
# **`histogram`**  The numerical histogram returns counts and bin boundaries. There is one more boundary than count. Check that all observations lie inside the chosen range before using the returned total as the denominator.

# %%
hist.add_vline(x=40, line_dash='dash')
save_panel(hist)

# The plotted values are percentages within traces. Overlay creates blended colours where bars coincide. Toggle the legend to inspect the periods separately. The exact number late comes from the raw comparison, particularly when a bin starts at forty.
#
# **Check yourself.** When would raw counts be preferable?
#
# **Reasoning.** Planning the total number of support calls requires the absolute workload and the period length. Normalised shapes alone cannot supply that.
# ## 11 · Reveal points inside a box
#
# Summary graphics can conceal sample size. Set points to all to show individual cases alongside the distribution. This gives a reviewer access to extremes without having to search another table. Check that names shown on hover are suitable for the audience.

# %%
print(recent.groupby("zone").minutes.quantile([0.25, 0.5, 0.75]).unstack())

# ### Read the code
#
# **`quantile`**  The probability argument is a fraction between zero and one. With linear interpolation the result can lie between observations. Keep the chosen interpolation method consistent across groups and report how many measurements support the estimate.

# %%
print(recent.loc[recent.minutes.idxmax(), ["trip", "minutes", "zone"]])


# %%
save_panel(px.box(recent, x='zone', y='minutes', color='zone', points='all', hover_name='trip', labels=labels, title='The latest 150 journeys'))

# The centre and spread summarise each zone. Individual markers show the number and location of unusually long journeys. A marker beyond a whisker can represent a genuine delivery failure. Its position justifies investigation and provides no automatic reason for exclusion.
#
# **Check yourself.** Which comparison is missing from the plot?
#
# **Reasoning.** Distance varies between trips. Add a distance view or compare matched distance ranges before attributing the full difference to the zone.
# ## 12 · Create comparable panels
#
# A facet divides the same graphic by categories. Keep a common range and one weather mapping across panels. The reader can visually compare recent and old journeys in each zone without remembering what a chart looked like before a dropdown changed.

# %%
print(pd.crosstab(df.zone, df.batch))

# ### Read the code
#
# **`crosstab`**  With two categorical inputs the default cells contain counts. Normalising across rows changes each row into a conditional distribution. Confirm which axis supplies the population before interpreting a percentage.

# %%
facets = px.scatter(
    df,
    x="km",
    y="minutes",
    facet_col="zone",
    facet_row="batch",
    color="weather",
    color_discrete_map=colors,
    opacity=0.6,
    labels=labels,
    height=560,
)
print(len(facets.data))


# %%
facets.add_hline(y=40, line_dash='dot', line_color='#555')
save_panel(facets)

# Two zones, two periods and two weather categories produce eight traces in four panels. Selecting a weather legend entry can update its corresponding traces across the grid. Shared coordinate scales are essential for comparing vertical shifts.
#
# **Check yourself.** Why might a grid outperform a menu?
#
# **Reasoning.** Simultaneous comparison reduces reliance on memory. Use a menu for detailed examination after a grid has established the overall pattern.
# ## 13 · Make a heatmap with counts
#
# Two zones and two periods give four rates. A heatmap becomes more useful as we add weather conditions. Set a common scale from zero to one hundred and keep column order meaningful. Attach counts in the same grid positions so each percentage has a denominator.

# %%
summary = df.groupby(["zone", "batch", "weather"]).late.agg(["mean", "size"])
print(summary.round(3))


# %%
matrix = (100 * summary["mean"]).unstack("weather")
count = summary["size"].unstack("weather")
print(matrix.round(1))


# %%
heat = go.Figure(go.Heatmap(z=matrix.to_numpy(), x=matrix.columns.tolist(), y=[' · '.join(t) for t in matrix.index], customdata=count.to_numpy(), zmin=0, zmax=100, colorscale='Blues', texttemplate='%{z:.1f}%', hovertemplate='%{y} · %{x}<br>%{z:.1f}% late among %{customdata} trips<extra></extra>'))
heat.update_layout(title='Late share within each group')
save_panel(heat)

# Each cell represents one group in the original table. Compare the darkest cell with its denominator before interpreting it. The single-colour progression communicates magnitude. The tooltip supplies both the group and its size.
#
# **Check yourself.** What if one matrix was sorted independently?
#
# **Reasoning.** Counts could be attached to the wrong rates. Align rows and columns explicitly and test that both index objects match.
# ## 14 · Use graph objects for layers
#
# Express handles familiar combinations quickly. Graph objects make each layer explicit. Build one marker trace for recent journeys and one line trace for a simple dispatch assumption of ten minutes plus three per kilometre. Both must use the same coordinate system.

# %%
route = np.array([1, 12])
reference = 10 + 3 * route
print(reference)

# ### Read the code
#
# **`array`**  A regular numeric array stores a common element type and shape. Mixed input can promote integers to floating point or even text. Inspect shape and dtype at the boundary where records become measurements.

# %%
layered = go.Figure()
layered.add_trace(
    go.Scatter(
        x=recent.km,
        y=recent.minutes,
        mode="markers",
        name="Observed",
        opacity=0.55,
    )
)
print(len(layered.data))

# ### Read the code
#
# **`add_trace`**  A new series receives a position in the figure data list. Controls that address traces by position depend on this order. Recheck the length and mapping of each visibility mask after adding a reference.

# %%
layered.add_trace(go.Scatter(x=route, y=reference, mode='lines', name='Dispatch assumption'))
layered.update_layout(xaxis_title='Distance (km)', yaxis_title='Minutes')
save_panel(layered)

# Two endpoints specify a straight line for this deterministic formula. Points above the line indicate underprediction. A line on a figure can be a business rule or an estimate from data. Label which one it is and explain how the parameters were chosen.
#
# **Check yourself.** What happens if the line uses miles and the points kilometres?
#
# **Reasoning.** The comparison becomes invalid. Convert before plotting and keep the unit in the axis title.
# ## 15 · Show a second diagnostic
#
# A residual is actual duration minus the baseline estimate. A residual plot moves the reference line to zero, making systematic underprediction easier to recognise. Use linked horizontal axes so a zoom covers the same distance range in both panels.

# %%
from plotly.subplots import make_subplots

recent["error"] = recent.minutes - (10 + 3 * recent.km)
print(recent.groupby("zone").error.mean())

# ### Read the code
#
# **`mean`**  The arithmetic mean divides the sum by the number of included observations. Keep an eye on which axis or group is being reduced. Missing-value conventions differ between array and table methods. Report the contributing count.

# %%
duo = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Observed and reference", "Actual minus reference"],
)
duo.add_trace(layered.data[0], row=1, col=1)
duo.add_trace(layered.data[1], row=1, col=1)
print(len(duo.data))

# ### Read the code
#
# **`make_subplots`**  Declare the rows and columns before placing traces. Plotly uses positions beginning at one for row and column arguments. Shared axes can coordinate zoom while keeping different measured quantities on separate scales.

# %%
duo.add_trace(go.Scatter(x=recent.km, y=recent.error, mode='markers', name='Error'), row=2, col=1)
duo.add_hline(y=0, row=2, col=1)
duo.update_layout(height=560)
duo.update_xaxes(title_text='Distance (km)', row=2, col=1)
duo.update_yaxes(title_text='Minutes')
save_panel(duo)

# The same trip can be described by its height in the first panel and the vertical gap from the reference in the second. A large positive residual means the customer waited longer than this rule suggested. The reference was specified before looking at the points.
#
# **Check yourself.** Where is the analysis weakest?
#
# **Reasoning.** A simple line excludes weather and route conditions. Compare groups before deciding whether a new intercept or a separate zone model is appropriate.
# ## 16 · Make a dropdown with explicit states
#
# A dropdown can replace several independent figures when the user wants to inspect one group at a time. Build a known trace order. Each button supplies a Boolean list telling Plotly which traces should remain visible. Keep axes fixed so selecting a group never rescales the evidence silently.

# %%
zones = ["Central", "Outer"]
picker = go.Figure()
for zone in zones:
    group = recent[recent.zone == zone]
    picker.add_trace(
        go.Scatter(x=group.km, y=group.minutes, name=zone, mode="markers")
    )
print([(t.name, len(t.x)) for t in picker.data])


# %%
states = {
    "Both": [True, True],
    "Central": [True, False],
    "Outer": [False, True],
}
buttons = [
    dict(
        label=k,
        method="update",
        args=[{"visible": v}, {"title.text": "Recent trips · " + k}],
    )
    for k, v in states.items()
]
print(states)

# ### Read the code
#
# **`items`**  Each dictionary entry is exposed as a key and value pair. A loop can unpack the two parts directly. The view reflects subsequent changes to the mapping. Save a snapshot before modifying the collection during inspection.

# %%
picker.update_layout(title='Recent trips · Both', updatemenus=[dict(buttons=buttons, x=1, y=1.2)], xaxis={'range': [0, 13], 'title': 'km'}, yaxis={'range': [0, 70], 'title': 'Minutes'})
save_panel(picker)

# Selecting Outer should leave only the second trace. Check the group name and the 84 underlying points. The update method changes both the visible data and the heading. The DataFrame remains unchanged, so related summaries need their own coordinated update.
#
# **Check yourself.** What if you add a baseline trace to all views?
#
# **Reasoning.** Append True to every visibility list and verify the new trace order. Otherwise a useful reference can disappear when the group changes.
# ## 17 · Build a threshold slider
#
# The service manager is considering three possible promises. Precompute a rate for each deadline, one trace per alternative. A slider selects a state with a labelled threshold. This design works on a static website because all calculations are already inside the figure.

# %%
limits = [30, 40, 50]
sensitivity = pd.DataFrame(
    {
        v: 100 * recent.minutes.gt(v).groupby(recent.zone).mean()
        for v in limits
    }
)
print(sensitivity.round(1))


# %%
slider = go.Figure()
for j, v in enumerate(limits):
    slider.add_bar(
        x=zones, y=sensitivity.loc[zones, v], name=str(v), visible=j == 1
    )
print([t.visible for t in slider.data])

# ### Read the code
#
# **`enumerate`**  This iterator supplies a counter and an item on each pass. A chosen starting number affects the displayed counter, leaving the underlying sequence positions unchanged. Use it to attach line numbers to an exception report.
#
# **`str`**  The string constructor produces text representing a value. This is useful for a label or an ID. A numeric-looking string still follows text operations. Convert it back to a number only after checking the expected format.

# %%
steps = [dict(label=str(v), method='update', args=[{'visible': [i == j for i in range(3)]}]) for j, v in enumerate(limits)]
slider.update_layout(sliders=[dict(active=1, steps=steps, currentvalue={'prefix': 'Minutes allowed · '})], yaxis={'range': [0, 100], 'title': 'Late (%)'}, title='Change the service promise')
save_panel(slider)

# ### Read the code
#
# **`range`**  A range represents integer values from the included start to the excluded stop in increments of the given step. It can represent a large test population without storing a separate list of all those values.
# As the promise becomes more generous the late percentage cannot increase when the same journeys are included. Examine the 30 and 50 settings. A lower breach rate after changing the definition is different from an improvement in delivery operations.
#
# **Check yourself.** How would you audit the slider?
#
# **Reasoning.** Check each trace against the table and verify that the visible starting trace matches the selected label. A mismatch would show a correct rate under an incorrect deadline.
# ## 18 · Navigate a three-dimensional view
#
# A 3D scatter plot needs three meaningful coordinates. Generate a separate simulated store survey with recency in days, invoice frequency and annual spending. Rotate the scene to inspect overlap. Zoom should reveal details without changing the numerical values. Keep a two-dimensional alternative for readers who cannot manipulate the scene.

# %%
r = np.random.default_rng(17)
shops = pd.DataFrame(
    {"days": r.integers(1, 181, 120), "orders": r.poisson(6, 120) + 1}
)
shops["spend"] = (shops.orders * r.uniform(100, 850, 120)).round()
shops["id"] = np.arange(1, 121)
print(shops.head())


# %%
print(shops[["days", "orders", "spend"]].describe().round(1))


# %%
space = px.scatter_3d(shops, x='days', y='orders', z='spend', color='spend', hover_name='id', labels={'days': 'Days since order', 'orders': 'Invoices', 'spend': 'Spend (INR)'}, height=530)
space.update_traces(marker_size=4)
save_panel(space)

# ### Read the code
#
# **`scatter_3d`**  A scene uses a camera to project three numerical axes onto the screen. Rotation changes apparent separation. Compare multiple views and a flat projection, and calculate actual distances before inferring cluster membership.
# A point farther up the spending axis may reflect larger baskets, more visits or both. Screen distance changes when the camera rotates. It is unsafe to declare a customer segment from one viewing angle. This dataset contains no assigned group labels.
#
# **Check yourself.** Why might one axis visually dominate?
#
# **Reasoning.** Days, counts and rupees have different ranges. A display can rescale axes for viewing while a clustering algorithm still needs an explicit choice of feature scaling.
# ## 19 · Offer a flat alternative
#
# Two projections can preserve the measurements most relevant for a decision while removing occlusion. Compute spending per invoice to distinguish many small baskets from a few large ones. Every customer has at least one invoice in this simulated table.

# %%
shops["basket"] = shops.spend / shops.orders
print(shops.nlargest(3, "spend")[["orders", "spend", "basket"]])


# %%
print(shops.basket.agg(["min", "median", "max"]))


# %%
save_panel(px.scatter(shops, x='days', y='basket', size='orders', color='spend', hover_name='id', size_max=28, labels={'days': 'Days since order', 'basket': 'INR per invoice', 'orders': 'Invoices', 'spend': 'Total INR'}))

# The new y coordinate measures a different quantity from total spend. A large marker represents many visits. Some large markers can still sit low on basket value. Provide exact amounts in hover and use a table to compare close values.
#
# **Check yourself.** How would you handle a zero-order customer?
#
# **Reasoning.** Define an eligible population and keep zero-order prospects in a separate group. Dividing by zero cannot yield a meaningful average basket.
# ## 20 · Compare changes with animation
#
# A frame is a set of marks for one state. Use the same entity identifier across frames only when the units really correspond. Here the two zones persist across periods, although the individual journeys change. Fix the axis range so a rise can be interpreted visually.

# %%
print(rates.pivot(index="zone", columns="batch", values="pct").round(1))

# ### Read the code
#
# **`pivot`**  The chosen index and column keys must identify at most one value in each cell. Inspect duplicates before reshaping. Use pivot_table when an explicit calculation is required for several records sharing an intersection.

# %%
movie = px.bar(
    rates,
    x="zone",
    y="pct",
    animation_frame="batch",
    animation_group="zone",
    range_y=[0, 100],
    category_orders={"batch": ["Old", "New"]},
    hover_data=["trips"],
    labels={"pct": "Late (%)"},
)
print([f.name for f in movie.frames])


# %%
movie.update_layout(title='Compare periods with Play or the slider')
save_panel(movie)

# Use the slider to pause at each period. Two frames provide a before-and-after comparison. An animated transition does not supply evidence about the path between them. A side-by-side bar chart makes close comparisons easier to verify.
#
# **Check yourself.** Could we animate each trip as though it persisted?
#
# **Reasoning.** The periods contain different deliveries. Pairing them by arbitrary position would imply a trajectory that no customer experienced.
# ## 21 · Save an interactive file
#
# An interactive HTML document contains a figure description and browser code. A standalone file embeds the plotting library so it can load with no internet connection. A page sharing one library across many figures can be smaller. Measure outputs before choosing how to distribute them.

# %%
fragment = picker.to_html(full_html=False, include_plotlyjs=False)
print("Plotly.newPlot" in fragment)

# ### Read the code
#
# **`to_html`**  The output may contain a complete standalone document or a fragment for a larger report. A fragment without the JavaScript library needs the host page to supply it. Test exports offline if portability matters.

# %%
standalone = picker.to_html(full_html=True, include_plotlyjs=True)
print(len(standalone) > len(fragment))


# %%
print("Outer" in standalone, "Central" in standalone)

# The fragment needs a host page that loads the library. The larger document includes the runtime. To save your own copy use picker.write_html("zones.html", include_plotlyjs=True) with a fresh file name. Inspect the exported file in a separate browser.
#
# **Check yourself.** Will a saved file rerun a pandas query after the source CSV changes?
#
# **Reasoning.** It contains the values supplied when it was generated. Rebuild the figure to incorporate a new dataset and label the reporting period.
# ## 22 · Check the published comparison
#
# Test the starting view, every interaction and the numerical claims. A correct chart can still mislead if selected categories lack labels or colours swap between states. Use a small set of assertions so revised reports fail visibly when key assumptions change.

# %%
assert rates.trips.sum() == len(df)
print(rates.late.sum(), df.late.sum())

# ### Read the code
#
# **`assert`**  An assertion states a condition that should hold if the calculation is correct. A false condition stops the example and points to the failed assumption. Test a known answer independently of the formula and retain explicit checks for invalid user input.

# %%
assert all(len(v) == len(picker.data) for v in states.values())
print([t.name for t in picker.data])

# ### Read the code
#
# **`all`**  A universal check requires every supplied condition to succeed. An empty collection passes this test because no failing example exists. If a nonempty sample is required, test its size separately before reporting success.

# %%
assert (sensitivity.diff(axis=1).iloc[:, 1:] <= 0).all().all()
print("Rates decline or stay constant as minutes increase")

# ### Read the code
#
# **`diff`**  A first difference compares adjacent values in their current order. A sequence of differences therefore depends on sorting. A pandas result keeps the initial position with a missing value, while a NumPy difference normally shortens that axis.
# The first check reconciles the total population. The second checks control structure. The third checks an expected direction arising from the definition of lateness. Together they still leave questions of readability, keyboard access and small-screen usability.
#
# **Check yourself.** How should a report work without the control?
#
# **Reasoning.** Provide a table of all threshold values, totals and a written interpretation. The control should make comparison easier without becoming the only route to the evidence.
# ## 23 · Transfer to a retail review
#
# A retention team has time for five calls. The team proposes contacting the highest-spending customers who have not ordered for ninety days. Keep the logic visible. Add a sensitivity comparison with 120 days before committing to a fixed policy.

# %%
def candidates(days):
    return shops.loc[shops.days >= days].nlargest(5, "spend")


print(candidates(90)[["id", "days", "spend"]])


# %%
print(sorted(set(candidates(90).id) & set(candidates(120).id)))

# ### Read the code
#
# **`set`**  A set keeps unique hashable members. Its iteration order is unsuitable for reconstructing arrival or priority. Use a sorted presentation when the report needs a stable display order.

# %%
flag = shops.assign(review=shops.id.isin(candidates(90).id).map({True: 'Review', False: 'Other'}))
save_panel(px.scatter(flag, x='days', y='spend', color='review', hover_name='id', hover_data=['orders'], labels={'days': 'Days since purchase', 'spend': 'Spend (INR)'}))

# The marked cases are selected by a rule. We have no evidence here about who will respond to a call. Track later outcomes under an appropriate comparison before claiming that high past spending predicts incremental benefit.
#
# **Check yourself.** What if the desk can call only three people?
#
# **Reasoning.** Recompute both lists under the same capacity and compare overlap. Historical spending is a prioritisation choice, while a retention effect needs a separate experiment.
# ## 24 · Write an operational handover
#
# The final deliverable should allow a colleague to verify your claim without reconstructing the whole analysis. Include the key table, define the threshold, provide a labelled chart and state which detail deserves follow-up. Use the same period and zone order throughout.

# %%
report = rates.pivot(index="zone", columns="batch", values="pct")[
    ["Old", "New"]
]
report["change_pp"] = report.New - report.Old
print(report.round(1))


# %%
print(report.change_pp.idxmax(), round(report.change_pp.max(), 1))

# ### Read the code
#
# **`max`**  When applied to a sequence this retrieves its largest element under the chosen ordering. Matched maxima can be important even though one result is returned. Check for a tie before assigning a single winner.

# %%
final = px.bar(report.reset_index(), x='zone', y='change_pp', text_auto='.1f', labels={'change_pp': 'Change in late rate (percentage points)'})
final.add_hline(y=0)
final.update_layout(title='Investigate the rise in Outer delays')
save_panel(final)

# ### Read the code
#
# **`reset_index`**  Moving index labels back to fields makes them visible to a later export or merge. The drop option removes them instead. Inspect the first records afterwards and confirm that a meaningful identifier has survived.
# A percentage-point difference subtracts one percentage from another. The change in Outer is much larger. Report both sample sizes and examine route conditions at comparable distances. A display of two historical batches cannot establish why the change occurred.
#
# **Check yourself.** What would you ask a colleague to reproduce?
#
# **Reasoning.** The numerator and denominator for each of the four groups, the threshold convention and the change in each zone. Require their explanation of one plausible alternative cause.
# ## 25 · Inspect a growing preview
#
# A dashboard author previews the first rows of a file for speed. Vary the number of rows and observe the counts of old and recent deliveries. The data was exported in period order. This exercise exposes the selection induced by an apparently harmless preview command.
#
# ### How to run the six experiments
#
# Start with the question and make a prediction on paper. In the reader, drag the slider to test it. For a keyboard alternative, focus the slider and press an arrow key. The Python version gives you the full calculation and the data behind the picture.
#
# Each block defines a small calculator called compare. The number in its name identifies the experiment. The input x stands for one proposed setting. The two expressions after return give the two results for that setting, in the same order as the table headings. Try calling the function with one number before reading the diagram.
#
# The supplied plotting code repeats this calculation over a list of settings. The range ends just before its upper bound. Zip gathers the first answers into one series and the second answers into another. The vertical dotted line marks the starting choice. Use the three printed rows to check the low, starting and high settings. The table below includes nearby points so you can spot a sudden change.
#
# **Predict first.** Set rows loaded to 450. Estimate old trips and new trips before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_1(x):
    return int(df.head(x).batch.eq("Old").sum()), int(
        df.head(x).batch.eq("New").sum()
    )


settings = list(range(50, 601, 25))
results = [compare_1(v) for v in settings]
first_series, second_series = zip(*results)
for v in [50, 450, 600]:
    amount_a, amount_b = compare_1(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Old trips", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="New trips",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(450, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Rows loaded", title="Inspect a growing preview")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Rows loaded | Old trips | New trips |
# |---:|---:|---:|
# | 50 | 50 | 0 |
# | 325 | 325 | 0 |
# | 425 | 425 | 0 |
# | 450 | 450 | 0 |
# | 475 | 450 | 25 |
# | 600 | 450 | 150 |
#
# Between settings 425 and 475, **old trips** changes by +25.000 and **new trips** by +25.000.
#
# The preview contains no recent journeys until the selection passes 450. An interactive legend cannot recover a missing period. A random sample or explicit stratified preview is better for testing every group. Render all eligible records for the final report when practical.
#
# **Check yourself.** Why might an empty dropdown option escape notice?
#
# **Reasoning.** A list of labels can be authored separately from the trace data. Compare the selected trace length and group count before trusting the interface.
# ## 26 · Simulate a legend filter
#
# Suppose the manager focuses on journeys up to a selected distance. Calculate how many eligible dry and rainy points should remain visible. Use those figures as reference values when checking a filtered scatter plot. A marker count is different from the number of clearly separated dots on a screen.
#
# **Predict first.** Set maximum km to 8. Estimate dry points and rain points before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_2(x):
    return int(((df.km <= x) & (df.rain == 0)).sum()), int(
        ((df.km <= x) & (df.rain == 1)).sum()
    )


settings = list(range(2, 13, 1))
results = [compare_2(v) for v in settings]
first_series, second_series = zip(*results)
for v in [2, 8, 12]:
    amount_a, amount_b = compare_2(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Dry points", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="Rain points",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(8, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Maximum km", title="Simulate a legend filter")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Maximum km | Dry points | Rain points |
# |---:|---:|---:|
# | 2 | 55 | 5 |
# | 7 | 244 | 51 |
# | 8 | 291 | 63 |
# | 9 | 333 | 78 |
# | 12 | 486 | 114 |
#
# Between settings 7 and 9, **dry points** changes by +89.000 and **rain points** by +27.000.
#
# The last setting should recover all 600 records across both traces. At smaller distances some journeys share similar coordinates and can cover each other. Lower opacity and a grouped numerical table provide independent ways to inspect density.
#
# **Check yourself.** Does zooming to eight kilometres update a table computed before drawing?
#
# **Reasoning.** No. A change in viewport alters the picture only. A coordinated table needs an explicit selection or filter implementation.
# ## 27 · Test a promise slider
#
# Choose a minute and compute the percentage of recent journeys that breach the promise in each zone. The three-state bar control in the main lesson uses a few selected values. This finer comparison provides an independent check at intermediate settings.
#
# **Predict first.** Set deadline in minutes to 40. Estimate central late (%) and outer late (%) before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_3(x):
    return (
        100 * recent.loc[recent.zone == "Central", "minutes"].gt(x).mean(),
        100 * recent.loc[recent.zone == "Outer", "minutes"].gt(x).mean(),
    )


settings = list(range(20, 61, 1))
results = [compare_3(v) for v in settings]
first_series, second_series = zip(*results)
for v in [20, 40, 60]:
    amount_a, amount_b = compare_3(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings, first_series, label="Central late (%)", color="#006b62", lw=2.5
)
ax.plot(
    settings,
    second_series,
    label="Outer late (%)",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(40, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Deadline in minutes", title="Test a promise slider")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Deadline in minutes | Central late (%) | Outer late (%) |
# |---:|---:|---:|
# | 20 | 78.7879 | 100 |
# | 39 | 30.303 | 67.8571 |
# | 40 | 27.2727 | 63.0952 |
# | 41 | 25.7576 | 63.0952 |
# | 60 | 0 | 2.381 |
#
# Between settings 39 and 41, **central late (%)** changes by -4.545 and **outer late (%)** by -4.762.
#
# The two traces decline at different rates. A plateau means no recorded trip fell in that interval. The denominator remains all recent journeys in the particular zone. A change in the denominator after moving a deadline would signal a mistaken filtering step.
#
# **Check yourself.** What should a reviewer check at exactly forty?
#
# **Reasoning.** The Outer numerator is 53 among 84 recent trips. The value is about 63.1%. The interface and the source table must agree after rounding.
# ## 28 · Compare the display reference
#
# A dispatch rule proposes a fixed preparation time plus three minutes per kilometre. Hold the slope constant while changing the fixed delay. Measure signed prediction error for each recent zone. This shows what happens when a single reference line is moved vertically across both collections of points.
#
# **Predict first.** Set preparation minutes to 10. Estimate central mean error and outer mean error before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_4(x):
    return (
        recent.loc[recent.zone == "Central", "error"].mean() + 10 - x,
        recent.loc[recent.zone == "Outer", "error"].mean() + 10 - x,
    )


settings = list(range(0, 26, 1))
results = [compare_4(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 10, 25]:
    amount_a, amount_b = compare_4(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings,
    first_series,
    label="Central mean error",
    color="#006b62",
    lw=2.5,
)
ax.plot(
    settings,
    second_series,
    label="Outer mean error",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(10, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Preparation minutes", title="Compare the display reference")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Preparation minutes | Central mean error | Outer mean error |
# |---:|---:|---:|
# | 0 | 10.9833 | 21.9036 |
# | 9 | 1.9833 | 12.9036 |
# | 10 | 0.9833 | 11.9036 |
# | 11 | -0.0167 | 10.9036 |
# | 13 | -2.0167 | 8.9036 |
# | 25 | -14.0167 | -3.0964 |
#
# Between settings 9 and 11, **central mean error** changes by -2.000 and **outer mean error** by -2.000.
#
# Increasing the fixed preparation estimate reduces every signed residual by the same amount. The gap between zones therefore stays unchanged. A line can be centred for one zone while remaining systematically optimistic in another. Use the chart to formulate a better model rather than conceal a difference.
#
# **Check yourself.** Why inspect absolute error separately?
#
# **Reasoning.** Early and late errors of the same magnitude cancel in a signed mean. An operational policy can have an average error near zero while its individual estimates are poor.
# ## 29 · Filter a 3D customer cloud
#
# The simulated survey contains recency, invoice count and annual spend for each store account. A manager asks for the high-spending customers whose last purchase is sufficiently old. Keep the spend threshold at ₹3,000 and vary the minimum days since purchase. Check the count before attempting to inspect points in three dimensions.
#
# **Predict first.** Set minimum days since order to 90. Estimate elapsed-time filter and also spend ≥ 3000 before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_5(x):
    return int(shops.days.ge(x).sum()), int(
        (shops.days.ge(x) & shops.spend.ge(3000)).sum()
    )


settings = list(range(0, 181, 5))
results = [compare_5(v) for v in settings]
first_series, second_series = zip(*results)
for v in [0, 90, 180]:
    amount_a, amount_b = compare_5(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(
    settings,
    first_series,
    label="Elapsed-time filter",
    color="#006b62",
    lw=2.5,
)
ax.plot(
    settings,
    second_series,
    label="Also spend ≥ 3000",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(90, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Minimum days since order", title="Filter a 3D customer cloud")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Minimum days since order | Elapsed-time filter | Also spend ≥ 3000 |
# |---:|---:|---:|
# | 0 | 120 | 58 |
# | 85 | 62 | 32 |
# | 90 | 58 | 29 |
# | 95 | 55 | 26 |
# | 180 | 1 | 1 |
#
# Between settings 85 and 95, **elapsed-time filter** changes by -7.000 and **also spend ≥ 3000** by -6.000.
#
# The second group is contained within the first. Rotating the view cannot change either count. Bringing the two calculations together helps distinguish occluded points from absent observations. A point cloud is a display of the eligible sample and should not determine eligibility by eye.
#
# **Check yourself.** Is a small filtered population evidence of a natural cluster?
#
# **Reasoning.** The thresholds themselves create the group. Clustering needs a separate definition of similarity, evaluation and a business interpretation.
# ## 30 · Check the shortlist capacity
#
# Two account managers apply different recency rules but rank eligible customers by the same spending measure. Compare their selected IDs as call capacity rises. One list can share a substantial number of people with another while allocating several calls differently.
#
# **Predict first.** Set available calls to 5. Estimate common ids and slots per list before moving the control.

# %%
import matplotlib.pyplot as plt


def compare_6(x):
    return (
        len(
            set(shops[shops.days >= 90].nlargest(x, "spend").id)
            & set(shops[shops.days >= 120].nlargest(x, "spend").id)
        ),
        x,
    )


settings = list(range(1, 21, 1))
results = [compare_6(v) for v in settings]
first_series, second_series = zip(*results)
for v in [1, 5, 20]:
    amount_a, amount_b = compare_6(v)
    print(f"{v:>4}   {amount_a:>10.2f}   {amount_b:>10.2f}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.plot(settings, first_series, label="Common IDs", color="#006b62", lw=2.5)
ax.plot(
    settings,
    second_series,
    label="Slots per list",
    color="#39499b",
    ls="--",
    lw=2.2,
)
ax.axvline(5, color="#a24a11", lw=1, ls=":")
ax.set(xlabel="Available calls", title="Check the shortlist capacity")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False
)
plt.show()

# ### Read the experiment
#
# | Available calls | Common IDs | Slots per list |
# |---:|---:|---:|
# | 1 | 0 | 1 |
# | 4 | 1 | 4 |
# | 5 | 1 | 5 |
# | 6 | 2 | 6 |
# | 11 | 5 | 11 |
# | 20 | 11 | 20 |
#
# Between settings 4 and 6, **common ids** changes by +1.000 and **slots per list** by +2.000.
#
# A small gap between slots and common IDs indicates a stable decision under the two cutoffs. The counts alone do not tell us that any call changed a purchase. Save both selection rules and the eligible population alongside the final interactive presentation.
#
# **Check yourself.** How would you show stability as a proportion?
#
# **Reasoning.** Divide the overlap by the number actually selected under the baseline rule. Confirm both groups can fill the requested capacity. For unequal sizes also report the union and its overlap fraction.
# ## 31 · Independent assignment
#
# Build a report comparing recent journeys at 35, 40 and 45 minutes. Supply exact counts for both zones and a figure whose legend allows either zone to be hidden. Check that every group retains the same denominator across settings.
#
# Include your code, a small evidence table and a two-sentence decision. State the assumption that would most change your answer.
#
# **Discussion.** Which parts of an interactive report must still be available when it is printed?
# ### Worked solution

# %%
recent = df[df.batch.eq('New')].copy()
result = pd.DataFrame({t: recent.minutes.gt(t).groupby(recent.zone).sum() for t in [35, 40, 45]})
print(result, recent.groupby('zone').size())
trend = result.T.rename_axis('deadline').reset_index()
save_panel(px.line(trend, x='deadline', y=['Central', 'Outer'], markers=True, labels={'value': 'Late trips', 'deadline': 'Deadline in minutes', 'variable': 'Zone'}))

# The figure counts late trips, so the comparison also reflects the 66 Central and 84 Outer journeys. Add a second percentage view for risk comparisons. Each line should stay level or fall as the deadline increases. A rising segment is a useful warning that a filter changed.
# ### Method index
#
# |Name|First explained in|
# |---|---|
# |`add_hline`|06 · Add a promise line|
# |`add_trace`|14 · Use graph objects for layers|
# |`agg`|01 · Plan the interaction|
# |`all`|22 · Check the published comparison|
# |`arange`|01 · Plan the interaction|
# |`array`|14 · Use graph objects for layers|
# |`assert`|22 · Check the published comparison|
# |`astype`|01 · Plan the interaction|
# |`bar`|08 · Summarise before drawing bars|
# |`binomial`|01 · Plan the interaction|
# |`choice`|01 · Plan the interaction|
# |`copy`|05 · Build a custom tooltip|
# |`crosstab`|12 · Create comparable panels|
# |`DataFrame`|01 · Plan the interaction|
# |`default_rng`|01 · Plan the interaction|
# |`describe`|10 · Interactive distributions|
# |`dict`|01 · Plan the interaction|
# |`diff`|22 · Check the published comparison|
# |`enumerate`|17 · Build a threshold slider|
# |`Figure`|05 · Build a custom tooltip|
# |`groupby`|01 · Plan the interaction|
# |`histogram`|10 · Interactive distributions|
# |`import`|01 · Plan the interaction|
# |`items`|16 · Make a dropdown with explicit states|
# |`len`|01 · Plan the interaction|
# |`list`|02 · Inspect a figure|
# |`make_subplots`|15 · Show a second diagnostic|
# |`map`|01 · Plan the interaction|
# |`max`|24 · Write an operational handover|
# |`mean`|15 · Show a second diagnostic|
# |`pivot`|20 · Compare changes with animation|
# |`print`|01 · Plan the interaction|
# |`quantile`|11 · Reveal points inside a box|
# |`range`|17 · Build a threshold slider|
# |`reset_index`|24 · Write an operational handover|
# |`scatter`|01 · Plan the interaction|
# |`scatter_3d`|18 · Navigate a three-dimensional view|
# |`set`|23 · Transfer to a retail review|
# |`sort_values`|09 · Order points before connecting them|
# |`sorted`|02 · Inspect a figure|
# |`str`|17 · Build a threshold slider|
# |`sum`|07 · Distinguish labels from numbers|
# |`to_html`|21 · Save an interactive file|
# |`type`|02 · Inspect a figure|
# |`update_layout`|03 · Give the user a legend|
# |`update_traces`|06 · Add a promise line|
# |`value_counts`|03 · Give the user a legend|
# |`where`|01 · Plan the interaction|
with NamedTemporaryFile(mode='w', suffix='.html', encoding='utf8', delete=False) as report:
    report.write('<!doctype html><meta charset="utf-8">' + ''.join(panels))
print("Open this report in your browser", Path(report.name).as_uri())
