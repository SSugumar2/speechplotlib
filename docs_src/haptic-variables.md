# Haptic variables

A haptic variable is a column you declare once and then ask questions about, as often as you like. Think of keeping one hand on one part of a tactile chart while you explore it: you do not start over for every question.

You can ask it three kinds of questions:

1. **Single numbers**, such as the median or the skewness. These print nothing extra and come back instantly.
2. **A short summary**, a few sentences of the key numbers, with `summary()`.
3. **A full chart description**, such as `hist()` or `box()`, the same as the matching `spl` function.

The examples on this page use the Diamonds and Flights datasets. Every output shown here was produced by running the code.

```python setup
import pandas as pd
import speechplotlib as spl
from datasets import load

diamonds = load("diamonds")
flights = load("flights")
```

## Contents

1. When to use a haptic variable
2. Declaring a haptic variable
3. Asking for single numbers
4. Asking for a short summary
5. Asking for chart descriptions
6. Comparing two columns
7. Category columns
8. Not sure what to ask? Use questions()
9. Results from a haptic variable
10. A worked example: exploring one column from start to finish
11. Messages you may meet, and what they mean
12. Quick reference

## 1. When to use a haptic variable

Use `df.spl.hist("price")` and the other chart calls when you want one description and you are done.

Use a haptic variable when you will keep coming back to the same column: checking a number, then a chart, then another number, then comparing it with another column. It saves typing the DataFrame and column name each time, and it keeps the numbers it has already worked out.

Both ways give exactly the same descriptions and numbers.

## 2. Declaring a haptic variable

Pass the DataFrame and the column name to `spl.var`. This is the recommended form.

```python run
price = spl.var(diamonds, "price")
print(price)
```

Printing the variable tells you its name, whether it holds numbers or categories, how many values it has, how many are missing, and what you can ask next.

The same variable can be declared in other ways:

```python
price = diamonds.spl.var("price")             # from the DataFrame accessor, same result
price = spl.var(diamonds["price"])            # from a Series
price = diamonds["price"].spl.var()           # from a Series accessor
scores = spl.var([72, 85, 90, 64], name="scores")   # from a list; give it a name
```

Declaring from a DataFrame and column name is best, because the variable then knows the other columns. That makes three things possible that a Series or list cannot do:

- groups, as in `price.box(by="cut")`
- comparing by column name, as in `price.vs("carat")`
- a time axis by column name, as in `passengers.line(x="date")`

When you declare a variable, speechplotlib decides once whether the column holds numbers or categories. You can check with `kind`:

```python run
print(price.kind)
print(spl.var(diamonds, "cut").kind)
```

True-false columns count as categories.

## 3. Asking for single numbers

Each of these returns one value and prints nothing extra. In a script, wrap it in `print()` to hear it. In Jupyter or the Python prompt, typing the name alone is enough.

```python run
print(price.median)
print(price.mean)
print(price.skewness)
print(price.shape)
print(price.n_outliers)
```

Numbers come back at full precision. To hear fewer digits, round them:

```python run
print(round(price.mean, 1))
print(round(price.skewness, 2))
```

The numbers are worked out the first time you ask for any of them, then kept. Asking again is instant.

All numbers for a numeric column:

| Ask for | What you get |
| --- | --- |
| `n` | Number of values present, not counting missing ones |
| `missing` | Number of missing values, including infinite ones |
| `missing_share` | Share of rows that are missing, from 0 to 1 |
| `unique` | Number of distinct values |
| `mean` | Average |
| `median` | Middle value |
| `std` | Standard deviation |
| `min`, `max` | Smallest and largest value |
| `q1`, `q3` | First and third quartile: 25% and 75% of values lie below them |
| `iqr` | Interquartile range, `q3` minus `q1` |
| `skewness` | Skewness, the same number as pandas `skew()` |
| `kurtosis` | Excess kurtosis, the same number as pandas `kurt()` |
| `shape` | The skewness in words, such as "highly right-skewed" |
| `n_outliers` | Number of values beyond the 1.5 IQR fences |
| `lower_fence`, `upper_fence` | Values below or above these are outliers |
| `outliers` | The outlier values with their row labels, largest first |
| `data` | The values themselves, missing ones removed, as a pandas Series |

Two questions take a value:

```python run
print(price.percentile(90))
print(round(price.share_below(5000), 3))
```

`percentile(90)` is the price with 90% of diamonds at or below it. `share_below(5000)` is the share of diamonds priced at 5,000 or less, from 0 to 1.

`outliers` is a pandas Series, so you can look at just the first few:

```python run
print(price.outliers.head(3))
```

The numbers on the left are row labels in the original DataFrame, so you can look up those rows with `diamonds.loc[...]`.

## 4. Asking for a short summary

`summary()` gives a few sentences of key numbers without describing a chart. It is a good first question for any column.

```python run
price.summary()
```

## 5. Asking for chart descriptions

Each chart method gives the same description as the matching `spl` function. It also returns a result you can ask follow-up questions of.

| Call | Describes |
| --- | --- |
| `hist()` | Histogram: shape, centre, spread and outliers |
| `kde()` | Density curve: peaks, skewness and tails |
| `box()` | Box plot; `box(by="column")` gives one box per group |
| `violin()` | Violin plot; `violin(by="column")` gives one per group |
| `qq()` | Normal Q-Q plot: where the values depart from a normal distribution |
| `ecdf()` | Cumulative distribution: what share of values lies below a point |
| `line(x="column")` | Line chart over a date or number column |
| `vs("column")` | Scatter plot against another column; `kind="regression"` fits a line |

Chart methods take the same options as the `spl` functions, such as `level="standard"` for more sentences and `plot=True` to draw the chart for a sighted colleague.

```python run
h = price.hist()
```

Groups need a variable declared from a DataFrame:

```python run
price.box(by="cut")
```

A line chart over time, using the Flights data:

```python run
passengers = spl.var(flights, "passengers")
passengers.line(x="date")
```

## 6. Comparing two columns

`vs` describes this variable against another numeric column. This variable goes on the vertical axis, as the outcome, and the other column on the horizontal axis.

```python run
price.vs("carat")
```

To fit a straight line instead, with this variable as the outcome:

```python run
price.vs("carat", kind="regression")
```

You can also compare with another haptic variable:

```python
carat = spl.var(diamonds, "carat")
price.vs(carat)
```

## 7. Category columns

A column of text, categories or true-false values gives a category variable. It has its own numbers and two charts.

```python run
cut = spl.var(diamonds, "cut")
print(cut)
cut.summary()
```

```python run
print(cut.top)
print(round(cut.top_share, 3))
print(cut.n_categories)
print(cut.counts)
```

All numbers for a category column:

| Ask for | What you get |
| --- | --- |
| `n`, `missing`, `missing_share`, `unique` | As for numeric columns |
| `counts` | Count of each category, largest first, as a pandas Series |
| `n_categories` | Number of distinct categories |
| `top` | The most common category |
| `top_share` | Its share of the values present, from 0 to 1 |
| `data` | The values themselves, missing ones removed |

Charts for a category column:

```python run
cut.bar()
```

```python run
cut.pie()
```

## 8. Not sure what to ask? Use questions()

`questions()` lists every number and call that fits this variable.

```python run
price.questions()
```

```python run
cut.questions()
```

## 9. Results from a haptic variable

A chart method returns an ordinary result, so every follow-up question works. Here `h` is the histogram from section 5:

```python run
print(h.median)
h.advice()
```

```python run
h.explain("outliers")
```

Results are also saved in the session, by chart type and column name:

```python run
spl.session.list()
```

See [Results and the session](results-and-session.md) for everything a result can do.

## 10. A worked example: exploring one column from start to finish

Here is how one column might be explored, step by step, with what each answer tells you.

Step 1. Declare the variable and get the summary.

```python run
carat = spl.var(diamonds, "carat")
carat.summary()
```

The mean is above the median and the shape is right-skewed: most diamonds are small, and a tail of large ones pulls the mean up.

Step 2. Check how strong the skew is, and whether a transform would help.

```python run
c = carat.hist()
c.advice()
```

Step 3. Look at the outliers.

```python run
print(carat.n_outliers)
print(carat.upper_fence)
print(carat.outliers.head(3))
```

Step 4. Check the shape against normal, before choosing a model that assumes it.

```python run
carat.qq()
```

Step 5. See how carat relates to price.

```python run
spl.var(diamonds, "price").vs("carat")
```

Step 6. Save everything you heard into a notes file.

```python
spl.session.save("carat_notes.md")
```

## 11. Messages you may meet, and what they mean

speechplotlib says what went wrong and what to do instead. These are the messages you are most likely to meet with haptic variables.

Asking a category variable for a number it does not have:

```python run
try:
    cut.median
except TypeError as err:
    print(err)
```

Asking a numeric variable for a category chart:

```python run
try:
    price.bar()
except TypeError as err:
    print(err)
```

Forgetting the column name:

```python run
try:
    spl.var(diamonds)
except ValueError as err:
    print(err)
```

A column name that does not exist:

```python run
try:
    spl.var(diamonds, "colour")
except KeyError as err:
    print(err)
```

Groups on a variable made from a list or Series:

```python run
scores = spl.var([72, 85, 90, 64, 77], name="scores")
try:
    scores.box(by="class")
except TypeError as err:
    print(err)
```

## 12. Quick reference

```python
v = spl.var(df, "column")       # declare
print(v)                        # what it is and what to ask
v.questions()                   # every number and call that fits
v.summary()                     # a few sentences of key numbers

# numeric columns
v.median, v.mean, v.std, v.min, v.max, v.q1, v.q3, v.iqr
v.skewness, v.kurtosis, v.shape, v.n_outliers, v.outliers
v.percentile(90), v.share_below(100)
v.hist(), v.kde(), v.box(by="group"), v.violin(by="group"), v.qq(), v.ecdf()
v.line(x="date"), v.vs("other"), v.vs("other", kind="regression")

# category columns
v.counts, v.top, v.top_share, v.n_categories
v.bar(), v.pie()
```
