# Charts

speechplotlib describes 18 charts and gives a dataset overview, in six groups. Each section says what the chart answers, how to call it, and shows the brief description it gives on the datasets in the repo's `datasets` folder.

Every chart call:

- works as `spl.<chart>(...)`, and through `df.spl.<chart>(...)` where it takes a DataFrame;
- takes `level="brief"`, `"standard"` or `"full"`;
- takes `plot=True` to also draw the chart for a sighted colleague;
- returns a result for follow-up questions, as in [Results and the session](results-and-session.md).

```python setup
import numpy as np
import pandas as pd
import speechplotlib as spl
from datasets import load

penguins = load("penguins")
mpg = load("mpg")
iris = load("iris")
diamonds = load("diamonds")
flights = load("flights")
```

## Contents

1. Dataset: overview
2. Distribution: histogram, density, box plot, violin plot, Q-Q plot, cumulative distribution
3. Relationship: scatter plot, regression line, correlation matrix
4. Categories: bar chart, pie chart
5. Trend: line chart and time series
6. Models: elbow method, PCA explained variance, feature importance, ROC curve, residual plot

## 1. Dataset

### Overview

Answers: how big is the data, what types are the columns, what is missing, and is anything odd?

```python run
penguins.spl.overview(target="species")
```

Call: `df.spl.overview(target=None)` or `spl.overview(df, target=None)`.

Useful follow-ups: `.columns`, a table of every column with type, missing count and unique count; `.duplicates`, the duplicate rows; `.id_like`, `.constant`, `.near_constant`, `.high_cardinality`.

## 2. Distribution

All distribution charts take a numeric column. Call them as `df.spl.hist("column")`, `df["column"].spl.hist()` or `spl.hist(values)`, where values can be a Series, a list or an array.

### Histogram

Answers: what shape do the values have, where is the middle, how spread out are they, and are there outliers?

```python run
diamonds.spl.hist("price")
```

Options: `bins=`, as in NumPy: a number, or a rule such as `"auto"` or `"sturges"`.

Follow-ups: `.bins`, a list of start, end and count; `.outliers`, the outlier rows; `.peaks`; every number in `.values()`.

### Density curve

Answers: where are the peaks, and how many are there?

```python run
penguins.spl.kde("flipper_length_mm")
```

A flat shape, such as a uniform distribution, is called flat rather than given a peak.

### Box plot

Answers: where is the middle half, how far do the whiskers reach, and which values are outliers? With `by=`, how do groups compare?

```python run
mpg.spl.box("horsepower")
```

```python run
penguins.spl.box("body_mass_g", by="species")
```

Follow-ups for groups: `.groups`, a table of each group's numbers.

### Violin plot

Answers: the box-plot numbers plus the shape of each group's density.

```python run
iris.spl.violin("petal_length", by="species")
```

### Q-Q plot

Answers: does the column follow a normal distribution, and if not, which tail differs?

```python run
diamonds.spl.qq("price")
```

### Cumulative distribution

Answers: what share of values lies below a given point?

```python run
weights = mpg.spl.ecdf("weight")
```

Follow-ups that take a value:

```python run
print(round(weights.at(3000), 3))
print(weights.quantile(0.9))
```

`at(3000)` is the share of cars weighing 3,000 pounds or less. `quantile(0.9)` is the weight with 90% of cars at or below it.

## 3. Relationship

### Scatter plot

Answers: do two numeric columns move together, how strongly, and which points stand apart?

```python run
mpg.spl.scatter("horsepower", "mpg")
```

Call: `df.spl.scatter(x, y)`, with x on the horizontal axis. With two lists or arrays: `spl.scatter(x_values, y_values)`.

Follow-ups: `.pearson`, `.spearman`, `.apart` (the points far from the trend), `.slope`, `.r2`.

### Regression line

Answers: how much does y change per unit of x, how well does a straight line fit, and do the residuals show problems?

```python run
mpg.spl.regression("weight", "mpg")
```

Follow-ups: `.slope`, `.intercept`, `.r2`, `.residuals`, `.influential` (points that move the line most, by Cook's distance).

### Correlation matrix

Answers: which numeric columns move together, and which predictors repeat each other?

```python run
mpg.spl.corr()
```

With a target, it ranks the other columns by their correlation with it:

```python run
mpg.spl.corr(target="mpg")
```

Options: `method="pearson"`, `"spearman"` or `"kendall"`; `columns=[...]` to use some columns only. Constant columns are left out and named.

Follow-ups: `.matrix`, `.pairs`, `.multicollinear`, `.with_target`, and `.pair("a", "b")` for one correlation.

## 4. Categories

### Bar chart

Answers: which category is largest, by how much, and what share does each have?

```python run
penguins.spl.bar("island")
```

To show values per category instead of counts, give `values=` and how to combine them with `agg=`: `"sum"` (the default), `"mean"`, `"median"`, `"count"`, `"max"` or `"min"`.

```python run
diamonds.spl.bar("cut", values="price", agg="mean")
```

Shares of the total are given only when the values add up to a total, so not for means or medians. Number-like category labels are read with the column name in front, as in "cylinders 4", so they are not confused with the values.

You can also pass data that is already counted: a dict such as `spl.bar({"north": 120, "south": 80})`, or a Series with the categories as its index.

### Pie chart

Answers: what share of the whole is each part?

```python run
mpg.spl.pie("origin")
```

```python run
spl.pie({"A": 40, "B": 25, "C": 20, "D": 15})
```

A pie chart needs values that add up to a whole: no negative values, and no means.

## 5. Trend

### Line chart and time series

Answers: is there a trend, how fast is it growing, is there a seasonal pattern, and where are the highs, lows and unusual points?

```python run
flights.spl.line("passengers", x="date")
```

Call: `df.spl.line(y, x=None)`. If `x` is a date column, or the DataFrame has a date index, the description uses dates and finds the frequency. Without dates it follows the row order and says so in its advice.

Follow-ups: `.trend`, `.growth`, `.seasonal`, `.seasonal_profile`, `.unusual`, `.points`, `.sens_slope`.

How it works: the trend uses the Mann-Kendall test and Sen's slope. Seasonality is the autocorrelation at the seasonal lag after removing a moving-average trend. A point counts as unusual only after removing the trend and the seasonal pattern, so normal seasonal peaks are not flagged.

## 6. Models

The model charts take model output rather than a DataFrame column. The examples below use scikit-learn, which `pip install -e ".[dev]"` installs.

```python setup
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_iris = iris.drop(columns="species")
data = penguins.dropna()
X = data[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]]
y = data["sex"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
forest = RandomForestClassifier(random_state=0).fit(X_train, y_train)
```

The setup for these examples, hidden above, fits a random forest that predicts a penguin's sex from its four measurements:

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

data = penguins.dropna()
X = data[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]]
y = data["sex"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
forest = RandomForestClassifier(random_state=0).fit(X_train, y_train)
```

### Elbow method

Answers: how many clusters should k-means use?

Give the data, and speechplotlib fits k-means for each k:

```python run
spl.elbow(X_iris, k=range(1, 11))
```

Or give inertias you already have, one per k:

```python run
spl.elbow(inertias=[100, 50, 15, 12, 10, 9], k=range(1, 7))
```

The elbow is found with the Kneedle method. When two values of k score within 5% of each other, as for the Iris data, both are named rather than one being picked silently.

### PCA explained variance

Answers: how many components keep most of the information?

```python run
spl.pca(PCA().fit(StandardScaler().fit_transform(X_iris)))
```

Or give the shares yourself: `spl.pca(explained=[0.5, 0.25, 0.1])`.

### Feature importance

Answers: which features did the model rely on most?

```python run
spl.importance(forest)
```

Works with any model that has `feature_importances_` (tree models) or `coef_` (linear models). Feature names come from the model when it was fitted on a DataFrame; otherwise pass `feature_names=`. Or give your own numbers, for example from permutation importance: `spl.importance(values={"age": 0.3, "fare": 0.2})`.

### ROC curve

Answers: how well does a binary classifier separate the classes, and which threshold balances its mistakes?

```python run
scores = forest.predict_proba(X_test)[:, 1]    # column 1 is "male": forest.classes_ is ["female", "male"]
spl.roc(y_test, scores)
```

Call: `spl.roc(y_true, y_score)`, where `y_score` is the predicted probability of the positive class. The positive class is the larger label: 1 for 0 and 1 labels, "male" here because it sorts after "female". Change it with `pos_label=`.

Follow-ups: `.auc`, `.best_threshold`, `.curve`, and `.tpr_at(0.1)` for the true positive rate at a chosen false positive rate.

### Residual plot

Answers: are a regression model's mistakes centred on zero, even in spread, and free of patterns?

```python run
sample = diamonds.sample(3000, random_state=0)
features = sample[["carat", "depth", "table"]]
model = LinearRegression().fit(features, sample["price"])
spl.residuals(sample["price"], model.predict(features))
```

Call: `spl.residuals(y_true, y_pred)`.

Follow-ups: `.rmse`, `.mae`, `.r2`, `.residuals`, `.large` (the largest mistakes).
