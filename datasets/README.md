# Datasets

Five small public datasets used in the documentation, the examples and the tests. They are plain CSV files: comma-separated text with a header row. They open in any text editor, spreadsheet or `pandas.read_csv`.

```python
import pandas as pd

penguins = pd.read_csv("datasets/penguins.csv")
```

Missing values are written as `NA` in `penguins.csv` and as empty cells in `mpg.csv`. pandas reads both as missing.

| File | Rows | Columns | Used for |
| --- | --- | --- | --- |
| `penguins.csv` | 344 | 8 | Overview, density, box, bar, feature importance, ROC |
| `mpg.csv` | 398 | 9 | Scatter, regression, correlation, pie, box, cumulative distribution |
| `iris.csv` | 150 | 5 | Violin, elbow, PCA |
| `diamonds.csv` | 53,940 | 10 | Histogram, Q-Q, haptic variables, residuals |
| `flights.csv` | 144 | 3 | Line chart and time series |

## penguins.csv

Size measurements of 344 penguins of three species from three islands in the Palmer Archipelago, Antarctica, 2007 to 2009.

- Columns: `species`, `island`, `bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`, `sex`, `year`.
- Source: the palmerpenguins package by Allison Horst, Alison Hill and Kristen Gorman, file `inst/extdata/penguins.csv`, https://github.com/allisonhorst/palmerpenguins. Data collected by Dr. Kristen Gorman and the Palmer Station Antarctica LTER.
- Licence: CC0 1.0, no rights reserved.
- Changes: none.

## mpg.csv

Fuel use and engine details of 398 car models from 1970 to 1982.

- Columns: `mpg` (miles per US gallon), `cylinders`, `displacement` (cubic inches), `horsepower`, `weight` (pounds), `acceleration` (seconds from 0 to 60 mph), `model_year` (70 means 1970), `origin`, `name`.
- Source: Auto MPG, R. Quinlan, UCI Machine Learning Repository, https://doi.org/10.24432/C5859H. This copy is the one in seaborn-data, https://github.com/mwaskom/seaborn-data.
- Licence: CC BY 4.0. Credit: Quinlan, R. (1993). Auto MPG. UCI Machine Learning Repository.
- Changes from the UCI file, made in seaborn-data: comma-separated with a header row; `origin` written as usa, europe and japan instead of 1, 2 and 3; the 6 unknown horsepower values left empty.

## iris.csv

Four measurements of 150 iris flowers, 50 from each of three species.

- Columns: `sepal_length`, `sepal_width`, `petal_length`, `petal_width` (all in centimetres), `species`.
- Source: Iris, R. A. Fisher (1936), UCI Machine Learning Repository, https://doi.org/10.24432/C56C76. Measured by Edgar Anderson. This copy is the one in seaborn-data.
- Licence: CC BY 4.0. Credit: Fisher, R. A. (1936). Iris. UCI Machine Learning Repository.
- Changes from the UCI file, made in seaborn-data: header row added; species written as setosa, versicolor and virginica.

## diamonds.csv

Price and quality of 53,940 round-cut diamonds, collected in 2008.

- Columns: `carat`, `cut` (Fair, Good, Very Good, Premium, Ideal), `color` (D best to J worst), `clarity`, `depth` (total depth percentage), `table` (width of the top relative to the widest point), `price` (US dollars), `x`, `y`, `z` (length, width and depth in millimetres).
- Source: the ggplot2 R package by Hadley Wickham and others, https://ggplot2.tidyverse.org/reference/diamonds.html. This copy is the one in seaborn-data.
- Licence: distributed with ggplot2, which is licensed under MIT.
- Changes: none.

## flights.csv

Monthly totals of international airline passengers, in thousands, January 1949 to December 1960.

- Columns: `year`, `month` (full month name), `passengers`.
- Source: Box, G. E. P., Jenkins, G. M. and Reinsel, G. C. (1976). Time Series Analysis, Forecasting and Control, Series G. Distributed with R as the AirPassengers dataset. This copy is the one in seaborn-data, laid out as one row per month.
- Licence: no separate licence is stated for this data. It is published in the book above and distributed with R.
- Changes: none to the values; they match R's AirPassengers exactly.

## Loading with dates

`examples/datasets.py` has a small helper that loads any of these files by name, and adds a `date` column to the flights data:

```python
import sys
sys.path.insert(0, "examples")
from datasets import load

flights = load("flights")    # has year, month, passengers and date
```
