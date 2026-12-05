# Drawings for sighted colleagues

speechplotlib describes charts in words. When you work with sighted people, you can also draw the same chart from the same line of code, so everyone looks at the same thing.

## Drawing a chart

Install Matplotlib, which `pip install -e ".[dev]"` already does, then add `plot=True` to any chart call:

```python
import speechplotlib as spl

h = df.spl.hist("price", plot=True)
```

The description is printed as usual. The drawing is stored on the result as `h.figure`.

## Saving the drawing to a file

This is the most reliable way to share a drawing: save it, then send the file.

```python
h.figure.savefig("price_histogram.png", dpi=120)
```

Every chart works the same way:

```python
box = df.spl.box("fare", by="pclass", plot=True)
box.figure.savefig("fare_by_class.png", dpi=120)

roc = spl.roc(y_test, scores, plot=True)
roc.figure.savefig("roc_curve.png", dpi=120)
```

## Showing the drawing on screen

In Jupyter, the drawing appears under the cell by itself.

In a script, open a window with Matplotlib:

```python
import matplotlib.pyplot as plt

h = df.spl.hist("price", plot=True)
plt.show()
```

A script waits until the window is closed before it carries on, so saving to a file is often easier.

## Drawing many charts

Each drawing stays in memory until it is closed. When drawing many charts in a loop, close each one after saving it:

```python
import matplotlib.pyplot as plt

for column in ["age", "fare"]:
    r = df.spl.hist(column, plot=True)
    r.figure.savefig(f"{column}.png", dpi=120)
    plt.close(r.figure)
```

## What the drawings are

The drawings are plain Matplotlib charts with a title, for a quick look. They are not styled for publication. For a polished figure, draw it with Matplotlib or Seaborn as usual. The description from speechplotlib will still match, because both come from the same data.
