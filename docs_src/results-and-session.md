# Results and the session

Every chart call returns a result. A result holds the description, every number behind it, and answers to follow-up questions. Every result is also kept in the session, so you can come back to it later.

```python setup
import speechplotlib as spl
from datasets import load

mpg = load("mpg")
```

## What a result holds

```python run
hp = mpg.spl.box("horsepower")
```

### The description at three levels

```python run
hp.detail()
```

```python run
hp.full()
```

`hp.text("brief")`, `hp.text("standard")` and `hp.text("full")` return the same text as plain strings, for saving or comparing.

### Every number

Every number is an attribute. Ask for it by name:

```python run
print(hp.median)
print(hp.n_outliers)
print(hp.upper_fence)
```

`values()` gives all of them at once, as a dict:

```python run
sorted(hp.values())
```

If you ask for a name a result does not have, the message lists the names it does have.

### Rows and tables behind the description

Some results also hold rows or tables, named in the description with "see .name":

```python run
print(hp.outliers[["name", "horsepower"]].head(3))
```

### Explanations

`explain()` lists the terms a result can explain. `explain("term")` explains one, with the bands used and this result's value.

```python run
hp.explain()
```

```python run
hp.explain("skewness")
```

### Advice

`advice()` suggests next steps. It is kept apart from the description, so the description stays facts only.

```python run
hp.advice()
```

## The session

Every result is saved by chart type and name. A newer result with the same name replaces the older one.

```python run
mpg.spl.hist("weight")
mpg.spl.bar("origin")
spl.session.list()
```

Bring a result back by name, or get the most recent:

```python run
again = spl.get("box:horsepower")
print(again.median)
print(spl.last.title)
```

`spl.get` also accepts the column name alone when only one result has it, as in `spl.get("horsepower")`.

Save every description to one Markdown text file, at standard level:

```python
spl.session.save("mpg_notes.md")
```

Start again with an empty session:

```python
spl.session.clear()
```

## Settings

`spl.config` holds the settings for the session:

| Setting | Default | What it does |
| --- | --- | --- |
| `level` | `"brief"` | Default description level |
| `autoprint` | `"auto"` | Print each description when it is made. `False` turns it off |
| `hints` | `True` | One tip line on the first result of the session |
| `sig_figs` | `3` | Significant figures for numbers in descriptions |
| `max_items` | `3` | Items named in one sentence before "and N more" |
| `thresholds` | see below | Every band that turns a number into a word |

```python
spl.config.level = "standard"
spl.config.autoprint = False
spl.config.reset()    # back to the defaults
```

The thresholds are listed in [How words are chosen](how-words-are-chosen.md).
