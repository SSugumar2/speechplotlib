# Getting started

This page takes you from installing speechplotlib to hearing your first chart description, in VS Code, a terminal or Jupyter.

## 1. Install

speechplotlib needs Python 3.9 or later. Install it from PyPI:

```text
pip install speechplotlib
```

That is enough for every description. Two optional extras add more:

```text
pip install "speechplotlib[plot,ml]"
```

`plot` installs Matplotlib, for `plot=True` drawings. `ml` installs scikit-learn, for fitting k-means in the elbow chart and for the model examples.

### Working with the examples and docs

The example datasets, the demo script and the tests are in the GitHub repository. To use them, clone it and install it with every extra tool, in a virtual environment so nothing touches your other projects. On Windows, in Command Prompt:

```text
git clone https://github.com/SSugumar2/speechplotlib.git
cd speechplotlib
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

In PowerShell, the activate line is `.venv\Scripts\Activate.ps1`. On macOS or Linux it is `source .venv/bin/activate`.

Check it works:

```text
python -m pytest
```

The last line should report every test passed.

## 2. Your first description

```python setup
from datasets import load
penguins = load("penguins")
```

Load data with pandas as usual, import speechplotlib, and ask for a chart through `df.spl`, the same way you would draw one through `df.plot`.

```python
import pandas as pd
import speechplotlib as spl

penguins = pd.read_csv("datasets/penguins.csv")
```

```python run
import speechplotlib as spl
penguins.spl.hist("body_mass_g")
```

The description is printed as plain text, so your screen reader reads it like any other output.

The first result of a session also ends with a one-line tip about follow-up questions. The examples in these docs leave the tip out.

## 3. Ask follow-up questions

Keep the result in a variable to ask more. Nothing is recalculated.

```python run
mass = penguins.spl.hist("body_mass_g")
print(mass.median)
print(mass.n_missing)
mass.detail()
```

`detail()` gives more sentences; `full()` gives everything computed; `explain("term")` explains a term; `advice()` suggests next steps.

## 4. Start with the whole dataset

`overview` describes the whole DataFrame. With `target=`, it also describes the column you want to predict.

```python run
penguins.spl.overview(target="species")
```

## 5. Where you are working makes a small difference

**Jupyter.** Each description is printed once when the cell runs. Typing the variable name again in a later cell, such as `mass`, reads it again. A number such as `mass.median` is shown without `print()`.

**A script run from the terminal.** Descriptions print when each call runs. To hear a number, use `print(mass.median)`. In a script, a line that only names a value prints nothing.

**The Python prompt.** Typing the call shows the description. Assigning it, as in `mass = ...`, shows nothing until you type `mass`.

## 6. Reading long output with NVDA

Long output is easier to read as a file than in a terminal. Send it to a text file, then open the file:

```text
python my_analysis.py > output.txt
```

In VS Code, Alt+F2 opens the Accessible View of the terminal, where you can read the output with the arrow keys. Escape closes it.

You can also save every description from a session to one file:

```python
spl.session.save("notes.md")
```

## 7. Short or long descriptions

Every description comes in three levels: brief, standard and full. Brief is the default. Change it for one call, or for the whole session:

```python
penguins.spl.hist("body_mass_g", level="standard")
spl.config.level = "standard"
```

## 8. Next steps

- [Haptic variables](haptic-variables.md): declare a column once and question it.
- [Charts](charts.md): every chart speechplotlib describes, with examples.
- [Results and the session](results-and-session.md): everything a result can do.
- [How words are chosen](how-words-are-chosen.md): the thresholds behind words such as "highly skewed".
- [Drawings for sighted colleagues](drawings.md): `plot=True` and saving pictures.
