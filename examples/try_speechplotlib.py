"""Try every speechplotlib chart in one run.

Run it from the speechplotlib folder:

    python examples/try_speechplotlib.py > try_output.txt

Each description is printed as plain text. Each drawing is saved as a PNG file in a
folder called drawings, for sighted colleagues. Every description is also saved to
eda_notes.md. The data comes from the repo's datasets folder.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save drawings to files without opening windows
import matplotlib.pyplot as plt  # noqa: E402

import speechplotlib as spl  # noqa: E402
from datasets import load  # noqa: E402

OUT = Path("drawings")


def step(number, title):
    print()
    print(f"Step {number}. {title}")


def save(result, filename):
    OUT.mkdir(exist_ok=True)
    result.figure.savefig(OUT / filename, dpi=120)
    plt.close(result.figure)
    print(f"Drawing saved to {OUT / filename}")


def main():
    penguins, mpg, iris = load("penguins"), load("mpg"), load("iris")
    diamonds, flights = load("diamonds"), load("flights")

    step(1, "Dataset overview")
    penguins.spl.overview(target="species")

    step(2, "Distribution charts")
    save(diamonds.spl.hist("price", plot=True), "01_histogram.png")
    save(penguins.spl.kde("flipper_length_mm", plot=True), "02_density.png")
    save(penguins.spl.box("body_mass_g", by="species", plot=True), "03_box_by_group.png")
    save(iris.spl.violin("petal_length", by="species", plot=True), "04_violin.png")
    save(diamonds.spl.qq("price", plot=True), "05_qq.png")
    save(mpg.spl.ecdf("weight", plot=True), "06_ecdf.png")

    step(3, "Relationship charts")
    save(mpg.spl.scatter("horsepower", "mpg", plot=True), "07_scatter.png")
    save(mpg.spl.regression("weight", "mpg", plot=True), "08_regression.png")
    save(mpg.spl.corr(target="mpg", plot=True), "09_correlation.png")

    step(4, "Category charts")
    save(penguins.spl.bar("island", plot=True), "10_bar.png")
    save(mpg.spl.pie("origin", plot=True), "11_pie.png")

    step(5, "Trend")
    save(flights.spl.line("passengers", x="date", plot=True), "12_line.png")

    step(6, "Model charts")
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X_iris = iris.drop(columns="species")
    save(spl.elbow(X_iris, plot=True), "13_elbow.png")
    save(spl.pca(PCA().fit(StandardScaler().fit_transform(X_iris)), plot=True), "14_pca.png")

    data = penguins.dropna()
    X = data[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, data["sex"], test_size=0.25, random_state=0, stratify=data["sex"])
    forest = RandomForestClassifier(random_state=0).fit(X_train, y_train)
    save(spl.importance(forest, plot=True), "15_importance.png")
    save(spl.roc(y_test, forest.predict_proba(X_test)[:, 1], plot=True), "16_roc.png")

    sample = diamonds.sample(3000, random_state=0)
    features = sample[["carat", "depth", "table"]]
    model = LinearRegression().fit(features, sample["price"])
    save(spl.residuals(sample["price"], model.predict(features), plot=True), "17_residuals.png")

    step(7, "Haptic variables")
    price = spl.var(diamonds, "price")
    print(price)
    print(price.summary())
    print("Median price:", price.median)
    print("Share at or below 5,000:", round(price.share_below(5000), 3))
    price.vs("carat")
    cut = spl.var(diamonds, "cut")
    print(cut.summary())

    step(8, "Follow-up questions on a result")
    h = spl.get("hist:price")
    print(h.explain("skewness"))
    print(h.advice())

    step(9, "The session")
    print(spl.session)
    path = spl.session.save("eda_notes.md")
    print(f"All descriptions saved to {path}")


if __name__ == "__main__":
    main()
