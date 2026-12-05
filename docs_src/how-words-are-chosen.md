# How words are chosen

Words such as "highly right-skewed" or "strong relationship" come from fixed bands, not from guesswork. Every band lives in one table, `spl.config.thresholds`. The number is always said next to the word, so you can judge it yourself.

`explain()` on any result reads out the band it used.

## Changing a band

```python
import speechplotlib as spl

spl.config.thresholds["skewness"]["high"] = 1.2
spl.config.thresholds["outlier_iqr"] = 3.0
spl.config.reset()    # back to the defaults
```

## The main bands

| Measure | Bands and words | Basis |
| --- | --- | --- |
| Correlation, size of r | 0.8 or more very strong; 0.6 strong; 0.4 moderate; 0.2 weak; below 0.2 very weak | Evans (1996) |
| Skewness, size | below 0.5 roughly symmetric; 0.5 to 1 moderately skewed; 1 or more highly skewed | Bulmer's convention |
| Excess kurtosis | below minus 1 light tails; up to 1 close to normal; above 1 heavy; above 3 very heavy | Rule of thumb |
| Outliers | beyond 1.5 IQR from the quartiles; beyond 3 IQR extreme | Tukey fences |
| Normality | Shapiro-Wilk up to 5,000 values, D'Agostino-Pearson above; p below 0.05 departs from normal | Standard tests |
| Regression R-squared | below 0.3 weak; 0.3 to 0.7 moderate; 0.7 or more strong | Rule of thumb; depends on the field |
| ROC AUC | 0.9 outstanding; 0.8 excellent; 0.7 acceptable; 0.5 weak; below 0.5 worse than chance | Hosmer and Lemeshow |
| Missing values per column | below 5% low; up to 30% moderate; above 30% high | Rule of thumb |
| Class balance | smallest class below 20% imbalanced; below 5% severely imbalanced | Rule of thumb |
| Elbow | Kneedle method; within 5% of the best counts as a tie | Satopaa and others (2011) |
| Trend | Mann-Kendall p below 0.05, with Sen's slope | Standard tests |
| Seasonality | autocorrelation of 0.5 or more at the seasonal lag | Rule of thumb |

Rules of thumb are common starting points, not laws. Change them to fit your field.

## Every threshold and its current value

This table is generated from the library itself, so it always matches the code.

```python table
import speechplotlib as spl

def show(v):
    if isinstance(v, dict):
        return "; ".join(f"{k} {w}" for k, w in v.items())
    if isinstance(v, list):
        return "; ".join(f"{w} from {k}" if isinstance(w, str) else str(w) for item in v for k, w in [item] if True) if v and isinstance(v[0], tuple) else ", ".join(str(x) for x in v)
    return str(v)

print("| Name | Value |")
print("| --- | --- |")
for name, value in spl.config.thresholds.items():
    print(f"| `{name}` | {show(value)} |")
```
