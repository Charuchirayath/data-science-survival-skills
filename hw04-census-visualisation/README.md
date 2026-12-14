# HW 4: Data visualisation

**Task.** Visualise the census income dataset (16,281 respondents) with three plots that each suit their data type.

![Census income visualisations](figures/census_visualisation.png)

- **(A) Age, horizontal histogram with a density curve.** Shows the age distribution clearly, including its skew towards younger respondents.
- **(B) Relationship status, donut chart.** Shows proportions of a single categorical variable; the ring makes the segments easier to compare than a full pie.
- **(C) Education by salary bracket, horizontal grouped bars.** With 16 education levels, horizontal bars keep the labels readable, and the levels are sorted by years of education. The share of respondents earning above 50K rises from under 10% without a high-school diploma to 41% with a Bachelor's degree, and becomes the majority only from a Master's degree (54%) upwards.

## Run

```bash
python hw04-census-visualisation/hw04_census.py
```

Needs `data/census_income_dataset.csv` (see [data/README.md](../data/README.md)).
