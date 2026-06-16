# HW7: Multiple Linear Regression Workflow

This project implements a CRISP-DM style multiple linear regression workflow with automated feature selection, model evaluation, and result visualization.

The main workflow uses the California Housing dataset and compares multiple feature-selection strategies to find both the best-performing model and a simpler "sweet spot" model.

## Project Highlights

- Data preparation with missing-value imputation, scaling, and one-hot encoding
- 80/20 train-test split with `random_state=42`
- Multiple linear regression modeling with stepwise feature-count evaluation
- Comparison of 11 feature-selection methods
- Sweet-spot selection based on retaining at least 98% of the best frontier R-squared score
- Generated summary CSV files and diagnostic charts
- Original Boston Housing scripts retained as reference material

## Feature-Selection Methods

The workflow compares these methods:

1. Pearson correlation
2. Spearman correlation
3. F-test regression
4. Mutual information
5. Recursive feature elimination
6. Sequential forward selection
7. Sequential backward selection
8. Lasso L1 coefficients
9. Random forest feature importance
10. Hill climbing
11. Genetic algorithm

## Current Results

For the California Housing workflow:

| Metric | Sweet Spot | Absolute Best |
|---|---:|---:|
| Feature count | 7 | 8 |
| Method | Lasso (L1) | Mutual information |
| Test R-squared | 0.6195 | 0.6295 |
| Test RMSE | 70,615 | 69,674 |
| Best performance retained | 98.4% | 100% |

Sweet-spot selected features:

```text
median_income
latitude
longitude
population
total_bedrooms
ocean_proximity_INLAND
households
```

## Results Charts

### Feature Selection Performance

![Feature selection performance all-in-one](./feature_selection_performance_allinone.png)

### Feature Selection Performance with Hill Climbing and Genetic Algorithm

![Feature selection performance with hill climbing and genetic algorithm](./california_housing_results/feature_selection_performance_hillclimbing_ga.png)

## Repository Structure

```text
.
|-- run_workflow.py
|-- solve_linear_regression_crispdm.py
|-- solve_linear_regression_feature_selection.py
|-- solve_linear_regression_dashboard.py
|-- plot_linear_regression_allinone.py
|-- data/
|   `-- california_housing.csv
|-- california_housing_results/
|   |-- feature_selection_summary.csv
|   |-- sweet_spot_summary.csv
|   |-- best_model_diagnostics.png
|   `-- feature_selection_performance_allinone.png
|-- boston_housing.csv
|-- workflow.md
|-- workflow.png
`-- README.md
```

## Setup

Install the required Python packages:

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn joblib streamlit altair
```

## Run the Main Workflow

```bash
python run_workflow.py
```

Primary outputs are written to:

```text
california_housing_results/
```

## Run the Streamlit Dashboard

The dashboard script is based on the original Boston Housing teaching workflow.

```bash
streamlit run solve_linear_regression_dashboard.py
```

On Windows, you can also run:

```text
run_dashboard.bat
```

## Generated Outputs

- `california_housing_results/feature_selection_summary.csv`
- `california_housing_results/sweet_spot_summary.csv`
- `california_housing_results/feature_selection_performance_allinone.png`
- `california_housing_results/best_model_diagnostics.png`
- `california_housing_results/feature_selection_summary_hillclimbing_ga.csv`
- `california_housing_results/sweet_spot_summary_hillclimbing_ga.csv`
- `california_housing_results/feature_selection_performance_hillclimbing_ga.png`

## Notes

- Linear regression assumes mostly linear relationships and may not capture complex interactions.
- California Housing target values are capped, which affects residual behavior.
- Sweet-spot results depend on the train-test split, random seed, and 98% threshold.
- Feature-selection rankings describe predictive usefulness, not causation.
