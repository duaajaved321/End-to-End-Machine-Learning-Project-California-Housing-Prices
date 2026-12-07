# California Housing Price Prediction

An end-to-end machine learning project that predicts median house values across California districts using census data. I completed this project as hands-on practice while studying *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* by Aurélien Géron.

## Project at a Glance

| Item | Details |
|---|---|
| Problem type | Supervised learning — regression |
| Dataset | California Housing (1990 census) |
| Target | `median_house_value` |
| Models | Linear Regression, Decision Tree, Random Forest |
| Main evaluation metric | Root Mean Squared Error (RMSE) |
| Best model in cross-validation | Random Forest Regressor |

## Machine Learning Workflow

The diagram below summarizes the steps followed in the notebook.

```mermaid
flowchart TD
    A[Download California Housing data] --> B[Explore and understand data]
    B --> C[Create train and test sets]
    C --> D[Explore training data]
    D --> E[Build preprocessing pipeline]
    E --> F[Train regression models]
    F --> G[Compare with 10-fold cross-validation]
    G --> H[ Tune Random Forest with GridSearchCV ]
    H --> I[Review feature importance]
    I --> J[Evaluate selected model on held-out test set]
    J --> K[Calculate RMSE and 95% confidence interval]
```

## Project Mind Map

```mermaid
mindmap
  root((California Housing Prediction))
    Data understanding
      Data download
      Data inspection
      Exploratory analysis
      Correlation analysis
    Data preparation
      Stratified train-test split
      Missing value imputation
      One-hot encoding
      Feature engineering
      Feature scaling
      Scikit-learn Pipeline
    Model development
      Linear Regression
      Decision Tree
      Random Forest
    Evaluation
      RMSE
      10-fold cross-validation
      Overfitting check
      95% confidence interval
    Optimization
      GridSearchCV
      Feature importance
```

## What I Implemented

### 1. Data loading and exploration
- Downloaded and extracted the California Housing dataset programmatically.
- Inspected data types, summary statistics, and missing values.
- Explored housing prices, geographic patterns, and relationships between features.

### 2. Exploratory data analysis
- Created geographic visualizations using latitude and longitude.
- Used population and house-value information to explore location-based patterns.
- Examined correlations to understand which features may help predict house prices.

### 3. Train-test split
- Set aside a test set before model development to keep final evaluation separate.
- Used `StratifiedShuffleSplit` based on median-income categories to maintain a representative income distribution.

### 4. Data preprocessing and feature engineering
Built a reusable Scikit-learn preprocessing workflow:
- Used `SimpleImputer` to fill missing numerical values.
- Applied `OneHotEncoder` to the `ocean_proximity` category.
- Created custom features: rooms per household, population per household, and bedrooms per room.
- Used `StandardScaler` to scale numerical features.
- Combined transformations with `Pipeline` and `ColumnTransformer`.

### 5. Model training and validation
Trained three regression models and compared them using 10-fold cross-validation. Cross-validation provides a more reliable comparison than checking training error alone and helped reveal the Decision Tree's overfitting.

### 6. Hyperparameter tuning
Used `GridSearchCV` with 5-fold cross-validation to search Random Forest configurations. The best configuration found was `n_estimators=30` and `max_features=6`.

### 7. Final test evaluation
Applied the selected estimator to the held-out test set. The notebook calculates the final test RMSE and a 95% confidence interval for the RMSE.

## Model Evaluation

RMSE measures prediction error in the same units as the target variable (US dollars). A lower RMSE indicates smaller prediction errors.

### 10-fold cross-validation comparison

| Model | Mean RMSE (USD) | Standard deviation (USD) |
|---|---:|---:|
| Linear Regression | 69,104.08 | 2,880.33 |
| Decision Tree Regressor | 71,432.52 | 2,696.68 |
| **Random Forest Regressor** | **50,342.47** | **2,252.98** |

**What this shows:** Random Forest achieved the lowest mean RMSE in this comparison. Its average cross-validation error was lower than both Linear Regression and Decision Tree.

### Hyperparameter tuning result

| Search setting | Selected value |
|---|---:|
| Cross-validation folds | 5 |
| `n_estimators` | 30 |
| `max_features` | 6 |
| Scoring metric | Negative Mean Squared Error (converted to RMSE for reporting) |

### Most important features

The following values are taken from the feature-importance output of the best Random Forest estimator.

| Feature | Importance |
|---|---:|
| `median_income` | 33.23% |
| `INLAND` (ocean proximity category) | 15.70% |
| `pop_per_hhold` | 10.67% |
| `bedrooms_per_room` | 7.71% |
| `longitude` | 6.80% |
| `rooms_per_hhold` | 6.44% |
| `latitude` | 5.90% |
| `housing_median_age` | 4.26% |

Median income was the most influential feature in the fitted model, followed by the inland location category and population per household.

### Held-out test-set confidence interval

The notebook records a 95% confidence interval of approximately **$46,651.31–$50,487.78** for the test RMSE.

> **Reproducibility note:** The notebook calculates `final_rmse`, but the scalar result is not saved as a cell output. The confidence interval above is the recorded output; I have not presented its midpoint as the exact test RMSE.

## Key Concepts Practiced

- Regression and supervised learning
- Exploratory data analysis and correlation analysis
- Stratified sampling and avoiding data leakage
- Missing-value imputation and categorical encoding
- Feature engineering and custom Scikit-learn transformers
- Preprocessing pipelines with `Pipeline` and `ColumnTransformer`
- Model comparison with cross-validation
- Overfitting detection
- Hyperparameter optimization with `GridSearchCV`
- Feature importance and regression evaluation

## Tech Stack

| Tool | Use |
|---|---|
| Python | Project implementation |
| Pandas, NumPy | Data manipulation and numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Preprocessing, models, validation, and tuning |
| SciPy | Confidence interval calculation |

## Repository Structure

```text
End-to-End-Machine-Learning-Project-California-Housing-Prices/
├── End_to_End_Machine_Learning_Project.ipynb
└── README.md
```

## Run the Notebook

1. Clone the repository:
   ```bash
   git clone https://github.com/duaajaved321/End-to-End-Machine-Learning-Project-California-Housing-Prices.git
   ```
2. Open `End_to_End_Machine_Learning_Project.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
3. Install the required libraries:
   ```bash
   pip install pandas numpy matplotlib scikit-learn scipy
   ```
4. Run the notebook cells in order. The dataset is downloaded as part of the notebook workflow.

## Learning Reference

*Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* by Aurélien Géron.

This project was a practical exercise in applying the end-to-end machine learning workflow, understanding model evaluation, and using Scikit-learn tools to build and compare regression models.