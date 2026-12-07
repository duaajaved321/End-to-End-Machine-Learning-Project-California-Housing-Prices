# California Housing Price Prediction

An end-to-end regression project that uses California census data to predict median house values across different districts. The project follows the practical machine learning workflow from *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* by Aurélien Géron, with a focus on understanding each stage and evaluating models carefully.

## Project Overview

The goal is to predict a district's median house value using information such as median income, housing age, number of rooms, population, location, and ocean proximity.

This notebook covers the full workflow, from loading and exploring the data to preprocessing, model comparison, hyperparameter tuning, and evaluation on a held-out test set.

## Tools and Libraries

- **Python**
- **Pandas and NumPy** — data handling and numerical operations
- **Matplotlib** — data visualization
- **Scikit-learn** — preprocessing, model training, cross-validation, and hyperparameter tuning
- **SciPy** — confidence interval calculation

## What I Worked On

### 1. Data loading and exploration
- Downloaded and extracted the California housing dataset programmatically.
- Reviewed data types, summary statistics, and missing values.
- Explored the distribution of housing values and relationships between features.

### 2. Exploratory data analysis
- Visualized housing locations using latitude and longitude.
- Used population and house-value information to explore geographic patterns.
- Examined feature correlations to understand which variables may help predict house prices.

### 3. Train-test split
- Set aside a test set before model training to keep final evaluation separate from model development.
- Used stratified sampling based on median income to maintain a representative income distribution across training and test sets.

### 4. Data preprocessing
Built a Scikit-learn preprocessing pipeline to make data preparation consistent:
- Filled missing numerical values using `SimpleImputer`.
- Encoded the categorical `ocean_proximity` feature with `OneHotEncoder`.
- Created additional features, including rooms per household, population per household, and bedrooms per room, using a custom transformer.
- Scaled numerical features with `StandardScaler`.
- Combined transformations with `Pipeline` and `ColumnTransformer`.

### 5. Model training and comparison
Trained and compared three regression models:
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Used 10-fold cross-validation with Root Mean Squared Error (RMSE) to compare model performance across different training folds. This helped identify overfitting that was not obvious from training error alone.

### 6. Hyperparameter tuning
- Used `GridSearchCV` with 5-fold cross-validation to search for better Random Forest settings.
- Selected the best configuration from the parameter search: `n_estimators=30` and `max_features=6`.
- Reviewed feature importances to understand which inputs contributed most to the model's predictions.

### 7. Final test-set evaluation
Applied the selected model and preprocessing pipeline to the held-out test set. The notebook calculates the final RMSE and a 95% confidence interval for the test error.

## Model Evaluation

RMSE is the main evaluation metric in this regression project. It measures prediction error in the same units as the target variable (US dollars). Lower RMSE indicates better predictive performance.

### 10-fold cross-validation results

| Model | Mean RMSE | Standard Deviation |
|---|---:|---:|
| Linear Regression | $69,104.08 | $2,880.33 |
| Decision Tree Regressor | $71,432.52 | $2,696.68 |
| Random Forest Regressor | **$50,342.47** | **$2,252.98** |

The Random Forest achieved the lowest average cross-validation RMSE among the three models, making it the strongest model in this comparison.

### Hyperparameter search
The best configuration found by `GridSearchCV` was:
- `n_estimators = 30`
- `max_features = 6`

The notebook's recorded 95% confidence interval for the test RMSE is approximately **$46,651.31 to $50,487.78**.

> Note: The notebook calculates `final_rmse`, but its numeric output is not saved in the notebook. The confidence interval is reported here as recorded, rather than presenting an unverified single test RMSE.

## Key Takeaways

Through this project, I practiced:
- Building a repeatable preprocessing workflow with Scikit-learn pipelines.
- Using stratified sampling to create a representative test set.
- Creating custom features and transformers.
- Comparing regression models using cross-validation.
- Identifying overfitting by comparing training performance with validation performance.
- Tuning model hyperparameters with GridSearchCV.
- Using feature importance to interpret a trained model.
- Keeping the final test set separate for a more reliable performance estimate.

## Repository Contents

```text
End-to-End-Machine-Learning-Project-California-Housing-Prices/
├── End_to_End_Machine_Learning_Project.ipynb
└── README.md
```

## How to Run

1. Clone this repository:
   ```bash
   git clone https://github.com/duaajaved321/End-to-End-Machine-Learning-Project-California-Housing-Prices.git
   ```
2. Open `End_to_End_Machine_Learning_Project.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
3. Install the required libraries if they are not already available:
   ```bash
   pip install pandas numpy matplotlib scikit-learn scipy
   ```
4. Run the notebook cells in order. The notebook downloads and prepares the dataset as part of the workflow.

## Learning Reference

This project was completed as hands-on practice while studying *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* by Aurélien Géron.

The implementation helped me understand how the stages of a practical machine learning workflow fit together, from data preparation through model evaluation.