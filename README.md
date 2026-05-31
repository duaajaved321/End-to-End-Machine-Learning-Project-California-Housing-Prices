# End-to-End Machine Learning Project: California Housing Prices

## Project Overview
This repository contains a complete, end-to-end Machine Learning pipeline built to predict median housing prices in California districts. Based on data from the 1990 California census, the objective is to build a regression model that learns from historical data to predict the price of a house given features like location, population, and median income.

This project was developed following the core workflow outlined in Chapter 2 of Aurélien Géron's *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*.

## 🛠️ Tech Stack
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Matplotlib
* **Machine Learning:** Scikit-Learn

---

## 🚀 The Machine Learning Workflow

### 1. Framing the Problem
* **Task:** Supervised Learning
* **Type:** Multiple Regression
* **Performance Measure:** Root Mean Squared Error (RMSE)

### 2. Getting the Data
* Automated the data fetching process using `urllib` and `tarfile` to download and extract the dataset, ensuring full reproducibility.
* Explored raw data structures using Pandas (`.head()`, `.info()`, `.describe()`) to identify missing values, data limits, and data types.

### 3. Creating a Test Set (Preventing Data Snooping)
* **The Golden Rule:** Isolated 20% of the data immediately to ensure the model is evaluated fairly on unseen data.
* **Stratified Sampling:** Discovered that `median_income` is highly predictive of house prices. Implemented `StratifiedShuffleSplit` to ensure the test set perfectly represents the overall population's income distribution, preventing sampling bias.

### 4. Exploratory Data Analysis (EDA) & Visualization
* **Geographic Density:** Created high-density scatter plots mapping latitude and longitude. 
* **Multidimensional Mapping:** Utilized `alpha` blending to reveal density hotspots. Mapped circle size (`s`) to `population` and color mapping (`c`) to `median_house_value`. This visually highlighted the strong correlation between housing prices, ocean proximity, and population density.
* **Correlations:** Calculated Pearson correlation coefficients and generated a scatter matrix to mathematically identify features most predictive of house prices.

### 5. Preparing the Data (Data Pipelines)
Built an automated Scikit-Learn `Pipeline` and `ColumnTransformer` to streamline data preprocessing:
* **Data Cleaning:** Handled missing values in `total_bedrooms` using `SimpleImputer` (median strategy).
* **Categorical Encoding:** Converted the text-based `ocean_proximity` attribute into machine-readable arrays using `OneHotEncoder`.
* **Feature Engineering:** Developed a Custom Scikit-Learn Transformer class (`BaseEstimator`, `TransformerMixin`) to automatically compute highly correlated combination features like `rooms_per_household` and `population_per_household`.
* **Feature Scaling:** Applied `StandardScaler` to standardize all numerical features, ensuring algorithms perform optimally.

### 6. Selecting and Training Models
* Trained multiple baseline models: **Linear Regression**, **Decision Tree Regressor**, and **Random Forest Regressor**.
* **Cross-Validation:** Evaluated models using K-fold Cross-Validation to ensure accurate error estimation and detect overfitting without touching the test set.
* *Result:* The Decision Tree severely overfit the training data, while the Random Forest Regressor provided the strongest baseline performance.

### 7. Fine-Tuning the Model
* **Hyperparameter Tuning:** Utilized `GridSearchCV` to automatically test various combinations of hyperparameters for the Random Forest to find the optimal configuration.
* **Feature Importance:** Extracted and analyzed the relative importance of each feature from the tuned model, identifying which features drove the most predictive power.
* **Final Evaluation:** Evaluated the fully tuned model on the untouched Test Set to estimate the real-world generalization error.

---

## 🧠 Key Concepts Mastered
1. **Automated Pipelines:** Building robust, automated pipelines to clean and transform data without leaking information from the test set.
2. **Data Snooping Bias:** Understanding the critical importance of locking away the test set before any exploration begins to prevent falsely optimistic evaluation scores.
3. **Custom Transformers:** Writing object-oriented Python classes that integrate seamlessly with Scikit-Learn's native API.
4. **Advanced Visualization:** Leveraging matplotlib parameters to uncover complex, multi-variable relationships in geographic data.
5. **Model Evaluation & Tuning:** Systematically evaluating models with Cross-Validation and optimizing them using Grid Search.
