# Modular ML Pipeline for Classification & Regression

**Author:** Mohamed Mazen
A comprehensive, interactive machine learning pipeline that automates the complete ML workflow from data import to model evaluation for both classification and regression tasks.

## Overview

This modular pipeline provides an end-to-end solution for building, training, and evaluating machine learning models with a focus on data quality, preprocessing, and comparative analysis. The pipeline is designed to be user-friendly with interactive prompts that guide you through each step of the ML workflow.

## Key Features

### 🔍 Data Analysis & Visualization
- **Automated missing value detection and visualization** with horizontal bar charts
- **Outlier detection** using IQR method with boxplots and distribution histograms
- **Correlation heatmaps** for feature relationship analysis
- **Statistical summaries** including skewness detection

### 🛠️ Data Preprocessing
- Smart handling of columns with >50% missing values (automatic removal)
- Intelligent imputation strategies:
  - Numerical features: Median imputation
  - Categorical features: 'Unknown' category assignment
- Automatic one-hot encoding for categorical variables
- Robust handling of target variable missing values

### 📊 Outlier Management
Three flexible strategies:
- **Keep**: Retain all outliers
- **Remove**: Filter outliers using IQR method
- **Log Transform**: Apply logarithmic transformation for skewed distributions

### 🤖 Model Support

#### Regression Models
- Linear Regression
- Polynomial Regression (degree 2)
- K-Nearest Neighbors Regressor
- Decision Tree Regressor
- Random Forest Regressor

#### Classification Models
- Logistic Regression
- Support Vector Machine (SVM)
- K-Nearest Neighbors Classifier
- Decision Tree Classifier
- Random Forest Classifier

### 📈 Model Evaluation

#### Regression Metrics
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score
- Comparative visualizations across all models

#### Classification Metrics
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion matrices with heatmap visualizations
- Support for both binary and multi-class classification

### ⚖️ Scaled vs Unscaled Comparison
- Train models on both scaled and unscaled data
- Side-by-side performance comparison
- Automated visualization of scaling impact

## Usage

### Quick Start

1. **Open the Jupyter Notebook:**
```bash
jupyter notebook Modular_ML_Pipeline_for_Classification_Regression.ipynb
```

2. **Run all cells** to load the functions

3. **Execute the main pipeline:**
```python
mainPipeline()
```

### Interactive Workflow

The pipeline will guide you through these steps:

#### Step 1: Data Import
```
Enter your CSV filepath: data/your_dataset.csv
Enter your target variable: target_column_name
```
The pipeline automatically detects whether it's a regression or classification task.

#### Step 2: Missing Value Analysis
Automatically analyzes and visualizes missing values in your dataset.

#### Step 3: Outlier Detection
```
Detect outliers? (yes/no): yes
```
View outlier statistics, boxplots, and distribution histograms.

#### Step 4: Outlier Handling
```
Handle outliers? (keep/remove/log): remove
```
Choose your preferred outlier handling strategy.

#### Step 5: Model Selection
```
Enter model keywords for regression (e.g., linear knn tree forest): linear tree forest
```
Select models using keywords:
- **Regression:** `linear`, `polynomial`/`poly`, `knn`, `tree`/`decision`, `forest`/`random`
- **Classification:** `logistic`, `svm`, `knn`, `tree`/`decision`, `forest`/`random`

#### Step 6: Scaling Comparison
```
Compare scaled vs unscaled data? (yes/no): yes
```
Compare model performance with and without feature scaling.

## Pipeline Components

### 1. Data Import (`importDataset`)
- Reads CSV files
- Automatically detects task type (regression/classification)
- Provides dataset shape and preview

### 2. Missing Value Analysis (`analyzeMissingValues`)
- Calculates missing value percentages
- Creates horizontal bar chart visualization
- Returns detailed missing value DataFrame

### 3. Data Preprocessing (`preprocessing`)
- Drops columns with >50% missing values
- Separates numerical and categorical features
- Applies appropriate imputation strategies
- One-hot encodes categorical variables
- Handles target variable missing values

### 4. Outlier Detection (`detectOutliers`)
- Calculates statistical measures (mean, median, std dev, skewness)
- Uses IQR method to identify outliers
- Generates boxplot and histogram visualizations

### 5. Correlation Heatmap (`showCorrelationHeatmap`)
- Displays correlation matrix for numerical features
- Limits to top 15 features for clarity
- Uses color-coded heatmap

### 6. Outlier Handling (`handleOutliers`)
- **Keep:** No modification
- **Remove:** Filters data using IQR bounds
- **Log:** Applies logarithmic transformation

### 7. Data Splitting (`dataSplit`)
- 80-20 train-test split
- Random state fixed at 42 for reproducibility

### 8. Feature Scaling (`featureScale`)
- StandardScaler (z-score normalization)
- Preserves column names in DataFrames

### 9. Model Selection (`selectModels`)
- Keyword-based model selection
- Returns dictionary of model instances

### 10. Model Training (`trainModels`)
- Special handling for Polynomial Regression
- Trains all selected models
- Returns predictions and actual values

### 11. Model Evaluation (`evaluate`)
- Task-specific metric calculation
- Handles binary and multi-class classification
- Returns comprehensive evaluation dictionary

### 12. Results Display (`displayResults`)
- Prints formatted metrics table
- Generates visualization:
  - **Regression:** MAE, RMSE, R² bar charts
  - **Classification:** Confusion matrix heatmaps

### 13. Scaled vs Unscaled Comparison (`compareScaledVsUnscaled`)
- Trains models on both data versions
- Displays side-by-side comparison
- Generates comparative visualizations

## Example Usage

### Regression Example
```python
# The pipeline will guide you interactively
mainPipeline()

# Example inputs:
# File: housing_prices.csv
# Target: price
# Task detected: regression
# Outlier handling: log
# Models: linear polynomial forest
# Compare scaling: yes
```

### Classification Example
```python
mainPipeline()

# Example inputs:
# File: customer_churn.csv
# Target: churn
# Task detected: classification
# Outlier handling: keep
# Models: logistic tree forest svm
# Compare scaling: yes
```

## Visualizations

The pipeline generates multiple visualizations:

1. **Missing Values Bar Chart** - Horizontal bars showing missing percentage per column
2. **Outlier Detection Charts** - Boxplot and histogram for target variable
3. **Correlation Heatmap** - Feature correlation matrix
4. **Regression Metrics Comparison** - MAE, RMSE, and R² bar charts
5. **Classification Confusion Matrices** - Heatmap for each model
6. **Scaling Comparison Charts** - Side-by-side performance comparison

## Model Performance Metrics

### Regression
- **MAE (Mean Absolute Error):** Lower is better - average prediction error
- **RMSE (Root Mean Squared Error):** Lower is better - penalizes large errors
- **R² Score:** Higher is better (max 1.0) - proportion of variance explained

### Classification
- **Accuracy:** Overall correct predictions
- **Precision:** True positives / (True positives + False positives)
- **Recall:** True positives / (True positives + False negatives)
- **F1 Score:** Harmonic mean of precision and recall
- **Confusion Matrix:** Visual breakdown of predictions

## Best Practices

1. **Missing Values:** Review the missing value analysis before proceeding
2. **Outliers:** Consider your domain - financial data might need different handling than sensor data
3. **Feature Scaling:** Always compare scaled vs unscaled for distance-based algorithms (KNN, SVM)
4. **Model Selection:** Start with simple models (Linear/Logistic) before trying complex ones
5. **Imbalanced Data:** For classification, check class distribution in confusion matrices

## Technical Details

### Random State
- Fixed at `42` for train-test split and tree-based models
- Ensures reproducibility across runs

### Polynomial Features
- Degree 2 polynomial transformation
- Applied only to Polynomial Regression model

### One-Hot Encoding
- `drop_first=True` to avoid multicollinearity
- Automatically handles categorical variables

### Classification Metrics
- Binary classification: Standard precision/recall/F1
- Multi-class: Weighted averaging with `zero_division=0`

## Troubleshooting

### Common Issues

**Issue:** "Cannot apply log transformation (values <= 0 detected)"  
**Solution:** Choose 'remove' or 'keep' for outlier handling

**Issue:** "No valid models selected"  
**Solution:** Check your model keywords - use: linear, polynomial, knn, tree, forest, logistic, svm

**Issue:** "File not found"  
**Solution:** Provide full path to CSV file or ensure file is in current directory

**Issue:** High missing values in results  
**Solution:** Consider removing features with >50% missing values manually

## Acknowledgments

Built with:
- **scikit-learn** - Machine learning algorithms
- **pandas** - Data manipulation
- **matplotlib & seaborn** - Visualizations
- **NumPy** - Numerical computing
