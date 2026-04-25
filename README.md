# Titanic Dataset Analysis - Assignment 2

## Brief Description
This project builds a data preparation pipeline for predicting Titanic survival. It performs data cleaning, feature engineering, and feature selection on the classic Titanic dataset, modularized into reusable Python scripts and demonstrated in a Jupyter Notebook.

## Project Structure
```text
titanic_assignment/
├── data/
│   ├── train.csv                 # Raw training data
│   ├── test.csv                  # Raw testing data
│   ├── train_cleaned.csv         # Data after cleaning step
│   ├── train_engineered.csv      # Data after feature engineering step
│   └── train_final.csv           # Final dataset with selected features
├── notebooks/
│   └── Titanic_Feature_Engineering.ipynb # Exploratory notebook
├── scripts/
│   ├── data_cleaning.py          # Data cleaning functions
│   ├── feature_engineering.py    # Feature engineering functions
│   └── feature_selection.py      # Feature selection functions
├── README.md
└── requirements.txt              # Project dependencies
```

## Instructions to Run
1. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. **Explore via Jupyter Notebook**:
   Navigate to the `notebooks/` directory and start Jupyter:
   ```bash
   jupyter notebook Titanic_Feature_Engineering.ipynb
   ```
3. **Run via Python Scripts**:
   You can execute the pipeline sequentially by running the scripts from the `scripts/` directory:
   ```bash
   cd scripts
   python data_cleaning.py
   python feature_engineering.py
   python feature_selection.py
   ```

## Approach
Our approach separates the data preparation lifecycle into three distinct, modular parts: Data Cleaning, Feature Engineering, and Feature Selection. The process was first explored and verified in a Jupyter Notebook, then refactored into production-ready Python modules.

## Data Cleaning Decisions
1. **Missing Values**:
   - `Age`: Imputed with the median value to avoid skewing the distribution with outliers.
   - `Embarked`: Imputed with the mode.
   - `Cabin`: Dropped the raw feature later but retained it initially to create a `Cabin_Missing` indicator and extract `Deck` information.
   - `Fare`: Imputed with median.
2. **Outlier Handling**:
   - `Fare` and `Age`: Capped at the 99th percentile to minimize the impact of extreme outliers.
3. **Consistency**:
   - `Sex`: Standardized to lowercase and stripped whitespace.
   - Duplicates: Dropped identical rows.

## Features Engineered
- **`FamilySize`**: Sum of `SibSp` (Siblings/Spouses), `Parch` (Parents/Children), and 1 (self).
- **`IsAlone`**: Binary indicator (1 if `FamilySize == 1`, else 0).
- **`Title`**: Extracted from the `Name` attribute (e.g., Mr, Mrs, Miss, Rare).
- **`Deck`**: Extracted from the first letter of the `Cabin` attribute.
- **`AgeGroup`**: Binned continuous `Age` into categorical groups (Child, Teen, Adult, Senior).
- **`FarePerPerson`**: Calculated as `Fare / FamilySize`.
- **Interactions**: Created `Pclass_Fare_Interaction` (`Pclass` × `Fare`).
- **Transformations**: Log-transformed highly skewed features like `Fare` and `FarePerPerson`. Standardized numerical features.
- **Encoding**: Applied One-Hot Encoding to nominal variables (Sex, Embarked, Title, Deck, AgeGroup).

## Key Observations and Findings
1. **Feature Importance**: Using a Random Forest classifier, we observed that `Sex_male`, `Title_Mr`, `FarePerPerson`, and `Age` are historically the strongest predictors of survival.
2. **Title Extraction**: Grouping passengers by their titles yielded significant predictive power, effectively capturing social status, age, and gender context that the raw fields alone could not.
3. **Correlation Analysis**: We successfully reduced multicollinearity by identifying and dropping highly correlated engineered features, streamlining the final dataset for machine learning models.

