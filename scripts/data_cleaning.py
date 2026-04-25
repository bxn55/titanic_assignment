import pandas as pd
import numpy as np

def load_data(filepath):
    """Load the dataset."""
    return pd.read_csv(filepath)

def handle_missing_values(df):
    """Handle missing values in the dataset."""
    df = df.copy()
    
    # Impute Age with median
    if 'Age' in df.columns:
        df['Age'] = df['Age'].fillna(df['Age'].median())
        
    # Impute Embarked with mode
    if 'Embarked' in df.columns:
        df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
        
    # Create indicator for Cabin missingness (we keep Cabin to extract Deck later)
    if 'Cabin' in df.columns:
        df['Cabin_Missing'] = df['Cabin'].isnull().astype(int)
        
    # Impute Fare with median (especially for test set)
    if 'Fare' in df.columns:
        df['Fare'] = df['Fare'].fillna(df['Fare'].median())
        
    return df

def handle_outliers(df):
    """Cap outliers in numerical columns like Fare and Age."""
    df = df.copy()
    
    # Cap Age at 99th percentile
    if 'Age' in df.columns:
        age_99 = df['Age'].quantile(0.99)
        df.loc[df['Age'] > age_99, 'Age'] = age_99
        
    # Cap Fare at 99th percentile
    if 'Fare' in df.columns:
        fare_99 = df['Fare'].quantile(0.99)
        df.loc[df['Fare'] > fare_99, 'Fare'] = fare_99
        
    return df

def ensure_consistency(df):
    """Fix inconsistencies and remove duplicates."""
    df = df.copy()
    
    # Ensure Sex is lowercase and consistent
    if 'Sex' in df.columns:
        df['Sex'] = df['Sex'].str.lower().str.strip()
        
    # Remove duplicates
    df = df.drop_duplicates()
    
    return df

def clean_data(df):
    """Run all cleaning steps."""
    df = handle_missing_values(df)
    df = handle_outliers(df)
    df = ensure_consistency(df)
    return df

if __name__ == "__main__":
    train_df = load_data("../data/train.csv")
    cleaned_df = clean_data(train_df)
    cleaned_df.to_csv("../data/train_cleaned.csv", index=False)
    print("Cleaned dataset saved to data/train_cleaned.csv")
