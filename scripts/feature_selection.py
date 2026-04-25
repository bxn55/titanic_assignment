import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
import matplotlib.pyplot as plt
import seaborn as sns

def correlation_analysis(df, threshold=0.85):
    """Find and drop highly correlated features."""
    df_numeric = df.select_dtypes(include=[np.number])
    corr_matrix = df_numeric.corr().abs()
    
    # Select upper triangle of correlation matrix
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    # Find features with correlation greater than threshold
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    
    print(f"Dropping highly correlated features: {to_drop}")
    df_reduced = df.drop(columns=to_drop)
    return df_reduced, to_drop

def get_feature_importance(X, y):
    """Use Random Forest to rank features by importance."""
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    importances = pd.DataFrame({
        'Feature': X.columns,
        'Importance': rf.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    
    return importances

def recursive_feature_elimination(X, y, n_features_to_select=15):
    """Perform RFE to select features."""
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rfe = RFE(estimator=rf, n_features_to_select=n_features_to_select)
    rfe.fit(X, y)
    
    selected_features = X.columns[rfe.support_].tolist()
    return selected_features

def select_features(df, target_col='Survived'):
    """Run all feature selection steps."""
    if target_col not in df.columns:
        return df, []
        
    # Exclude non-numeric or identifier columns before selection
    cols_to_exclude = ['PassengerId', 'Name', 'Ticket', 'Cabin', 'Cabin_Missing']
    df_work = df.drop(columns=[col for col in cols_to_exclude if col in df.columns])
    
    # 1. Correlation Analysis
    df_reduced, dropped_corr = correlation_analysis(df_work)
    
    # Separate X and y
    X = df_reduced.drop(columns=[target_col])
    y = df_reduced[target_col]
    
    # 2. Feature Importance
    importances = get_feature_importance(X, y)
    print("\nTop 10 Feature Importances:")
    print(importances.head(10))
    
    # 3. RFE
    selected_features = recursive_feature_elimination(X, y, n_features_to_select=15)
    print(f"\nSelected features via RFE (top 15): {selected_features}")
    
    # Keep PassengerId for final dataset if needed, but return only selected features
    final_cols = [target_col] + selected_features
    if 'PassengerId' in df.columns:
        final_cols.insert(0, 'PassengerId')
        
    return df[final_cols], selected_features

if __name__ == "__main__":
    try:
        from data_cleaning import clean_data, load_data
        from feature_engineering import engineer_features
        
        train_df = load_data("../data/train.csv")
        cleaned_df = clean_data(train_df)
        engineered_df = engineer_features(cleaned_df)
        
        final_df, selected = select_features(engineered_df)
        final_df.to_csv("../data/train_final.csv", index=False)
        print(f"\nFinal dataset saved to data/train_final.csv with shape {final_df.shape}")
    except FileNotFoundError:
        print("Please run this script from the scripts/ directory.")
