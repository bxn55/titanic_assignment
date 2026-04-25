import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def extract_title(name):
    """Extract title from name."""
    if pd.isna(name):
        return 'Unknown'
    # The title is usually between a comma and a period
    title = name.split(',')[1].split('.')[0].strip()
    
    # Group rare titles
    rare_titles = ['Lady', 'Countess','Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona']
    if title in rare_titles:
        return 'Rare'
    elif title in ['Mlle', 'Ms']:
        return 'Miss'
    elif title == 'Mme':
        return 'Mrs'
    return title

def extract_deck(cabin):
    """Extract deck from Cabin."""
    if pd.isna(cabin):
        return 'Unknown'
    return str(cabin)[0]

def create_derived_features(df):
    """Create all required derived features."""
    df = df.copy()
    
    # FamilySize
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # IsAlone
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    # Title extraction
    if 'Name' in df.columns:
        df['Title'] = df['Name'].apply(extract_title)
        
    # Deck extraction
    if 'Cabin' in df.columns:
        df['Deck'] = df['Cabin'].apply(extract_deck)
        
    # Age groups
    if 'Age' in df.columns:
        bins = [0, 12, 18, 60, 120]
        labels = ['Child', 'Teen', 'Adult', 'Senior']
        df['AgeGroup'] = pd.cut(df['Age'], bins=bins, labels=labels, right=False)
        
    # Fare per person
    if 'Fare' in df.columns and 'FamilySize' in df.columns:
        df['FarePerPerson'] = df['Fare'] / df['FamilySize']
        
    return df

def create_interaction_features(df):
    """Create interaction features."""
    df = df.copy()
    if 'Pclass' in df.columns and 'Fare' in df.columns:
        df['Pclass_Fare_Interaction'] = df['Pclass'] * df['Fare']
    return df

def encode_categorical(df):
    """One-hot encode nominal features."""
    df = df.copy()
    
    categorical_cols = ['Sex', 'Embarked', 'Title', 'Deck', 'AgeGroup']
    cols_to_encode = [col for col in categorical_cols if col in df.columns]
    
    df = pd.get_dummies(df, columns=cols_to_encode, drop_first=True)
    return df

def transform_features(df):
    """Apply log transformations and scaling."""
    df = df.copy()
    
    # Log transform skewed features (add 1 to avoid log(0))
    skewed_cols = ['Fare', 'FarePerPerson', 'Pclass_Fare_Interaction']
    for col in skewed_cols:
        if col in df.columns:
            df[f'Log_{col}'] = np.log1p(df[col])
            
    # Standardize/Scale features
    numerical_cols = ['Age', 'SibSp', 'Parch', 'FamilySize'] + [f'Log_{col}' for col in skewed_cols if f'Log_{col}' in df.columns]
    cols_to_scale = [col for col in numerical_cols if col in df.columns]
    
    if cols_to_scale:
        scaler = StandardScaler()
        df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
        
    return df

def engineer_features(df):
    """Run all feature engineering steps."""
    df = create_derived_features(df)
    df = create_interaction_features(df)
    df = encode_categorical(df)
    df = transform_features(df)
    return df

if __name__ == "__main__":
    # Test the script if run directly
    try:
        from data_cleaning import clean_data, load_data
        train_df = load_data("../data/train.csv")
        cleaned_df = clean_data(train_df)
        engineered_df = engineer_features(cleaned_df)
        engineered_df.to_csv("../data/train_engineered.csv", index=False)
        print(f"Engineered dataset saved to data/train_engineered.csv with shape {engineered_df.shape}")
    except FileNotFoundError:
        print("Please run this script from the scripts/ directory.")
