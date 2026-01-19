import pandas as pd

def preprocess(df):
    df = df.drop(columns=['User_ID', 'Full_Name'])
    df['Sex'] = df['Sex'].map({'Male': 1, 'Female': 0})
    df = pd.get_dummies(df, columns=['City'], drop_first=True)
    return df
