import pandas as pd

def add_features(df):
    df['Cost_Per_GB'] = df['Monthly_Charge_USD'] / (df['Data_Usage_GB'] + 1)
    df['Usage_Intensity'] = df['Data_Usage_GB'] / (df['Plan_Duration_Months'] + 1)
    df['Is_Long_Term'] = (df['Plan_Duration_Months'] >= 12).astype(int)
    df['Age_Group'] = pd.cut(
        df['User_Age'],
        bins=[17, 25, 35, 50, 70],
        labels=[0, 1, 2, 3]
    ).astype(int)
    return df

def create_target(df):
    df['Happiness_Score'] = (
        0.35 * (1 - df['Cost_Per_GB'] / df['Cost_Per_GB'].max()) +
        0.30 * (df['Data_Usage_GB'] / df['Data_Usage_GB'].max()) +
        0.20 * (1 - df['Monthly_Charge_USD'] / df['Monthly_Charge_USD'].max()) +
        0.15 * (df['Plan_Duration_Months'] / df['Plan_Duration_Months'].max())
    )
    df['Is_Happy'] = (df['Happiness_Score'] > df['Happiness_Score'].median()).astype(int)
    return df.drop(columns=['Happiness_Score'])
