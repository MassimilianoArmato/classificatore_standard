import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from pandasgui import show

X = pd.read_csv("Data/features.csv")
y = pd.read_csv("Data/target.csv")


X.drop(['Client_ID'], axis=1, inplace=True)
X.fillna(0, inplace=True)

# 🔹 Feature engineering
months = ['Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep']

X['Total_Delays'] = X[[f'Repay_{m}' for m in months]].gt(0).sum(axis=1)
X['Avg_Payment_Ratio'] = X[[f'PaidAmt_{m}' for m in months]].sum(axis=1) / \
                            X[[f'BillAmt_{m}' for m in months]].sum(axis=1).replace(0, 1)
X['Payment_Consistency'] = X[[f'PaidAmt_{m}' for m in months]].std(axis=1)
X['Credit_Utilization'] = X[[f'BillAmt_{m}' for m in months]].mean(axis=1) / \
                             X['Credit_Limit'].replace(0, 1)


# 🔹 Identificazione colonne
cat_cols = ['Gender_Code', 'Education_Level', 'Marital_Status']
num_cols = [col for col in X.columns if col not in cat_cols]

# 🔹 Preprocessing pipeline
preprocess = ColumnTransformer([
    ('scale', StandardScaler(), num_cols),
    ('encode', OneHotEncoder(drop='first'), cat_cols)
])

# 🔹 Applica trasformazioni
X_processed = preprocess.fit_transform(X)

raw_feature_names = preprocess.get_feature_names_out()
feature_names = [name.split("__")[1] for name in raw_feature_names]


# 🔹 Split stratificato
X_train, X_temp, y_train, y_temp = train_test_split(X_processed, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)



pd.DataFrame(X_train, columns=feature_names).to_csv("preprocessing/X_train.csv", index=False)
pd.DataFrame(X_val, columns=feature_names).to_csv("preprocessing/X_val.csv", index=False)
pd.DataFrame(X_test, columns=feature_names).to_csv("preprocessing/X_test.csv", index=False)
y_train.to_csv("preprocessing/y_train.csv", index=False)
y_val.to_csv("preprocessing/y_val.csv", index=False)
y_test.to_csv("preprocessing/y_test.csv", index=False)
