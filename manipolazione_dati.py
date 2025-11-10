import pandas as pd
from pandasgui import show

df=pd.read_csv("Data/Credit Risk Prediction.csv")
df.rename(columns={"Will_Default_Next_Month": "target"}, inplace=True)
df_features = df.drop(columns=['target'])
print(df_features.shape)
# Separa solo la colonna 'target'
df_target = df[['target']]

# Salva i due file
df_features.to_csv("Data/features.csv", index=False)
df_target.to_csv("Data/target.csv", index=False)
show(df_features)
#show(df_target)