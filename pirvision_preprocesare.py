import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# -------------------------------
# 1. Citire date
# -------------------------------
df_train = pd.read_csv("pirvision_office_train.csv")
df_test = pd.read_csv("pirvision_office_test.csv")

# -------------------------------
# 2. Selectare coloane relevante
# -------------------------------
obs_cols = [f'OBS_{i}' for i in range(1, 58)]
temp_cols = ['Temp (F)', 'Temp (C)']
target = 'Class'

# Eliminăm coloanele non-numerice care nu pot fi folosite de modele
cols_to_drop = ['Timestamp', 'Day', 'Day Index']
df_train.drop(columns=[col for col in cols_to_drop if col in df_train.columns], inplace=True)
df_test.drop(columns=[col for col in cols_to_drop if col in df_test.columns], inplace=True)


numerice = obs_cols + temp_cols

# -------------------------------
# 3. Imputare valori lipsă
# -------------------------------
for col in numerice:
    if df_train[col].isna().sum() > 0:
        mediana = df_train[col].median()
        df_train[col].fillna(mediana, inplace=True)
        df_test[col].fillna(mediana, inplace=True)

# -------------------------------
# 4. Tratare outlieri (IQR)
# -------------------------------
for col in numerice:
    Q1 = df_train[col].quantile(0.25)
    Q3 = df_train[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df_train.loc[(df_train[col] < lower) | (df_train[col] > upper), col] = np.nan
    df_test.loc[(df_test[col] < lower) | (df_test[col] > upper), col] = np.nan

# Reimputare după outlieri
for col in numerice:
    if df_train[col].isna().sum() > 0:
        val = df_train[col].median()
        df_train[col].fillna(val, inplace=True)
        df_test[col].fillna(val, inplace=True)

# -------------------------------
# 5. Eliminare atribute puternic corelate (Pearson > 0.95)
# -------------------------------
corr_matrix = df_train[obs_cols].corr()
to_drop = set()

for i in range(len(obs_cols)):
    for j in range(i):
        if abs(corr_matrix.iloc[i, j]) > 0.95:
            to_drop.add(obs_cols[j])

drop_list = sorted(to_drop)
df_train.drop(columns=drop_list, inplace=True)
df_test.drop(columns=drop_list, inplace=True)

# -------------------------------
# 6. Standardizare
# -------------------------------
numerice_finale = [col for col in numerice if col not in drop_list and col in df_train.columns]

scaler = StandardScaler()
df_train[numerice_finale] = scaler.fit_transform(df_train[numerice_finale])
df_test[numerice_finale] = scaler.transform(df_test[numerice_finale])

# -------------------------------
# 7. Salvare rezultate
# -------------------------------
df_train.to_csv("pirvision_train_final.csv", index=False)
df_test.to_csv("pirvision_test_final.csv", index=False)

print("Preprocesare completă.")
