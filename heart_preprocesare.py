import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# -------------------------------
# 1. Citire fișiere inițiale
# -------------------------------
train = pd.read_csv("heart_4_train.csv")
test = pd.read_csv("heart_4_test.csv")

# -------------------------------
# 2. Definire coloane după tip
# -------------------------------
num_cols = [
    'cholesterol_level', 'systolic_pressure', 'diastolic_pressure',
    'heart_rate', 'daily_cigarettes', 'mass_index',
    'blood_sugar_level', 'sleep_heart_rate', 'ldl_cholesterol', 'age'
]

cat_cols = [
    'gender', 'blood_pressure_medication', 'smoking_status',
    'hypertension_history', 'stroke_history', 'diabetes_history',
    'high_blood_sugar'
]

ord_cols = ['education_level']
target = 'chd_risk'

# -------------------------------
# 3. Imputare valori lipsă
# -------------------------------
imputari = {}

for col in num_cols + cat_cols + ord_cols:
    if train[col].isna().sum() > 0:
        if col in num_cols or col in ord_cols:
            val = train[col].median()
        else:
            val = train[col].mode()[0]
        train[col] = train[col].fillna(val)
        imputari[col] = val

# Aplicăm aceleași valori și pe test
for col, val in imputari.items():
    test[col] = test[col].fillna(val)

# -------------------------------
# 4. Tratare outlieri 
# -------------------------------
for col in num_cols:
    Q1 = train[col].quantile(0.25)
    Q3 = train[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    train.loc[(train[col] < lower) | (train[col] > upper), col] = np.nan
    test.loc[(test[col] < lower) | (test[col] > upper), col] = np.nan

# Reimputare după outlieri
for col in num_cols + cat_cols + ord_cols:
    if train[col].isna().sum() > 0:
        val = train[col].median() if col in num_cols + ord_cols else train[col].mode()[0]
        train[col] = train[col].fillna(val)
        test[col] = test[col].fillna(val)

# -------------------------------
# 5. Eliminare atribute corelate 
# -------------------------------
# Din corelația numerelor
cor_matrix = pd.read_csv("corelatie_atribute_numerice.csv", index_col=0)
drop_numeric = set()

for i in range(len(cor_matrix.columns)):
    for j in range(i):
        if abs(cor_matrix.iloc[i, j]) > 0.8:
            drop_numeric.add(cor_matrix.columns[j])

drop_numeric = sorted(list(drop_numeric))
train.drop(columns=drop_numeric, inplace=True)
test.drop(columns=drop_numeric, inplace=True)

# Din corelația categoricelor (Chi²)
chi_df = pd.read_csv("corelatie_categorice_chi2.csv")
redundante = chi_df[chi_df["p_value"] < 0.001]

drop_categorice = set()
for _, row in redundante.iterrows():
    f1, f2 = row["feature_1"], row["feature_2"]
    if f1 != target and f2 != target:
        drop_categorice.add(f2)

drop_categorice = sorted(list(drop_categorice))
train.drop(columns=drop_categorice, inplace=True)
test.drop(columns=drop_categorice, inplace=True)

# -------------------------------
# 6. Standardizare 
# -------------------------------
numerice_finale = [col for col in num_cols if col in train.columns]

scaler = StandardScaler()
train[numerice_finale] = scaler.fit_transform(train[numerice_finale])
test[numerice_finale] = scaler.transform(test[numerice_finale])

# -------------------------------
# 7. Salvare date preprocesate
# -------------------------------
train.to_csv("heart_4_train_final.csv", index=False)
test.to_csv("heart_4_test_final.csv", index=False)

print("Preprocesare completă. Fișierele salvate ca 'heart_4_train_final.csv' și 'heart_4_test_final.csv'.")
