import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from pandas.plotting import table

# -------------------------------
# 1. Încărcare și combinare date
# -------------------------------
train_data = pd.read_csv("heart_4_train.csv")
test_data = pd.read_csv("heart_4_test.csv")
data_all = pd.concat([train_data, test_data], axis=0).reset_index(drop=True)

# -------------------------------
# 2. Definire coloane pe categorii
# -------------------------------
num_features = [
    'cholesterol_level', 'systolic_pressure', 'diastolic_pressure',
    'heart_rate', 'daily_cigarettes', 'mass_index',
    'blood_sugar_level', 'sleep_heart_rate', 'ldl_cholesterol', 'age'
]

cat_features = [
    "gender", "blood_pressure_medication", "smoking_status",
    "hypertension_history", "stroke_history", "diabetes_history",
    "high_blood_sugar"
]

ordinal_features = ["education_level"]
target_col = "chd_risk"

# -------------------------------
# 3. Statistici atribute numerice
# -------------------------------
summary_df = data_all[num_features].describe(percentiles=[.25, .5, .75]).T
summary_df["valid_count"] = data_all[num_features].notna().sum()
summary_df = summary_df[[
    "valid_count", "mean", "std", "min", "25%", "50%", "75%", "max"
]]
summary_df.to_csv("summary_numerice.csv")

# Salvează și ca imagine PNG
fig, ax = plt.subplots(figsize=(12, 0.6 + 0.4 * len(summary_df)))
ax.axis("off")
tbl = table(ax, summary_df.round(2), loc="center", cellLoc="center", colWidths=[0.1]*summary_df.shape[1])
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1.2, 1.2)
plt.tight_layout()
plt.savefig("summary_numerice.png", dpi=300)
plt.close()

# Vizualizare: boxplot
plt.figure(figsize=(14, 8))
sns.boxplot(data=data_all[num_features], orient='h')
plt.title("Distribuția atributelor numerice continue")
plt.tight_layout()
plt.savefig("boxplot_numerice_continue.png")
plt.close()

# -------------------------------
# 4. Statistici categorice/ordinale
# -------------------------------
cat_all = cat_features + ordinal_features + [target_col]
cat_summary = pd.DataFrame(index=cat_all)
cat_summary["non_missing"] = data_all[cat_all].notna().sum()
cat_summary["n_unique"] = data_all[cat_all].nunique()
cat_summary.to_csv("summary_categorice_ordinale.csv")

# Salvează și ca imagine PNG
fig, ax = plt.subplots(figsize=(8, 0.6 + 0.4 * len(cat_summary)))
ax.axis("off")
tbl = table(ax, cat_summary, loc="center", cellLoc="center", colWidths=[0.3]*cat_summary.shape[1])
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1.2, 1.2)
plt.tight_layout()
plt.savefig("summary_categorice_ordinale.png", dpi=300)
plt.close()

# Vizualizare: countploturi
fig, axs = plt.subplots(nrows=(len(cat_all)+2)//3, ncols=3, figsize=(16, 10))
axs = axs.flatten()

for idx, col in enumerate(cat_all):
    sns.countplot(x=col, data=data_all, ax=axs[idx])
    axs[idx].set_title(f"{col}")
    axs[idx].tick_params(axis='x', rotation=20)

for j in range(idx+1, len(axs)):
    axs[j].axis("off")

plt.tight_layout()
plt.savefig("countplots_categorice_ordinale.png")
plt.close()

# -------------------------------
# 5. Distribuția claselor (target)
# -------------------------------
plt.figure(figsize=(5, 4))
sns.countplot(x=target_col, data=train_data)
plt.title("Distribuție etichete în train")
plt.savefig("distributie_clase_train.png")
plt.close()

plt.figure(figsize=(5, 4))
sns.countplot(x=target_col, data=test_data)
plt.title("Distribuție etichete în test")
plt.savefig("distributie_clase_test.png")
plt.close()

# -------------------------------
# 6. Corelație atribute numerice
# -------------------------------
cor_matrix = data_all[num_features].corr()
cor_matrix.to_csv("corelatie_atribute_numerice.csv")

plt.figure(figsize=(12, 10))
sns.heatmap(cor_matrix, annot=True, fmt=".2f", cmap="vlag", linewidths=0.5)
plt.title("Heatmap Corelații numerice")
plt.tight_layout()
plt.savefig("heatmap_corelatii_numerice.png")
plt.close()

# -------------------------------
# 7. Corelație categorice (Chi2)
# -------------------------------
chi2_results = []

for i in range(len(cat_features)):
    for j in range(i+1, len(cat_features)):
        col1, col2 = cat_features[i], cat_features[j]
        tab = pd.crosstab(data_all[col1], data_all[col2])
        chi2, p, dof, exp = chi2_contingency(tab)
        chi2_results.append({
            "feature_1": col1,
            "feature_2": col2,
            "chi2_stat": chi2,
            "p_value": p
        })

chi_df = pd.DataFrame(chi2_results)
chi_df.to_csv("corelatie_categorice_chi2.csv", index=False)

print("Corelații categorice semnificative (p < 0.05):")
print(chi_df[chi_df["p_value"] < 0.05])
