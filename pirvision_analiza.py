import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# 1. Citire date
# -------------------------------
df_train = pd.read_csv("pirvision_office_train.csv")
df_test = pd.read_csv("pirvision_office_test.csv")
df_full = pd.concat([df_train, df_test], ignore_index=True)

# -------------------------------
# 2. Atribute relevante
# -------------------------------
obs_cols = [f'OBS_{i}' for i in range(1, 5)]
temp_cols = ['Temp (F)', 'Temp (C)']
class_col = 'Class'

# -------------------------------
# 3. Statistici atribute numerice OBS_*
# -------------------------------
stats = df_full[obs_cols + temp_cols].describe().T
stats["non_null"] = df_full[obs_cols + temp_cols].notnull().sum()
stats = stats[["non_null", "mean", "std", "min", "25%", "50%", "75%", "max"]]
stats.to_csv("pirvision_tabel_statistici_numerice.csv")

# Heatmap corelație între observații
corr_matrix = df_full[obs_cols].corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, cmap="coolwarm", center=0, cbar_kws={"shrink": 0.8})
plt.title("Corelație între OBS_1 - OBS_57")
plt.tight_layout()
plt.savefig("pirvision_heatmap_obs_corr.png", dpi=300)
plt.close()

# -------------------------------
# 4. Histograma claselor
# -------------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x='Class', data=df_full)
plt.title("Distribuția etichetelor (Class)")
plt.xlabel("Clasă")
plt.ylabel("Număr exemple")
plt.tight_layout()
plt.savefig("pirvision_distributie_clase.png", dpi=300)
plt.close()

# -------------------------------
# 5. Boxplot pentru câteva OBS_*
# -------------------------------
subset = obs_cols[:8]  # primele 8 OBS pentru claritate vizuală
plt.figure(figsize=(12, 6))
sns.boxplot(data=df_full[subset])
plt.title("Boxplot pentru OBS_1 - OBS_8")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("pirvision_boxplot_obs1_8.png", dpi=300)
plt.close()

# -------------------------------
# 6. Distribuția claselor separat: train / test
# -------------------------------

# Train
plt.figure(figsize=(5, 4))
sns.countplot(x='Class', data=df_train)
plt.title("Distribuția etichetelor - Set Train")
plt.xlabel("Clasă")
plt.ylabel("Număr exemple")
plt.tight_layout()
plt.savefig("pirvision_clase_train.png", dpi=300)
plt.close()

# Test
plt.figure(figsize=(5, 4))
sns.countplot(x='Class', data=df_test)
plt.title("Distribuția etichetelor - Set Test")
plt.xlabel("Clasă")
plt.ylabel("Număr exemple")
plt.tight_layout()
plt.savefig("pirvision_clase_test.png", dpi=300)
plt.close()
