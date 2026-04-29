import pandas as pd
import os
import logging
import time
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

# -------------------------
# CONFIG LOGGING
# -------------------------
logging.basicConfig(
    filename='ml.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

print("Démarrage du projet ML")
logging.info("Début du projet")

# -------------------------
# CHEMIN FICHIER
# -------------------------
base_dir = os.path.dirname(__file__)
file_path = os.path.join(base_dir, "data", "maleware.csv")

# -------------------------
# LOAD DATA
# -------------------------
data = pd.read_csv(file_path)
data.columns = data.columns.str.strip()

print("Colonnes:", data.columns)
logging.info("Données chargées")

# -------------------------
# X / Y
# -------------------------
X = data.drop("legitimate", axis=1)
y = data["legitimate"]

# -------------------------
# NORMALISATION
# -------------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# -------------------------
# SPLIT
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# MODELES
# -------------------------
models = {
    "Decision Tree": DecisionTreeClassifier(),
    "SVM": LinearSVC(),
    "Random Forest": RandomForestClassifier()
}

results = {}

# -------------------------
# ENTRAINEMENT
# -------------------------
for name, model in models.items():
    print(f"\n--- {name} ---")
    logging.info(f"Training {name}")

    start = time.time()

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    end = time.time()

    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

    print("Accuracy:", acc)
    print(classification_report(y_test, y_pred))

    logging.info(f"{name} Accuracy: {acc}")
    logging.info(f"{name} Time: {end - start}")

# -------------------------
# MEILLEUR MODELE
# -------------------------
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print("\n Meilleur modèle:", best_model_name)

# -------------------------
# OPTIMISATION RF
# -------------------------
print("\n Optimisation Random Forest...")

param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5]
}

grid_rf = GridSearchCV(
    RandomForestClassifier(),
    param_grid,
    cv=3,
    n_jobs=-1,
    scoring="recall"
)

grid_rf.fit(X_train, y_train)

best_rf = grid_rf.best_estimator_

print("Best Params:", grid_rf.best_params_)

# -------------------------
# TEST MODELE OPTIMISÉ
# -------------------------
y_pred_opt = best_rf.predict(X_test)

print("\n Random Forest Optimisé")
print("Accuracy:", accuracy_score(y_test, y_pred_opt))
print(classification_report(y_test, y_pred_opt))

# -------------------------
# SAUVEGARDE MODELE
# -------------------------
joblib.dump(best_rf, "best_model.pkl")

# -------------------------
# MATRICE DE CONFUSION
# -------------------------
cm = confusion_matrix(y_test, y_pred_opt)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Matrice de confusion")
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.savefig("confusion_matrix.png")
plt.show()

# -------------------------
# COMPARAISON MODELES
# -------------------------
df_results = pd.DataFrame(list(results.items()), columns=["Model", "Accuracy"])

plt.figure(figsize=(8,5))
sns.barplot(x="Model", y="Accuracy", data=df_results)
plt.title("Comparaison des modèles")
plt.savefig("accuracy_comparison.png")
plt.show()

# -------------------------
# RAPPORT
# -------------------------
with open("report.txt", "w") as f:
    f.write("Résultats:\n")
    f.write(str(results))
    f.write("\n\nBest Params:\n")
    f.write(str(grid_rf.best_params_))

print("\n Projet terminé avec succès")