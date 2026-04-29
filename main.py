##########################################################################
# OPTIMISATION DU PROJET ML AVEC GridSearchCV
##########################################################################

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

# --------------------------
# SCORE TRANI VS TEST AVEC LOGS
# -------------------------
print("\n Scores Train vs Test:")
y_pred_train = best_rf.predict(X_train)
train_acc = accuracy_score(y_train, y_pred_train)
test_acc = accuracy_score(y_test, y_pred_opt)
print(f"Train Accuracy: {train_acc}")
print(f"Test Accuracy: {test_acc}")
logging.info(f"Train Accuracy: {train_acc}")
logging.info(f"Test Accuracy: {test_acc}")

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

##########################################################################
# OPTIMISATION DU PROJET ML AVEC RandomizedSearchCV
##########################################################################

# import pandas as pd
# import os
# import logging
# import time
# import joblib
# import seaborn as sns
# import matplotlib.pyplot as plt

# from sklearn.model_selection import train_test_split, RandomizedSearchCV
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# from sklearn.preprocessing import StandardScaler

# from sklearn.tree import DecisionTreeClassifier
# from sklearn.svm import LinearSVC
# from sklearn.ensemble import RandomForestClassifier

# # -------------------------
# # CONFIG LOGS
# # -------------------------
# logging.basicConfig(
#     filename='ml.log',
#     level=logging.INFO,
#     format='%(asctime)s - %(levelname)s - %(message)s'
# )

# print("Démarrage du pipeline ML")
# logging.info("Début du projet")

# # -------------------------
# # CHEMIN DATASET
# # -------------------------
# base_dir = os.path.dirname(__file__)
# file_path = os.path.join(base_dir, "data", "maleware.csv")

# # -------------------------
# # LOAD DATA
# # -------------------------
# data = pd.read_csv(file_path)
# data.columns = data.columns.str.strip()

# logging.info("Données chargées")
# print("Colonnes:", data.columns)

# # -------------------------
# # X / Y
# # -------------------------
# X = data.drop("legitimate", axis=1)
# y = data["legitimate"]

# # -------------------------
# # NORMALISATION
# # -------------------------
# scaler = StandardScaler()
# X = scaler.fit_transform(X)

# # -------------------------
# # SPLIT
# # -------------------------
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# # -------------------------
# # MODELES
# # -------------------------
# models = {
#     "Decision Tree": DecisionTreeClassifier(),
#     "SVM": LinearSVC(),
#     "Random Forest": RandomForestClassifier()
# }

# results = {}
# trained_models = {}

# # -------------------------
# # ENTRAINEMENT + EVALUATION
# # -------------------------
# for name, model in models.items():
#     print(f"\n--- {name} ---")
#     logging.info(f"Training {name}")

#     start = time.time()

#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_test)

#     end = time.time()

#     acc = accuracy_score(y_test, y_pred)
#     results[name] = acc
#     trained_models[name] = model

#     print("Accuracy:", acc)
#     print(classification_report(y_test, y_pred))

#     logging.info(f"{name} Accuracy: {acc}")
#     logging.info(f"{name} Time: {end - start}")

# # -------------------------
# # COMPARAISON MODELES
# # -------------------------
# print("\n Comparaison des modèles:")
# for k, v in results.items():
#     print(f"{k}: {v}")

# best_model_name = max(results, key=results.get)
# print("\n Meilleur modèle:", best_model_name)

# # -------------------------
# # OPTIMISATION (RandomizedSearchCV)
# # -------------------------
# print("\n Optimisation Random Forest...")

# param_dist = {
#     "n_estimators": [50, 100, 200],
#     "max_depth": [10, 20, 30, None],
#     "min_samples_split": [2, 5, 10],
#     "min_samples_leaf": [1, 2, 4]
# }

# random_search = RandomizedSearchCV(
#     RandomForestClassifier(),
#     param_distributions=param_dist,
#     n_iter=10,
#     cv=3,
#     scoring="recall",
#     n_jobs=-1,
#     random_state=42
# )

# random_search.fit(X_train, y_train)

# best_rf = random_search.best_estimator_

# print("Best Params:", random_search.best_params_)
# logging.info(f"Best Params: {random_search.best_params_}")

# # --------------------------
# # SCORE TRANI VS TEST AVEC LOGS
# # -------------------------
# print("\n Scores Train vs Test:")
# y_pred_train = best_rf.predict(X_train)
# train_acc = accuracy_score(y_train, y_pred_train)
# test_acc = accuracy_score(y_test, y_pred_opt)
# print(f"Train Accuracy: {train_acc}")
# print(f"Test Accuracy: {test_acc}")
# logging.info(f"Train Accuracy: {train_acc}")
# logging.info(f"Test Accuracy: {test_acc}")


# # -------------------------
# # TEST MODELE OPTIMISÉ
# # -------------------------
# y_pred_opt = best_rf.predict(X_test)

# print("\n Random Forest Optimisé")
# print("Accuracy:", accuracy_score(y_test, y_pred_opt))
# print(classification_report(y_test, y_pred_opt))

# # -------------------------
# # SAUVEGARDE MODELE
# # -------------------------
# joblib.dump(best_rf, "best_model.pkl")
# logging.info("Modèle sauvegardé")

# # -------------------------
# # MATRICE DE CONFUSION
# # -------------------------
# cm = confusion_matrix(y_test, y_pred_opt)

# plt.figure(figsize=(6,4))
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
# plt.title("Matrice de confusion")
# plt.xlabel("Prédit")
# plt.ylabel("Réel")
# plt.savefig("confusion_matrix.png")
# plt.show()

# # -------------------------
# # GRAPHIQUE COMPARAISON
# # -------------------------
# df_results = pd.DataFrame(list(results.items()), columns=["Model", "Accuracy"])

# plt.figure(figsize=(8,5))
# sns.barplot(x="Model", y="Accuracy", data=df_results)
# plt.title("Comparaison des modèles")
# plt.savefig("accuracy_comparison.png")
# plt.show()

# # -------------------------
# # RAPPORT COMPLET
# # -------------------------
# with open("report.txt", "w") as f:
#     f.write("=== RESULTATS ===\n")
#     for k, v in results.items():
#         f.write(f"{k}: {v}\n")

#     f.write("\n=== BEST MODEL ===\n")
#     f.write(best_model_name)

#     f.write("\n\n=== BEST PARAMS ===\n")
#     f.write(str(random_search.best_params_))

# print("\n Pipeline terminé avec succès")



##########################################################################
# WITHOUT OPTIMISATION
##########################################################################

# import pandas as pd
# import os
# import logging
# import joblib
# import seaborn as sns
# import matplotlib.pyplot as plt

# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# from sklearn.preprocessing import StandardScaler

# from sklearn.tree import DecisionTreeClassifier
# from sklearn.svm import LinearSVC
# from sklearn.ensemble import RandomForestClassifier

# # -------------------------
# # CONFIGURATION LOGS
# # -------------------------
# logging.basicConfig(
#     filename='ml.log',
#     level=logging.INFO,
#     format='%(asctime)s - %(levelname)s - %(message)s'
# )

# # -------------------------
# # CHEMIN FICHIER
# # -------------------------
# base_dir = os.path.dirname(__file__)
# file_path = os.path.join(base_dir, "data", "maleware.csv")

# logging.info("Chargement des données")
# data = pd.read_csv(file_path)

# # Nettoyage
# data.columns = data.columns.str.strip()

# print("Colonnes:", data.columns)

# # -------------------------
# # X / Y
# # -------------------------
# X = data.drop("legitimate", axis=1)
# y = data["legitimate"]

# # Normalisation
# scaler = StandardScaler()
# X = scaler.fit_transform(X)

# # Split
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# # -------------------------
# # MODELES
# # -------------------------
# models = {
#     "Decision Tree": DecisionTreeClassifier(),
#     "SVM": LinearSVC(),
#     "Random Forest": RandomForestClassifier()
# }

# results = {}

# # -------------------------
# # ENTRAINEMENT + EVALUATION
# # -------------------------
# for name, model in models.items():
#     print(f"\n--- {name} ---")
#     logging.info(f"Entrainement {name}")

#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_test)

#     acc = accuracy_score(y_test, y_pred)
#     results[name] = acc

#     print("Accuracy:", acc)
#     print(classification_report(y_test, y_pred))

#     logging.info(f"{name} Accuracy: {acc}")

# # -------------------------
# # MEILLEUR MODELE
# # -------------------------
# best_model_name = max(results, key=results.get)
# best_model = models[best_model_name]

# print("\n Meilleur modèle:", best_model_name)

# # Sauvegarde modèle
# joblib.dump(best_model, "best_model.pkl")

# # -------------------------
# # MATRICE DE CONFUSION
# # -------------------------
# y_pred_best = best_model.predict(X_test)
# cm = confusion_matrix(y_test, y_pred_best)

# plt.figure(figsize=(6,4))
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
# plt.title(f"Matrice de confusion - {best_model_name}")
# plt.savefig("confusion_matrix.png")
# plt.show()

# # -------------------------
# # COMPARAISON MODELES
# # -------------------------
# df_results = pd.DataFrame(list(results.items()), columns=["Model", "Accuracy"])

# plt.figure(figsize=(8,5))
# sns.barplot(x="Model", y="Accuracy", data=df_results)
# plt.title("Comparaison des modèles")
# plt.savefig("accuracy_comparison.png")
# plt.show()

# # -------------------------
# # RAPPORT SAUVEGARDE
# # -------------------------
# with open("report.txt", "w") as f:
#     f.write("Résultats:\n")
#     f.write(str(results))

# print("\n Projet terminé avec succès")
