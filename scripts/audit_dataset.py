"""Deux contrôles du dataset, sur train / validation (jamais sur le test) :

1. Raccourcis : des statistiques globales (netteté, luminosité...) qui ne devraient rien dire
   du cancer prédisent-elles le label ? Si oui, un modèle peut tricher sans regarder la lésion.
2. Difficulté : que font des modèles lisibles sur 4 indices de lésion calculés à la main ?
   S'ils approchent le CNN, le dataset est trop facile pour que le CNN prouve grand-chose.

    python scripts/audit_dataset.py
    python scripts/audit_dataset.py --csv data/synthetic/labels.csv --out results/audit
"""

import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, export_text  # noqa: E402

from mammo.data.datasets import images_from_df, load_split  # noqa: E402
from mammo.data.features import features_globales, features_lesions  # noqa: E402
from mammo.utils.config import project_path  # noqa: E402


def auc_par_type(df, valeurs):
    """AUC sur toutes les images, puis de chaque type de lésion contre les images saines.
    0.5 = la valeur ne dit rien du label ; 0 ou 1 = elle le sépare parfaitement."""

    valeurs = np.asarray(valeurs)
    saines = (df["label"] == 0).to_numpy()
    resultats = {"toutes": roc_auc_score(df["label"], valeurs)}

    for type_lesion in sorted(df.loc[df["label"] == 1, "lesion_type"].unique()):
        garder = saines | (df["lesion_type"] == type_lesion).to_numpy()
        resultats[type_lesion] = roc_auc_score(df["label"][garder], valeurs[garder])

    return resultats


def boxplot_par_type(df, valeurs, titre, save_path):

    groupes = df["lesion_type"].where(df["label"] == 1, "saine")
    ordre = ["saine"] + sorted(groupes[groupes != "saine"].unique())

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([valeurs[groupes == g] for g in ordre])
    ax.set_xticks(range(1, len(ordre) + 1), ordre)
    ax.set_title(titre)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/synthetic/labels.csv")
    parser.add_argument("--out", default="results/audit")
    args = parser.parse_args()

    csv, out = project_path(args.csv), project_path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df_train, df_val = load_split(csv, "train"), load_split(csv, "val")
    X_train, y_train = images_from_df(df_train)
    X_val, y_val = images_from_df(df_val)
    pd.set_option("display.width", 120)

    # 1. Raccourcis : statistiques globales
    g_train, g_val = features_globales(X_train), features_globales(X_val)

    table = pd.DataFrame({f: auc_par_type(df_val, g_val[f]) for f in g_val.columns}).T.round(3)
    print("1. RACCOURCIS : AUC de chaque statistique globale (validation)")
    print("   colonnes : toutes les images, puis chaque type de lésion contre les images saines")
    print("   0.5 = ne dit rien ; loin de 0.5 (dans un sens ou dans l'autre) = raccourci possible\n")
    print(table)

    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(g_train, y_train)
    auc_globales = auc_par_type(df_val, logreg.predict_proba(g_val)[:, 1])
    print("\n   Régression logistique sur ces 4 statistiques seules :",
          {k: round(v, 3) for k, v in auc_globales.items()})

    table.to_csv(out / "raccourcis_auc.csv")
    boxplot_par_type(df_val, g_val["nettete"], "Netteté (variance du laplacien) par type d'image",
                     out / "nettete_par_type.png")

    # 2. Difficulté : indices de lésion faits main
    f_train, f_val = features_lesions(X_train), features_lesions(X_val)

    arbre = DecisionTreeClassifier(max_depth=3, random_state=0).fit(f_train, y_train)
    boosting = HistGradientBoostingClassifier(random_state=0).fit(f_train, y_train)

    difficulte = pd.DataFrame({
        "arbre de profondeur 3": auc_par_type(df_val, arbre.predict_proba(f_val)[:, 1]),
        "gradient boosting": auc_par_type(df_val, boosting.predict_proba(f_val)[:, 1]),
    }).T.round(3)
    regles = export_text(arbre, feature_names=list(f_train.columns), decimals=1)

    print("\n2. DIFFICULTÉ : AUC validation de modèles sur 4 indices de lésion faits main\n")
    print(difficulte)
    print("\n   Règles de l'arbre (class: 1 = cancer)\n")
    print(regles)

    difficulte.to_csv(out / "difficulte_auc.csv")
    (out / "arbre_profondeur3.txt").write_text(regles, encoding="utf-8")
    print(f"Résultats dans {out}")


if __name__ == "__main__":
    main()
