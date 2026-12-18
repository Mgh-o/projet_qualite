import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 250
REF = pd.Timestamp.today().normalize()

prenoms = ["Jean", "Marie", "Paul", "Grace", "Patrick", "Sandrine", "Christian",
           "Esther", "Rodrigue", "Nadege", "Fabrice", "Prisca", "Gildas", "Merveille"]
noms = ["Mabiala", "Ngoma", "Okemba", "Moukala", "Itoua", "Bouanga",
        "Massamba", "Nzaba", "Ondongo", "Kimbembe", "Loubaki", "Mavoungou"]
filieres = ["Informatique", "Mathématiques", "Physique", "Économie", "Gestion"]

# ------------------------------------------------------------------
# Étape 1 : des données propres au départ
# ------------------------------------------------------------------
dob = pd.Timestamp("1999-01-01") + pd.to_timedelta(rng.integers(0, 365 * 7, n), unit="D")
age = np.floor(np.asarray((REF - dob).days) / 365.25)
prenom = rng.choice(prenoms, n)
nom = rng.choice(noms, n)

df = pd.DataFrame({
    "matricule": [f"ETU{2024000 + i}" for i in range(1, n + 1)],
    "nom": [f"{p} {x}" for p, x in zip(prenom, nom)],
    "age": age,
    "date_naissance": dob,
    "date_inscription": pd.Timestamp("2023-09-01") + pd.to_timedelta(rng.integers(0, 45, n), unit="D"),
    "filiere": rng.choice(filieres, n),
    "note_maths": np.clip(rng.normal(11.5, 3, n), 0, 20).round(1),
    "note_info": np.clip(rng.normal(12.5, 3, n), 0, 20).round(1),
    "heures_etude": np.clip(rng.normal(12, 4, n), 1, 40).round(1),
    "email": [f"{p.lower()}.{x.lower()}{i}@univ.cg" for i, (p, x) in enumerate(zip(prenom, nom), 1)],
})

# ------------------------------------------------------------------
# Injection volontaire d'erreurs
# ------------------------------------------------------------------
idx = rng.choice(n, 60, replace=False)

# 1. Valeurs manquantes
df.loc[idx[0:6], "age"] = np.nan
df.loc[idx[6:14], "note_maths"] = np.nan
df.loc[idx[14:20], "note_info"] = np.nan
df.loc[idx[20:25], "filiere"] = np.nan
df.loc[idx[25:30], "email"] = np.nan

# 2. Valeurs impossibles
df.loc[idx[30], "note_maths"] = 27
df.loc[idx[31], "note_info"] = -4
df.loc[idx[32], "age"] = -3
df.loc[idx[33], "age"] = 250
df.loc[idx[34], "heures_etude"] = 200

# 3. Valeurs aberrantes (possibles, mais très éloignées de la majorité)
for i, ans in [(idx[35], 52), (idx[36], 47)]:
    df.loc[i, "date_naissance"] = REF - pd.Timedelta(days=int((ans + 0.5) * 365.25))
    df.loc[i, "age"] = ans
df.loc[idx[37], "heures_etude"] = 75

# 4. Emails invalides
df.loc[idx[38], "email"] = "paul.nzaba#univ.cg"
df.loc[idx[39], "email"] = "marie@@univ"
df.loc[idx[40], "email"] = "jean.mabiala univ.cg"

# 5. Incohérence : âge différent de la date de naissance
ix = idx[41:45]
df.loc[ix, "age"] = df.loc[ix, "age"] + 12

# 6. Incohérence : inscription avant la naissance
ix = idx[45:47]
df.loc[ix, "date_inscription"] = df.loc[ix, "date_naissance"] - pd.Timedelta(days=365)

# 7. Doublons exacts + un matricule en conflit
conflit = df.iloc[[10]].copy()
conflit["nom"] = "Inconnu Conflit"
doublons = df.sample(7, random_state=1)
df = pd.concat([df, doublons, conflit]).sample(frac=1, random_state=2).reset_index(drop=True)

df["date_naissance"] = df["date_naissance"].dt.strftime("%Y-%m-%d")
df["date_inscription"] = df["date_inscription"].dt.strftime("%Y-%m-%d")

df.to_csv("donnees_etudiants.csv", index=False, encoding="utf-8")
print("Fichier donnees_etudiants.csv créé :", len(df), "lignes")