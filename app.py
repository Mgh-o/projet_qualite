import io
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Contrôle qualité des données", page_icon="🔍", layout="wide")

REF = pd.Timestamp.today().normalize()
EMAIL_RE = r"^[\w.+-]+@[\w-]+\.[\w.]+$"
FICHIER_DEFAUT = "donnees_etudiants.csv"

VIOLET, BLEU, VERT = "#6C5CE7", "#0984E3", "#00B894"
ORANGE, ROSE, ROUGE, GRIS = "#F39C12", "#FD79A8", "#D63031", "#636E72"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 12,
})

# ------------------------------------------------------------------
# Design (CSS)
# ------------------------------------------------------------------
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #6C5CE7 0%, #0984E3 100%);
       padding: 30px 36px; border-radius: 22px; margin-bottom: 24px;
       box-shadow: 0 10px 30px rgba(108,92,231,.35);}
.hero h1 {color: white !important; margin: 0; font-size: 2.3rem; padding: 0;}
.hero p {color: #eef0ff; margin: 8px 0 0 0; font-size: 1.05rem;}
.carte {background: white; border-radius: 16px; padding: 16px 20px; min-height: 112px;
        box-shadow: 0 4px 18px rgba(0,0,0,.08); border-left: 7px solid #6C5CE7; margin-bottom: 14px;}
.carte .etiq {color: #636e72; font-size: .88rem;}
.carte .val {font-size: 2rem; font-weight: 800; line-height: 1.25;}
.bandeau {background: #f1f0ff; border-radius: 14px; padding: 14px 18px; color: #2d3436;
          border: 1px solid #dcd8ff; margin: 8px 0 16px 0;}
div[data-baseweb="tab-list"] {gap: 6px;}
button[data-baseweb="tab"] {border-radius: 12px 12px 0 0; padding: 10px 16px; font-weight: 600;}
</style>
""", unsafe_allow_html=True)


def carte(label, valeur, couleur=VIOLET, sous=""):
    st.markdown(
        f'<div class="carte" style="border-left-color:{couleur}">'
        f'<div class="etiq">{label}</div>'
        f'<div class="val" style="color:{couleur}">{valeur}</div>'
        f'<div class="etiq">{sous}</div></div>',
        unsafe_allow_html=True,
    )


def bandeau(texte):
    st.markdown(f'<div class="bandeau">{texte}</div>', unsafe_allow_html=True)


def montrer(fig):
    st.pyplot(fig)
    plt.close(fig)


def couleur_score(p):
    return VERT if p >= 95 else (ORANGE if p >= 80 else ROUGE)


# ------------------------------------------------------------------
# Lecture du fichier
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def lire(contenu, nom):
    flux = io.BytesIO(contenu)
    if nom.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(flux)
    return pd.read_csv(flux)


with st.sidebar:
    st.markdown("## ⚙️ Paramètres")
    fichier = st.file_uploader("Charger un fichier (CSV ou Excel)", type=["csv", "xlsx", "xls"])
    st.markdown("---")
    st.markdown("**Détection des valeurs aberrantes**")
    k = st.slider("Coefficient de Tukey (k)", 1.0, 3.0, 1.5, 0.1)
    zmax = st.slider("Seuil du Z-score", 2.0, 4.0, 3.0, 0.1)
    st.markdown("**Règles de validation**")
    note_max = st.number_input("Note maximale autorisée", value=20.0)
    age_max = st.number_input("Âge maximal possible", value=110.0)
    st.markdown("**Correction**")
    methode = st.radio("Remplacer les valeurs manquantes par", ["Médiane", "Moyenne"])
    st.markdown("---")
    st.caption("Projet L3-ABD · Sujet 2 · Qualité des données")

if fichier is not None:
    df = lire(fichier.getvalue(), fichier.name).copy()
    source = fichier.name
elif os.path.exists(FICHIER_DEFAUT):
    with open(FICHIER_DEFAUT, "rb") as f:
        df = lire(f.read(), FICHIER_DEFAUT).copy()
    source = FICHIER_DEFAUT
else:
    st.error("Aucun fichier trouvé. Lance d'abord generer_etudiants.py ou charge un fichier à gauche.")
    st.stop()

for col in df.columns:
    if "date" in str(col).lower() or "naissance" in str(col).lower():
        df[col] = pd.to_datetime(df[col], errors="coerce")


# ------------------------------------------------------------------
# Détection
# ------------------------------------------------------------------
def ou(masques, index):
    total = np.zeros(len(index), dtype=bool)
    for m in masques:
        total |= m.to_numpy(dtype=bool)
    return pd.Series(total, index=index)


def detecter(d):
    r = {"n": len(d)}
    n = len(d)

    cle = None
    for c in d.columns:
        low = str(c).lower()
        if "matricule" in low or "identifiant" in low or low.startswith("id"):
            cle = c
            break
    num_cols = [c for c in d.select_dtypes(include="number").columns if c != cle]

    def bornes(col):
        low = str(col).lower()
        if "note" in low:
            return (0, note_max)
        if low.startswith("age"):
            return (0, age_max)
        if "heure" in low:
            return (0, 168)
        return None

    r["cle"], r["num_cols"] = cle, num_cols

    # Complétude et unicité
    r["manq"] = d.isna().sum()
    r["dup"] = d.duplicated()
    cle_mask = pd.Series(False, index=d.index)
    if cle:
        sans = d[~r["dup"]]
        cle_mask.loc[sans.index] = (sans[cle].duplicated(keep=False) & sans[cle].notna()).to_numpy()
    r["cle_mask"] = cle_mask

    # Validité
    inval_num, r["bornes"] = {}, {}
    for c in num_cols:
        b = bornes(c)
        if b:
            r["bornes"][c] = b
            inval_num[c] = (d[c] < b[0]) | (d[c] > b[1])
    inval_mail = {}
    for c in d.columns:
        if "mail" in str(c).lower():
            ok = d[c].fillna("").astype(str).str.match(EMAIL_RE)
            inval_mail[c] = d[c].notna() & ~ok
    r["inval_num"], r["inval_mail"] = inval_num, inval_mail

    # Cohérence
    est_date = lambda c: pd.api.types.is_datetime64_any_dtype(d[c])
    age_col = next((c for c in d.columns if str(c).lower() == "age"), None)
    dn = next((c for c in d.columns if "naissance" in str(c).lower() and est_date(c)), None)
    di = next((c for c in d.columns if "inscription" in str(c).lower() and est_date(c)), None)
    age_calc = pd.Series(np.nan, index=d.index)
    incoh = {}
    if age_col and dn:
        age_calc = np.floor((REF - d[dn]).dt.days / 365.25)
        imp = inval_num.get(age_col, pd.Series(False, index=d.index))
        incoh["Âge différent de la date de naissance"] = ((d[age_col] - age_calc).abs() > 1) & ~imp
    if dn and di:
        incoh["Inscription avant 15 ans (ou avant la naissance)"] = (d[di] - d[dn]).dt.days < 15 * 365.25
    r["incoh"], r["age_col"], r["dn"], r["age_calc"] = incoh, age_col, dn, age_calc

    # Valeurs aberrantes : Tukey (IQR) et Z-score, valeurs impossibles exclues
    ab = {}
    for c in num_cols:
        v = d[c].astype(float)
        if c in inval_num:
            v = v.where(~inval_num[c])
        q1, q3 = v.quantile(0.25), v.quantile(0.75)
        iqr = q3 - q1
        bas, haut = q1 - k * iqr, q3 + k * iqr
        z = (v - v.mean()) / v.std()
        ab[c] = {"q1": q1, "q3": q3, "iqr": iqr, "bas": bas, "haut": haut,
                 "m_iqr": (v < bas) | (v > haut), "m_z": z.abs() > zmax, "v": v}
    r["ab"] = ab

    # Synthèse
    r["m_compl"] = d.isna().any(axis=1)
    r["m_uni"] = r["dup"] | cle_mask
    r["m_val"] = ou(list(inval_num.values()) + list(inval_mail.values()), d.index)
    r["m_coh"] = ou(list(incoh.values()), d.index)
    r["prob"] = r["m_compl"] | r["m_uni"] | r["m_val"] | r["m_coh"]
    r["score"] = 100 * (1 - r["prob"].mean()) if n else 100.0
    r["dims"] = {
        "Complétude": 100 * (1 - r["m_compl"].mean()),
        "Validité": 100 * (1 - r["m_val"].mean()),
        "Cohérence": 100 * (1 - r["m_coh"].mean()),
        "Unicité": 100 * (1 - r["m_uni"].mean()),
    }
    r["types"] = {
        "Valeurs manquantes": int(r["manq"].sum()),
        "Doublons exacts": int(r["dup"].sum()),
        "Identifiants en conflit": int(cle_mask.sum()),
        "Valeurs impossibles": int(sum(m.sum() for m in inval_num.values())),
        "Emails invalides": int(sum(m.sum() for m in inval_mail.values())),
        "Incohérences": int(r["m_coh"].sum()),
        "Valeurs aberrantes (Tukey)": int(sum(x["m_iqr"].sum() for x in ab.values())),
    }
    return r


# ------------------------------------------------------------------
# Correction
# ------------------------------------------------------------------
def corriger(d, a):
    journal = []
    c = d.drop_duplicates().copy()
    journal.append(("Unicité", "Doublons exacts", int(a["dup"].sum()), "Lignes supprimées"))
    b = detecter(c)

    for col, m in b["inval_num"].items():
        nb = int(m.sum())
        if nb:
            c[col] = c[col].astype(float)
            c.loc[m, col] = np.nan
            journal.append(("Validité", f"{col} hors limites", nb, "Valeur retirée puis remplacée"))

    for col, m in b["inval_mail"].items():
        nb = int(m.sum())
        if nb:
            c.loc[m, col] = np.nan
            journal.append(("Validité", f"{col} au format invalide", nb, "Vidé (à re-collecter)"))

    if b["age_col"] and b["dn"]:
        col = b["age_col"]
        c[col] = c[col].astype(float)
        faux = b["incoh"].get("Âge différent de la date de naissance", pd.Series(False, index=c.index))
        m = (c[col].isna() | faux) & b["age_calc"].notna()
        nb = int(m.sum())
        if nb:
            c.loc[m, col] = b["age_calc"][m]
            journal.append(("Cohérence", f"{col} manquant, impossible ou incohérent", nb,
                            "Recalculé depuis la date de naissance"))

    for col in b["num_cols"]:
        nb = int(c[col].isna().sum())
        if nb:
            val = c[col].median() if methode == "Médiane" else c[col].mean()
            c[col] = c[col].astype(float).fillna(val)
            journal.append(("Complétude", f"{col} manquant", nb, f"Remplacé par la {methode.lower()} ({val:.1f})"))
    if b["age_col"] and c[b["age_col"]].notna().all():
        c[b["age_col"]] = c[b["age_col"]].round().astype(int)

    for col in c.columns:
        if col == b["cle"] or "mail" in str(col).lower() or col in b["num_cols"]:
            continue
        if pd.api.types.is_datetime64_any_dtype(c[col]):
            continue
        nb = int(c[col].isna().sum())
        if nb:
            c[col] = c[col].fillna("Inconnu")
            journal.append(("Complétude", f"{col} manquant", nb, "Remplacé par « Inconnu »"))

    n_ab = a["types"]["Valeurs aberrantes (Tukey)"]
    if n_ab:
        journal.append(("Aberrantes", "Valeurs hors bornes de Tukey", n_ab, "Conservées et signalées (vérification humaine)"))
    if a["types"]["Incohérences"]:
        journal.append(("Cohérence", "Dates incohérentes", int(a["m_coh"].sum()), "Signalées (vérification humaine)"))
    if a["types"]["Identifiants en conflit"]:
        journal.append(("Unicité", "Identifiants en conflit", a["types"]["Identifiants en conflit"],
                        "Signalés (vérification humaine)"))
    return c, pd.DataFrame(journal, columns=["Dimension", "Problème", "Nombre", "Action"])


def construire_rapport(source, a, c, apres, journal):
    L = ["=" * 62, "        RAPPORT DE QUALITÉ DES DONNÉES", "=" * 62,
         f"Fichier analysé : {source}", f"Lignes : {a['n']} | Colonnes : {df.shape[1]}", "",
         "--- ANOMALIES DÉTECTÉES ---"]
    for t, v in a["types"].items():
        L.append(f"  {t:<30} {v:>5}")
    L += ["", "--- SCORES (% de lignes sans problème) ---"]
    for t, v in a["dims"].items():
        L.append(f"  {t:<30} {v:>5.1f} %")
    L += ["", "--- VALEURS ABERRANTES (règle de Tukey) ---"]
    for col, x in a["ab"].items():
        L.append(f"  {col}: Q1={x['q1']:.1f} Q3={x['q3']:.1f} IQR={x['iqr']:.1f} "
                 f"-> normal entre {x['bas']:.1f} et {x['haut']:.1f} | aberrantes : {int(x['m_iqr'].sum())}")
    L += ["", "--- CORRECTIONS APPLIQUÉES ---"]
    for _, row in journal.iterrows():
        L.append(f"  [{row['Dimension']}] {row['Problème']} : {row['Nombre']} -> {row['Action']}")
    L += ["", "--- BILAN ---",
          f"  Lignes avant : {a['n']} | après : {apres['n']}",
          f"  Score de qualité : {a['score']:.1f} % -> {apres['score']:.1f} %"]
    return "\n".join(L)


# ------------------------------------------------------------------
# Graphiques (Matplotlib)
# ------------------------------------------------------------------
def fig_manquantes(a):
    mq = a["manq"][a["manq"] > 0]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.bar(mq.index.astype(str), mq.values, color=[VIOLET, BLEU, ROSE, ORANGE, VERT, ROUGE][:len(mq)] * 3)
    for i, v in enumerate(mq.values):
        ax.text(i, v + 0.1, str(int(v)), ha="center", fontweight="bold")
    ax.set_title("Valeurs manquantes par colonne")
    ax.set_ylabel("Nombre")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    return fig


def fig_types(a):
    t = {k_: v for k_, v in a["types"].items()}
    fig, ax = plt.subplots(figsize=(6.5, 4))
    couleurs = [ORANGE, BLEU, VIOLET, ROUGE, ROSE, GRIS, "#E17055"]
    ax.barh(list(t.keys()), list(t.values()), color=couleurs[:len(t)])
    for i, v in enumerate(t.values()):
        ax.text(v + 0.3, i, str(v), va="center", fontweight="bold")
    ax.invert_yaxis()
    ax.set_title("Anomalies détectées par type")
    fig.tight_layout()
    return fig


def fig_outliers(x, nom):
    v = x["v"].dropna()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.hist(v, bins=30, color=VIOLET, alpha=.8, edgecolor="white")
    ax.axvline(x["bas"], color=ROUGE, ls="--", lw=2, label=f"Borne basse ({x['bas']:.1f})")
    ax.axvline(x["haut"], color=ROUGE, ls="--", lw=2, label=f"Borne haute ({x['haut']:.1f})")
    out = x["v"][x["m_iqr"]].dropna()
    if len(out):
        ax.scatter(out, np.full(len(out), 0.4), color=ROUGE, s=90, zorder=5, label=f"Aberrantes ({len(out)})")
    ax.set_title(f"Distribution de « {nom} » et règle de Tukey")
    ax.set_ylabel("Effectif")
    ax.legend()
    fig.tight_layout()
    return fig


def fig_avant_apres(avant, apres_, nom):
    fig, ax = plt.subplots(figsize=(6, 4))
    bp = ax.boxplot([avant.dropna(), apres_.dropna()], patch_artist=True, widths=.5)
    for patch, col in zip(bp["boxes"], [ROUGE, VERT]):
        patch.set_facecolor(col)
        patch.set_alpha(.6)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Avant", "Après"])
    ax.set_title(f"« {nom} » : avant / après correction")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# Calculs
# ------------------------------------------------------------------
a = detecter(df)
c, journal = corriger(df, a)
apres = detecter(c)
rapport = construire_rapport(source, a, c, apres, journal)

st.markdown(
    '<div class="hero"><h1>🔍 Contrôle qualité des données</h1>'
    '<p>Détection et correction automatiques des anomalies · Complétude · Validité · Cohérence · Unicité</p></div>',
    unsafe_allow_html=True,
)

tabs = st.tabs(["🏠 Vue d'ensemble", "🧩 Complétude & Unicité", "✅ Validité & Cohérence",
                "📈 Valeurs aberrantes", "🛠️ Corrections & Rapport", "📚 Concepts"])

# ---------------------------- Vue d'ensemble ----------------------------
with tabs[0]:
    total = sum(a["types"].values())
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        carte("Lignes analysées", a["n"], BLEU, f"Fichier : {source}")
    with c2:
        carte("Colonnes", df.shape[1], VIOLET, f"{len(a['num_cols'])} numériques")
    with c3:
        carte("Anomalies détectées", total, ROUGE, "Toutes catégories confondues")
    with c4:
        carte("Score de qualité", f"{a['score']:.1f} %", couleur_score(a["score"]), "Lignes sans aucun problème")

    st.markdown("#### Les 4 dimensions de la qualité")
    cols = st.columns(4)
    legendes = {"Complétude": "Lignes sans valeur manquante", "Validité": "Lignes sans valeur impossible",
                "Cohérence": "Lignes sans contradiction", "Unicité": "Lignes sans doublon"}
    for col, (nom, val) in zip(cols, a["dims"].items()):
        with col:
            carte(nom, f"{val:.1f} %", couleur_score(val), legendes[nom])

    g, dr = st.columns([1.1, 1])
    with g:
        montrer(fig_types(a))
    with dr:
        st.markdown("#### Aperçu des données")
        st.dataframe(df.head(12))

# ---------------------------- Complétude & Unicité ----------------------------
with tabs[1]:
    bandeau("<b>Complétude</b> : toutes les valeurs attendues sont présentes. "
            "<b>Unicité</b> : chaque élément n'apparaît qu'une seule fois.")
    g, dr = st.columns([1.2, 1])
    with g:
        if a["manq"].sum() > 0:
            montrer(fig_manquantes(a))
        else:
            st.success("Aucune valeur manquante 🎉")
    with dr:
        carte("Cellules vides", a["types"]["Valeurs manquantes"], ORANGE,
              f"{a['m_compl'].sum()} lignes concernées")
        carte("Doublons exacts", a["types"]["Doublons exacts"], BLEU, "Lignes identiques à une autre")
        carte("Identifiants en conflit", a["types"]["Identifiants en conflit"], VIOLET,
              "Même identifiant, contenu différent")
    with st.expander(f"Voir les doublons exacts ({a['types']['Doublons exacts']})"):
        st.dataframe(df[a["dup"]])
    if a["cle"] and a["cle_mask"].any():
        with st.expander(f"Voir les identifiants en conflit ({int(a['cle_mask'].sum())} lignes)"):
            st.dataframe(df[a["cle_mask"]].sort_values(a["cle"]))
    with st.expander("Voir les lignes avec des valeurs manquantes"):
        st.dataframe(df[a["m_compl"]])

# ---------------------------- Validité & Cohérence ----------------------------
with tabs[2]:
    bandeau("<b>Validité</b> : une valeur respecte les règles (une note est entre 0 et 20, un email contient @…). "
            "<b>Cohérence</b> : les colonnes ne se contredisent pas entre elles.")
    regles = []
    for col, m in a["inval_num"].items():
        b = a["bornes"][col]
        regles.append(("Validité", f"« {col} » hors de [{b[0]:g} ; {b[1]:g}]", m))
    for col, m in a["inval_mail"].items():
        regles.append(("Validité", f"« {col} » au format invalide", m))
    for nom, m in a["incoh"].items():
        regles.append(("Cohérence", nom, m))
    if regles:
        st.dataframe(pd.DataFrame([(t, r_, int(m.sum())) for t, r_, m in regles],
                                  columns=["Dimension", "Règle", "Lignes en erreur"]))
        for t, r_, m in regles:
            with st.expander(f"{r_} : {int(m.sum())} ligne(s)"):
                if m.any():
                    st.dataframe(df[m])
                else:
                    st.success("Aucune erreur")
    else:
        st.info("Aucune règle applicable à ce fichier.")

# ---------------------------- Valeurs aberrantes ----------------------------
with tabs[3]:
    bandeau("Règle de Tukey : une valeur est suspecte si elle est <b>sous Q1 − k×IQR</b> ou <b>au-dessus de Q3 + k×IQR</b>. "
            "Les valeurs impossibles sont exclues du calcul. Une aberrante n'est pas forcément fausse : elle est à <b>vérifier</b>.")
    if not a["num_cols"]:
        st.info("Aucune colonne numérique.")
    else:
        choix = st.selectbox("Colonne à analyser", a["num_cols"])
        x = a["ab"][choix]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            carte("Q1 (25 %)", f"{x['q1']:.1f}", BLEU)
        with c2:
            carte("Q3 (75 %)", f"{x['q3']:.1f}", BLEU)
        with c3:
            carte("IQR = Q3 − Q1", f"{x['iqr']:.1f}", VIOLET)
        with c4:
            carte("Zone normale", f"{x['bas']:.1f} → {x['haut']:.1f}", VERT)
        g, dr = st.columns([1.4, 1])
        with g:
            montrer(fig_outliers(x, choix))
        with dr:
            n_iqr, n_z = int(x["m_iqr"].sum()), int(x["m_z"].sum())
            both = int((x["m_iqr"] & x["m_z"]).sum())
            carte("Aberrantes (Tukey / IQR)", n_iqr, ROUGE)
            carte(f"Aberrantes (Z-score > {zmax:g})", n_z, ORANGE, f"{both} détectées par les deux méthodes")
        if x["m_iqr"].any() or x["m_z"].any():
            st.markdown("**Lignes à vérifier**")
            st.dataframe(df[x["m_iqr"] | x["m_z"]])

# ---------------------------- Corrections & Rapport ----------------------------
with tabs[4]:
    c1, c2, c3 = st.columns(3)
    with c1:
        carte("Score avant", f"{a['score']:.1f} %", ROUGE, f"{a['n']} lignes")
    with c2:
        carte("Score après", f"{apres['score']:.1f} %", VERT, f"{apres['n']} lignes")
    with c3:
        carte("Gain de qualité", f"+{apres['score'] - a['score']:.1f} pts", VIOLET,
              "Il reste des emails et dates à re-collecter")
    st.markdown("#### Journal des corrections")
    st.dataframe(journal)
    if a["num_cols"]:
        col_ba = st.selectbox("Comparer avant / après pour", a["num_cols"], key="ba")
        g, dr = st.columns([1, 1.2])
        with g:
            montrer(fig_avant_apres(df[col_ba], c[col_ba], col_ba))
        with dr:
            st.markdown("**Données corrigées**")
            st.dataframe(c.head(15))
    d1, d2 = st.columns(2)
    with d1:
        st.download_button("⬇️ Télécharger les données corrigées (CSV)", c.to_csv(index=False).encode("utf-8"),
                           "donnees_corrigees.csv", "text/csv")
    with d2:
        st.download_button("⬇️ Télécharger le rapport (TXT)", rapport.encode("utf-8"),
                           "rapport_qualite.txt", "text/plain")
    with st.expander("Voir le rapport complet"):
        st.code(rapport, language=None)

# ---------------------------- Concepts ----------------------------
with tabs[5]:
    st.markdown("#### Les 4 dimensions de la qualité des données")
    cols = st.columns(4)
    defs = [("Complétude", "Rien ne manque", "Ex. une note ou une filière absente", BLEU),
            ("Validité", "Les valeurs respectent les règles", "Ex. une note de 27/20", ROUGE),
            ("Cohérence", "Pas de contradiction", "Ex. inscrit avant d'être né", VIOLET),
            ("Unicité", "Pas de doublon", "Ex. le même matricule saisi 2 fois", ORANGE)]
    for col, (t, d1_, d2_, coul) in zip(cols, defs):
        with col:
            carte(t, d1_, coul, d2_)
    st.markdown("#### Impossible, aberrante ou légitime ?")
    cols = st.columns(3)
    trois = [("Valeur impossible", "Âge = −3 ou note = 27/20", ROUGE, "Forcément fausse : on la corrige."),
             ("Valeur aberrante", "Étudiant de 52 ans en L3", ORANGE, "Très éloignée mais possible : on la vérifie."),
             ("Valeur légitime", "Note de 19/20", VERT, "Rare mais normale : on la garde.")]
    for col, (t, ex, coul, regle) in zip(cols, trois):
        with col:
            carte(t, ex, coul, regle)
    st.markdown("#### Les techniques de détection")
    g, dr = st.columns(2)
    with g:
        st.markdown("**Règle de Tukey (quartiles)**")
        st.latex(r"IQR = Q_3 - Q_1")
        st.latex(r"\text{Normal} \in [\,Q_1 - 1{,}5 \times IQR \;;\; Q_3 + 1{,}5 \times IQR\,]")
    with dr:
        st.markdown("**Z-score**")
        st.latex(r"Z = \frac{x - \mu}{\sigma}")
        st.markdown("Une valeur est suspecte si |Z| > 3.")
    st.markdown("**Règles de validation** : bornes (0 ≤ note ≤ 20), format (email), cohérence entre colonnes (âge et date de naissance).")