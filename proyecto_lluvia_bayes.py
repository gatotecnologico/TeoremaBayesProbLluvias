from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from pgmpy.estimators import MaximumLikelihoodEstimator
    from pgmpy.inference import VariableElimination
    try:
        from pgmpy.models import DiscreteBayesianNetwork
    except ImportError:
        from pgmpy.models import BayesianNetwork as DiscreteBayesianNetwork
except ImportError:
    MaximumLikelihoodEstimator = None
    VariableElimination = None
    DiscreteBayesianNetwork = None

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "weatherAUS.csv"

STATIONS_PHASE1 = ["Sydney", "Newcastle", "Melbourne"]
COLS_BAYES = ["Location", "Cloud3pm", "RainTomorrow"]

BN_EDGES = [
    ("Pressure", "Cloud"),
    ("Cloud", "Humidity"),
    ("Pressure", "RainTomorrow"),
    ("Humidity", "RainTomorrow"),
]


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"No se encuentra {DATA_PATH}")
    return pd.read_csv(DATA_PATH, na_values=["NA"])


def tabla_bayes_por_estacion(frame: pd.DataFrame, location: str) -> pd.Series:
    sub = frame[frame["Location"] == location][COLS_BAYES].dropna()
    n = len(sub)
    if n == 0:
        return pd.Series({"n_registros": 0})

    lluvia_mañana = sub["RainTomorrow"] == "Yes"
    nubes = sub["Cloud3pm"] > 5

    n_lluvia = int(lluvia_mañana.sum())
    n_nubes = int(nubes.sum())

    p_lluvia = n_lluvia / n
    p_nubes_dado_lluvia = nubes[lluvia_mañana].mean() if n_lluvia > 0 else float("nan")
    p_nubes = n_nubes / n

    if p_nubes > 0:
        p_lluvia_dado_nubes = (p_nubes_dado_lluvia * p_lluvia) / p_nubes
    else:
        p_lluvia_dado_nubes = float("nan")

    return pd.Series(
        {
            "n_registros": n,
            "P(LluviaTomorrow)": p_lluvia,
            "P(Nubes|LluviaTomorrow)": p_nubes_dado_lluvia,
            "P(Nubes)": p_nubes,
            "P(LluviaTomorrow|Nubes)": p_lluvia_dado_nubes,
            "Delta_posterior_menos_prior": p_lluvia_dado_nubes - p_lluvia,
        }
    )


def conteos_fase1(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for loc in STATIONS_PHASE1:
        sub = frame[frame["Location"] == loc][COLS_BAYES].dropna()
        lluvia = sub["RainTomorrow"] == "Yes"
        nubes = sub["Cloud3pm"] > 5
        rows.append(
            {
                "Estación": loc,
                "n": len(sub),
                "n_lluvia_mañana": int(lluvia.sum()),
                "n_nubes": int(nubes.sum()),
                "n_nubes_y_lluvia": int((nubes & lluvia).sum()),
            }
        )
    return pd.DataFrame(rows)


def run_fase1(df: pd.DataFrame) -> None:
    print("=== Fase 1 — Teorema de Bayes ===")

    filas = {loc: tabla_bayes_por_estacion(df, loc) for loc in STATIONS_PHASE1}
    tabla = pd.DataFrame(filas).T
    print(tabla.to_string())
    print()

    print("Conteos de registros:")
    print(conteos_fase1(df).to_string(index=False))
    print()


def run_fase2(df: pd.DataFrame) -> None:
    print("=== Fase 2 — Naive Bayes (GaussianNB) ===")

    FEATURE_COLS = ["Cloud3pm", "Humidity3pm", "Pressure3pm", "RainToday"]
    TARGET = "RainTomorrow"

    df_nb = df.dropna(subset=[TARGET]).copy()
    num_cols = [c for c in ["Cloud3pm", "Humidity3pm", "Pressure3pm"] if c in FEATURE_COLS]
    cat_cols = [c for c in ["RainToday"] if c in FEATURE_COLS]

    preprocess = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    model_nb = Pipeline([("prep", preprocess), ("clf", GaussianNB())])

    X = df_nb[FEATURE_COLS]
    y = df_nb[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model_nb.fit(X_train, y_train)
    y_pred = model_nb.predict(X_test)

    print(classification_report(y_test, y_pred, digits=4))
    print("F1 (weighted):", f1_score(y_test, y_pred, average="weighted"))

    disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    disp.ax_.set_title("Naive Bayes — matriz de confusión")
    plt.tight_layout()
    plt.show()
    print()


def _raw_completo_bn(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(
        subset=["Pressure3pm", "Cloud3pm", "Humidity3pm", "RainTomorrow"]
    ).reset_index(drop=True)


def _discretizar_con_bins_train(
    raw: pd.DataFrame, raw_train_ref: pd.DataFrame
) -> pd.DataFrame:
    disc = pd.DataFrame(index=raw.index)
    q1p, q2p = raw_train_ref["Pressure3pm"].quantile([1 / 3, 2 / 3])
    disc["Pressure"] = pd.cut(
        raw["Pressure3pm"],
        bins=[-np.inf, q1p, q2p, np.inf],
        labels=["Low", "Med", "High"],
    )
    disc["Cloud"] = np.where(raw["Cloud3pm"] > 5, "Cloudy", "Clear")
    q1h, q2h = raw_train_ref["Humidity3pm"].quantile([1 / 3, 2 / 3])
    disc["Humidity"] = pd.cut(
        raw["Humidity3pm"],
        bins=[-np.inf, q1h, q2h, np.inf],
        labels=["Low", "Med", "High"],
    )
    disc["RainTomorrow"] = raw["RainTomorrow"].astype(str)
    return disc


def _guardar_grafo_bn(model, path: Path) -> None:
    g = nx.DiGraph()
    g.add_edges_from(model.edges())
    pos = nx.spring_layout(g, seed=42)
    plt.figure(figsize=(6, 4))
    nx.draw(
        g,
        pos,
        with_labels=True,
        node_color="#cfe2f3",
        node_size=2200,
        font_size=9,
        arrows=True,
        arrowsize=16,
    )
    plt.title("Red bayesiana — estructura (Fase 3)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def run_fase3(df: pd.DataFrame) -> None:
    print("=== Fase 3 — Red bayesiana (pgmpy) ===")

    if DiscreteBayesianNetwork is None:
        print("Instala pgmpy: pip install pgmpy\n")
        return

    raw_all = _raw_completo_bn(df)
    if len(raw_all) < 500:
        print("Muy pocas filas completas para ajustar la red; aborta Fase 3.\n")
        return

    train_raw, test_raw = train_test_split(
        raw_all,
        test_size=0.25,
        random_state=42,
        stratify=raw_all["RainTomorrow"],
    )
    train_bn = _discretizar_con_bins_train(train_raw, train_raw)
    test_bn = _discretizar_con_bins_train(test_raw, train_raw)
    ok_tr = train_bn.notna().all(axis=1)
    ok_te = test_bn.notna().all(axis=1)
    train_bn = train_bn.loc[ok_tr].reset_index(drop=True)
    train_raw = train_raw.loc[ok_tr].reset_index(drop=True)
    test_bn = test_bn.loc[ok_te].reset_index(drop=True)
    test_raw = test_raw.loc[ok_te].reset_index(drop=True)

    X_num_train = train_raw[["Pressure3pm", "Cloud3pm", "Humidity3pm"]].copy()
    X_num_test = test_raw[["Pressure3pm", "Cloud3pm", "Humidity3pm"]].copy()
    y_train = train_bn["RainTomorrow"]
    y_test = test_bn["RainTomorrow"]

    train_fit = train_bn.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        model = DiscreteBayesianNetwork(BN_EDGES)
        model.fit(train_fit, estimator=MaximumLikelihoodEstimator)

    fig_path = ROOT / "grafo_red_bayesiana.png"
    _guardar_grafo_bn(model, fig_path)
    print(f"Grafo guardado en: {fig_path}\n")

    infer = VariableElimination(model)

    qa = infer.query(
        variables=["RainTomorrow"],
        evidence={"Pressure": "Low", "Cloud": "Clear"},
    )
    print("Consulta (a): P(RainTomorrow | Pressure=Low, Cloud=Clear)")
    print(qa)
    names = qa.state_names["RainTomorrow"]
    vals = np.asarray(qa.values).ravel()
    p_yes_a = float(vals[list(names).index("Yes")]) if "Yes" in names else float("nan")
    print(f"  => P(RainTomorrow=Yes | evidencia) ~ {p_yes_a:.4f}\n")

    print("Consulta (b): marginales P(variable | RainTomorrow=Yes)")
    candidatos: list[tuple[str, str, float]] = []
    for var in ("Pressure", "Cloud", "Humidity"):
        qb = infer.query(variables=[var], evidence={"RainTomorrow": "Yes"})
        sn = qb.state_names[var]
        v = np.asarray(qb.values).ravel()
        j = int(np.argmax(v))
        estado_mode = sn[j]
        p_mode = float(v[j])
        candidatos.append((var, estado_mode, p_mode))
        print(qb)
        print(f"  Modo: {var}={estado_mode} con P ~ {p_mode:.4f}\n")

    ganador = max(candidatos, key=lambda t: t[2])
    print(
        "Interpretación (según el grafo y MLE, no causalidad real): "
        f"la asociación más fuerte con lluvia mañana la muestra "
        f"'{ganador[0]}={ganador[1]}' (P ~ {ganador[2]:.4f} en su marginal).\n"
    )

    rng = np.random.default_rng(42)
    n_test = len(test_bn)
    n_sample = min(5000, n_test)
    sub_pos = rng.choice(n_test, size=n_sample, replace=False)
    test_sub = test_bn.iloc[sub_pos]
    y_true = test_sub["RainTomorrow"].values
    X_ev = test_sub.drop(columns=["RainTomorrow"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        pred_bn = model.predict(X_ev)

    y_pred_bn = pred_bn["RainTomorrow"].values

    X_num_sub = X_num_test.iloc[sub_pos]
    gnb = GaussianNB()
    gnb.fit(X_num_train.values, y_train.values)
    y_pred_gnb = gnb.predict(X_num_sub.values)

    print(
        f"Comparación en submuestreo de test (n={n_sample}; mismas filas para ambos modelos)."
    )
    print("Red bayesiana (discreta, 3 predictores discretizados en el grafo):")
    print(classification_report(y_true, y_pred_bn, digits=4))
    print("Naive Bayes gaussiano (mismas 3 variables continuas sin discretizar):")
    print(classification_report(y_true, y_pred_gnb, digits=4))
    print(
        "F1 weighted — BN:",
        f1_score(y_true, y_pred_bn, average="weighted"),
        "| GNB:",
        f1_score(y_true, y_pred_gnb, average="weighted"),
    )


def main() -> None:
    df = load_data()
    print("Dataset:", df.shape, "\n")

    run_fase1(df)
    run_fase2(df)
    run_fase3(df)


if __name__ == "__main__":
    main()
