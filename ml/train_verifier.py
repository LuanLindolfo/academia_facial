import json
import pickle
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, shapiro
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import KFold, ParameterGrid, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from statsmodels.stats.multicomp import MultiComparison

DATASET_NPZ = Path("embeddings_dataset.npz")
OUT_MODEL = Path("../backend/modelo_verificador.sav")
OUT_CONFIG = Path("../backend/config_modelo.json")

SEED = 42
TARGET_FAR = 0.01  # Máximo 1% de chance de aceitar pessoa diferente no teste
MAX_POS_POR_PESSOA = 30  # Evita que alguém com muitas fotos domine o dataset
N_RODADAS_ESTAT = 30


def extrair_features_par(emb_a: np.ndarray, emb_b: np.ndarray) -> list[float]:
    diff = emb_a - emb_b
    cosseno = float(
        np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b) + 1e-8)
    )
    euclidiana = float(np.linalg.norm(diff))
    manhattan = float(np.sum(np.abs(diff)))
    chebyshev = float(np.max(np.abs(diff)))
    return [cosseno, euclidiana, manhattan, chebyshev]


def gerar_pares(
    embeddings: np.ndarray,
    pessoas: np.ndarray,
    ids_selecionados: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    indices_por_pessoa = {
        pid: np.where(pessoas == pid)[0] for pid in ids_selecionados
    }

    X_pos, y_pos = [], []
    for pid, idxs in indices_por_pessoa.items():
        todos_pares = list(combinations(idxs, 2))
        if len(todos_pares) > MAX_POS_POR_PESSOA:
            escolhidos = rng.choice(len(todos_pares), size=MAX_POS_POR_PESSOA, replace=False)
            todos_pares = [todos_pares[k] for k in escolhidos]
        for i, j in todos_pares:
            X_pos.append(extrair_features_par(embeddings[i], embeddings[j]))
            y_pos.append(1)

    X_neg, y_neg = [], []
    ids_lista = list(indices_por_pessoa.keys())
    for _ in range(len(X_pos)):
        p1, p2 = rng.choice(ids_lista, size=2, replace=False)
        i = rng.choice(indices_por_pessoa[p1])
        j = rng.choice(indices_por_pessoa[p2])
        X_neg.append(extrair_features_par(embeddings[i], embeddings[j]))
        y_neg.append(0)

    X = np.array(X_pos + X_neg, dtype=np.float32)
    y = np.array(y_pos + y_neg, dtype=np.int32)
    return X, y


def probs_classe_positiva(modelo, X: np.ndarray) -> np.ndarray:
    idx_pos = list(modelo.classes_).index(1)
    return modelo.predict_proba(X)[:, idx_pos]


def main():
    dados = np.load(DATASET_NPZ, allow_pickle=False)
    embeddings = dados["embeddings"]
    pessoas = dados["pessoas"]
    ids_unicos = np.unique(pessoas)

    if len(ids_unicos) < 10:
        raise ValueError("Use pelo menos 10 pessoas diferentes para validação confiável.")

    # 80% das pessoas para desenvolvimento/seleção; 20% intocadas para teste final
    dev_ids, test_ids = train_test_split(ids_unicos, test_size=0.20, random_state=SEED)

    # 5 folds disjuntos por identidade para o GridSearch sem vazamento
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    folds_dev = []
    for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(dev_ids)):
        rng_fold = np.random.default_rng(SEED + fold_idx)
        X_tr, y_tr = gerar_pares(embeddings, pessoas, dev_ids[tr_idx], rng_fold)
        X_va, y_va = gerar_pares(embeddings, pessoas, dev_ids[va_idx], rng_fold)
        folds_dev.append((X_tr, y_tr, X_va, y_va))

    candidatos = {
        "logistica": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=1, max_iter=1000))]),
            {"clf__C": [0.5, 1.0, 2.0], "clf__solver": ["lbfgs"]},
        ),
        "svm": (
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(probability=True, random_state=1))]),
            {"clf__C": [1.0, 2.0], "clf__kernel": ["rbf", "linear"]},
        ),
        "knn": (
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [3, 5, 10], "clf__p": [1, 2]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=0),
            {"n_estimators": [50, 100], "criterion": ["gini", "entropy"], "min_samples_split": [2, 5]},
        ),
        "rede_neural": (
            Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(max_iter=1000, random_state=0))]),
            {"clf__hidden_layer_sizes": [(16, 16), (32,)], "clf__activation": ["relu", "tanh"], "clf__solver": ["adam"]},
        ),
    }

    print("=== Etapa 1: GridSearch por identidades disjuntas ===")
    melhores_pipelines = {}
    for nome, (pipe_base, grade) in candidatos.items():
        melhor_auc = -1.0
        melhores_params = None
        for params in ParameterGrid(grade):
            aucs = []
            for X_tr, y_tr, X_va, y_va in folds_dev:
                modelo = clone(pipe_base).set_params(**params)
                modelo.fit(X_tr, y_tr)
                aucs.append(roc_auc_score(y_va, probs_classe_positiva(modelo, X_va)))
            media_auc = float(np.mean(aucs))
            if media_auc > melhor_auc:
                melhor_auc = media_auc
                melhores_params = params
        melhores_pipelines[nome] = clone(pipe_base).set_params(**melhores_params)
        print(f"  {nome:14s} | AUC={melhor_auc:.4f} | params={melhores_params}")

    print(f"\n=== Etapa 2: Validação cruzada repetida ({N_RODADAS_ESTAT} rodadas) ===")
    resultados = {nome: [] for nome in melhores_pipelines}
    for rodada in range(N_RODADAS_ESTAT):
        tr_ids, va_ids = train_test_split(dev_ids, test_size=0.25, random_state=rodada)
        rng_r = np.random.default_rng(1000 + rodada)
        X_tr, y_tr = gerar_pares(embeddings, pessoas, tr_ids, rng_r)
        X_va, y_va = gerar_pares(embeddings, pessoas, va_ids, rng_r)
        for nome, pipe in melhores_pipelines.items():
            modelo = clone(pipe)
            modelo.fit(X_tr, y_tr)
            resultados[nome].append(roc_auc_score(y_va, probs_classe_positiva(modelo, X_va)))

    df_res = pd.DataFrame(resultados)
    print(df_res.describe().loc[["mean", "std", "min", "max"]])

    print("\n=== Etapa 3: Testes estatísticos (Shapiro-Wilk, ANOVA, Tukey) ===")
    for nome in df_res.columns:
        _, p_val = shapiro(df_res[nome])
        print(f"  Shapiro {nome:14s}: p={p_val:.4f}")

    p_anova = f_oneway(*[df_res[col].values for col in df_res.columns])
    print(f"  ANOVA p-value = {p_anova.pvalue:.6f}")
    if p_anova.pvalue <= 0.05:
        print("  Hipótese nula rejeitada: há diferença estatística entre os algoritmos.")
        df_tukey = pd.DataFrame(
            [{"score": v, "algoritmo": col} for col in df_res.columns for v in df_res[col]]
        )
        print(MultiComparison(df_tukey["score"], df_tukey["algoritmo"]).tukeyhsd())
    else:
        print("  Sem evidência estatística suficiente para rejeitar igualdade entre os algoritmos.")

    # Escolha pelo maior AUC médio (desempate pelo menor desvio padrão)
    vencedor = sorted(
        df_res.columns,
        key=lambda col: (df_res[col].mean(), -df_res[col].std()),
        reverse=True,
    )[0]
    print(f"\n>>> Modelo vencedor: {vencedor} (AUC médio={df_res[vencedor].mean():.4f})")

    # Calibração de threshold no conjunto de teste com pessoas inéditas
    rng_dev = np.random.default_rng(SEED)
    X_dev, y_dev = gerar_pares(embeddings, pessoas, dev_ids, rng_dev)
    X_test, y_test = gerar_pares(embeddings, pessoas, test_ids, rng_dev)

    modelo_teste = clone(melhores_pipelines[vencedor])
    modelo_teste.fit(X_dev, y_dev)
    probs_test = probs_classe_positiva(modelo_teste, X_test)

    fpr, tpr, thresholds = roc_curve(y_test, probs_test)
    validos = np.where((fpr <= TARGET_FAR) & np.isfinite(thresholds))[0]
    if len(validos) > 0:
        melhor_idx = validos[np.argmax(tpr[validos])]
    else:
        melhor_idx = int(np.argmin(fpr))

    threshold = float(thresholds[melhor_idx])
    far_real = float(fpr[melhor_idx])
    frr_real = float(1.0 - tpr[melhor_idx])
    preds_test = (probs_test >= threshold).astype(int)

    print(f"\n=== Etapa 4: Avaliação final (pessoas inéditas) ===")
    print(f"Threshold calibrado: {threshold:.4f} | FAR={far_real:.4f} | FRR={frr_real:.4f}")
    print("Matriz de confusão:\n", confusion_matrix(y_test, preds_test))
    print(classification_report(y_test, preds_test, target_names=["Diferente (0)", "Mesma (1)"]))

    # Retreino final na base completa (mesma prática do notebook antes do pickle.dump)
    X_full, y_full = gerar_pares(embeddings, pessoas, ids_unicos, np.random.default_rng(SEED))
    modelo_final = clone(melhores_pipelines[vencedor])
    modelo_final.fit(X_full, y_full)

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_MODEL, "wb") as f:
        pickle.dump(modelo_final, f)

    config = {
        "modelo_vencedor": vencedor,
        "threshold": threshold,
        "target_far": TARGET_FAR,
        "far_teste": far_real,
        "frr_teste": frr_real,
        "extrator": "insightface:buffalo_l",
        "features": ["cosseno", "euclidiana", "manhattan", "chebyshev"],
        "classes": [int(c) for c in modelo_final.classes_],
    }
    OUT_CONFIG.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSalvos: {OUT_MODEL} e {OUT_CONFIG}")


if __name__ == "__main__":
    main()
