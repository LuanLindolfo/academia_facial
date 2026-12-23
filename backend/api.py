import json
import pickle
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from insightface.app import FaceAnalysis

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "academia.db"
MODEL_PATH = BASE_DIR / "modelo_verificador.sav"
CONFIG_PATH = BASE_DIR / "config_modelo.json"

MIN_COS_OUTLIER = 0.30  # Coerência mínima entre fotos enviadas do mesmo aluno

face_app: FaceAnalysis | None = None
verificador = None
config_modelo: dict = {}
idx_classe_positiva: int = 1


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db():
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS alunos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nome TEXT NOT NULL,
                matricula TEXT UNIQUE NOT NULL,
                criado_em TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                aluno_id INTEGER NOT NULL,
                vetor BLOB NOT NULL,
                FOREIGN KEY (aluno_id) REFERENCES alunos(id) ON DELETE CASCADE
            );
            """
        )


def extrair_features_par(emb_a: np.ndarray, emb_b: np.ndarray) -> list[float]:
    diff = emb_a - emb_b
    cosseno = float(
        np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b) + 1e-8)
    )
    return [
        cosseno,
        float(np.linalg.norm(diff)),
        float(np.sum(np.abs(diff))),
        float(np.max(np.abs(diff))),
    ]


def extrair_embedding_bytes(conteudo: bytes, permitir_multiplos: bool = False) -> np.ndarray:
    arr = np.frombuffer(conteudo, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Arquivo de imagem inválido ou corrompido.")

    faces = face_app.get(img)
    if len(faces) == 0:
        raise HTTPException(status_code=400, detail="Nenhum rosto detectado na imagem.")
    if len(faces) > 1 and not permitir_multiplos:
        raise HTTPException(
            status_code=400,
            detail="Mais de um rosto encontrado. No cadastro, envie fotos individuais.",
        )

    # Na verificação, escolhe o rosto maior (mais próximo da câmera)
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return face.normed_embedding.astype(np.float32)


def normalizar_centroide(vetores: list[np.ndarray]) -> np.ndarray:
    media = np.mean(np.vstack(vetores), axis=0)
    return (media / (np.linalg.norm(media) + 1e-8)).astype(np.float32)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global face_app, verificador, config_modelo, idx_classe_positiva
    init_db()

    if not MODEL_PATH.exists() or not CONFIG_PATH.exists():
        raise RuntimeError("Execute train_verifier.py antes de iniciar a API.")

    with open(MODEL_PATH, "rb") as f:
        verificador = pickle.load(f)
    config_modelo = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    idx_classe_positiva = list(verificador.classes_).index(1)

    face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    face_app.prepare(ctx_id=-1, det_size=(640, 640))
    yield


app = FastAPI(title="API Reconhecimento Facial - Academia", lifespan=lifespan)

# Restrinja allow_origins em produção e adicione autenticação (API Key/JWT) fora da LAN
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "modelo": config_modelo.get("modelo_vencedor"),
        "threshold": config_modelo.get("threshold"),
    }


@app.get("/alunos")
def listar_alunos():
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT a.id, a.nome, a.matricula, a.criado_em, COUNT(e.id) AS total_fotos
            FROM alunos a
            LEFT JOIN embeddings e ON e.aluno_id = a.id
            GROUP BY a.id
            ORDER BY a.nome
            """
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/alunos", status_code=201)
async def cadastrar_aluno(
    nome: str = Form(...),
    matricula: str = Form(...),
    fotos: List[UploadFile] = File(...),
):
    if not fotos:
        raise HTTPException(status_code=400, detail="Envie ao menos uma foto do aluno.")

    vetores_brutos = []
    descartadas = []

    for foto in fotos:
        conteudo = await foto.read()
        try:
            emb = extrair_embedding_bytes(conteudo, permitir_multiplos=False)
            vetores_brutos.append((foto.filename, emb))
        except HTTPException as exc:
            descartadas.append({"arquivo": foto.filename, "motivo": exc.detail})

    if not vetores_brutos:
        raise HTTPException(
            status_code=400,
            detail={"mensagem": "Nenhuma foto válida para cadastro.", "descartadas": descartadas},
        )

    # Filtro de outlier: se há 3+ fotos, descarta anexos muito distantes do centroide
    if len(vetores_brutos) >= 3:
        centroide = normalizar_centroide([emb for _, emb in vetores_brutos])
        vetores_validos = []
        for nome_arq, emb in vetores_brutos:
            sim = float(np.dot(emb, centroide))
            if sim >= MIN_COS_OUTLIER:
                vetores_validos.append((nome_arq, emb))
            else:
                descartadas.append(
                    {"arquivo": nome_arq, "motivo": "Rosto inconsistente com as demais fotos (outlier)."}
                )
        if not vetores_validos:
            raise HTTPException(
                status_code=400,
                detail="As fotos enviadas não parecem ser da mesma pessoa.",
            )
    else:
        vetores_validos = vetores_brutos

    agora = datetime.now(timezone.utc).isoformat()
    try:
        with get_conn() as conn:
            cur = conn.execute(
                "INSERT INTO alunos (nome, matricula, criado_em) VALUES (?, ?, ?)",
                (nome.strip(), matricula.strip(), agora),
            )
            aluno_id = cur.lastrowid
            for _, emb in vetores_validos:
                conn.execute(
                    "INSERT INTO embeddings (aluno_id, vetor) VALUES (?, ?)",
                    (aluno_id, emb.tobytes()),
                )
            conn.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Já existe um aluno com essa matrícula.")

    return {
        "id": aluno_id,
        "nome": nome.strip(),
        "matricula": matricula.strip(),
        "fotos_aceitas": len(vetores_validos),
        "fotos_descartadas": descartadas,
    }


@app.delete("/alunos/{aluno_id}")
def remover_aluno(aluno_id: int):
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM alunos WHERE id = ?", (aluno_id,))
        conn.commit()
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Aluno não encontrado.")
    return {"mensagem": "Aluno e vetores biométricos removidos com sucesso."}


@app.post("/verificar")
async def verificar_entrada(foto: UploadFile = File(...)):
    conteudo = await foto.read()
    emb_probe = extrair_embedding_bytes(conteudo, permitir_multiplos=True)

    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT a.id, a.nome, a.matricula, e.vetor
            FROM alunos a
            JOIN embeddings e ON e.aluno_id = a.id
            """
        ).fetchall()

    if not rows:
        return {
            "autorizado": False,
            "mensagem": "Nenhum aluno cadastrado no sistema.",
            "confianca": 0.0,
            "threshold": float(config_modelo["threshold"]),
        }

    por_aluno: dict[int, dict] = {}
    for row in rows:
        aid = row["id"]
        if aid not in por_aluno:
            por_aluno[aid] = {
                "nome": row["nome"],
                "matricula": row["matricula"],
                "vetores": [],
            }
        por_aluno[aid]["vetores"].append(np.frombuffer(row["vetor"], dtype=np.float32))

    # Monta todas as comparações em um único lote para predict_proba
    ids_alunos = list(por_aluno.keys())
    features_lote = [
        extrair_features_par(emb_probe, normalizar_centroide(por_aluno[aid]["vetores"]))
        for aid in ids_alunos
    ]
    probs = verificador.predict_proba(np.array(features_lote, dtype=np.float32))[:, idx_classe_positiva]

    melhor_pos = int(np.argmax(probs))
    melhor_prob = float(probs[melhor_pos])
    threshold = float(config_modelo["threshold"])

    if melhor_prob >= threshold:
        aluno = por_aluno[ids_alunos[melhor_pos]]
        return {
            "autorizado": True,
            "aluno_id": ids_alunos[melhor_pos],
            "nome": aluno["nome"],
            "matricula": aluno["matricula"],
            "confianca": round(melhor_prob, 4),
            "threshold": round(threshold, 4),
            "mensagem": "Acesso liberado.",
        }

    return {
        "autorizado": False,
        "aluno_id": None,
        "nome": None,
        "matricula": None,
        "confianca": round(melhor_prob, 4),
        "threshold": round(threshold, 4),
        "mensagem": "Rosto não reconhecido.",
    }
