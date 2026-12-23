from pathlib import Path
import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Ajuste para a pasta onde estão as subpastas com o nome de cada pessoa
DATASET_DIR = Path("dataset_faces")
OUTPUT_FILE = Path("embeddings_dataset.npz")
EXTENSOES_VALIDAS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))

    embeddings = []
    pessoas = []
    descartadas_sem_rosto = 0
    descartadas_varios_rostos = 0
    descartadas_invalidas = 0

    for pasta_pessoa in sorted(DATASET_DIR.iterdir()):
        if not pasta_pessoa.is_dir():
            continue

        fotos_pessoa = []
        for arquivo in sorted(pasta_pessoa.iterdir()):
            if arquivo.suffix.lower() not in EXTENSOES_VALIDAS:
                continue

            img = cv2.imread(str(arquivo))
            if img is None:
                descartadas_invalidas += 1
                continue

            faces = app.get(img)
            if len(faces) == 0:
                descartadas_sem_rosto += 1
                continue
            if len(faces) > 1:
                descartadas_varios_rostos += 1
                continue

            # Vetor de 512 dimensões já L2-normalizado
            fotos_pessoa.append(faces[0].normed_embedding.astype(np.float32))

        if len(fotos_pessoa) >= 2:
            for emb in fotos_pessoa:
                embeddings.append(emb)
                pessoas.append(pasta_pessoa.name)

    if not embeddings:
        raise RuntimeError(
            f"Nenhum rosto válido encontrado em '{DATASET_DIR.resolve()}'. "
            "Verifique se existem subpastas no formato <pessoa>/<foto.jpg>."
        )

    embeddings_arr = np.vstack(embeddings)
    pessoas_arr = np.array(pessoas)

    np.savez(OUTPUT_FILE, embeddings=embeddings_arr, pessoas=pessoas_arr)
    print(f"Salvo em {OUTPUT_FILE}")
    print(f"Pessoas válidas (>=2 fotos): {len(np.unique(pessoas_arr))}")
    print(f"Total de embeddings: {len(embeddings_arr)}")
    print(
        f"Descartes -> inválidas: {descartadas_invalidas} | "
        f"sem rosto: {descartadas_sem_rosto} | vários rostos: {descartadas_varios_rostos}"
    )


if __name__ == "__main__":
    main()
