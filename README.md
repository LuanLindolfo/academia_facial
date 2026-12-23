# Academia Facial — Reconhecimento Facial para Controle de Entrada

Sistema de reconhecimento facial baseado em **embeddings faciais** (`InsightFace / buffalo_l`, 512 dimensões) + **verificador binário** (`mesma pessoa = 1` vs. `pessoas diferentes = 0`) selecionado por validação cruzada e testes estatísticos (Shapiro-Wilk, ANOVA e Tukey HSD).

---

## Estrutura do Repositório

```text
academia_facial/
├── ml/
│   ├── extract_embeddings.py   # Limpa imagens, detecta rostos e gera embeddings_dataset.npz
│   └── train_verifier.py       # Benchmark, GridSearch, testes estatísticos, calibração e .sav
├── backend/
│   ├── api.py                  # API FastAPI + SQLite (cadastro com anexos, verificação e LGPD)
│   ├── requirements.txt        # Dependências do servidor
│   ├── Dockerfile              # Build opcional em container
│   ├── modelo_verificador.sav  # Gerado pelo train_verifier.py
│   └── config_modelo.json      # Threshold calibrado e metadados do modelo vencedor
└── mobile_flutter/
    ├── pubspec.yaml
    └── lib/main.dart           # App Android/iOS com câmera, anexos e gestão de alunos
```

### Resumo dos códigos

* **`ml/extract_embeddings.py`:** percorre `dataset_faces/<nome_da_pessoa>/<foto>`, descarta imagens inválidas, sem rosto ou com mais de um rosto e salva os vetores L2-normalizados em `embeddings_dataset.npz` (exige pelo menos 2 fotos válidas por pessoa).
* **`ml/train_verifier.py`:** separa os dados **por identidade** (sem *data leakage*), coloca `StandardScaler` dentro de um `Pipeline`, testa `LogisticRegression`, `SVC`, `KNeighborsClassifier`, `RandomForestClassifier` e `MLPClassifier`, executa validação cruzada repetida (30 rodadas) com Shapiro-Wilk, ANOVA e Tukey HSD, calibra o *threshold* para **FAR ≤ 1%** e gera `../backend/modelo_verificador.sav` e `../backend/config_modelo.json`.
* **`backend/api.py`:** expõe `/health`, `/alunos` (listagem, cadastro com múltiplas fotos + filtro de *outlier*, exclusão LGPD) e `/verificar` (compara o rosto capturado com o vetor médio de cada aluno e aplica regra de rejeição pelo *threshold*). Salva apenas os vetores numéricos no SQLite (`academia.db`), sem armazenar as fotos originais.
* **`mobile_flutter/lib/main.dart`:** aplicativo com duas abas (**Entrada** e **Alunos**), suporte a câmera e anexos da galeria, e configuração do IP do servidor pelo ícone de engrenagem.

---

## Comandos executados no Terminal do Colab (Bash)

> **Importante:** no terminal bash do Colab os comandos são executados **sem** `!` e **sem** `%`.

### 1. Clonar o repositório e entrar na pasta `ml`
```bash
ls
git clone https://github.com/LuanLindolfo/academia_facial.git
cd academia_facial/ml
```

### 2. Instalar dependências e conferir versões
```bash
pip install -q insightface onnxruntime opencv-python-headless scikit-learn scipy statsmodels pandas numpy
pip show numpy scikit-learn | grep -E "Name|Version"
```
Versões registradas no ambiente do Colab:
* `numpy==2.4.6`
* `scikit-learn==1.6.1`

### 3. Baixar o dataset do Kaggle (`vasukipatel/face-recognition-dataset`)
```bash
pip install -q kagglehub
python -c "
import os, kagglehub
path = kagglehub.dataset_download('vasukipatel/face-recognition-dataset')
print('\nCAMINHO:', path)
for root, dirs, files in os.walk(path):
    nivel = root.replace(path, '').count(os.sep)
    if nivel <= 2:
        print('  ' * nivel + os.path.basename(root) + f'/ ({len(files)} arq, {len(dirs)} pastas)')
"
```

### 4. Apontar `dataset_faces` para `Original Images/Original Images` (31 pessoas)
```bash
rm -rf dataset_faces
ln -s "/root/.cache/kagglehub/datasets/vasukipatel/face-recognition-dataset/versions/1/Original Images/Original Images" dataset_faces
ls dataset_faces | head -n 10
```

### 5. Extrair embeddings e treinar o verificador
```bash
python extract_embeddings.py
python train_verifier.py
```

---

## Próximos passos (local)

1. **Baixar do Colab** os arquivos gerados em `backend/`:
   * `modelo_verificador.sav`
   * `config_modelo.json`
   * *(Opcional)* `ml/embeddings_dataset.npz` para retreinar sem reprocessar as imagens.
2. **Alinhar versões** em `backend/requirements.txt` (`numpy==2.4.6` e `scikit-learn==1.6.1`) para evitar erro de compatibilidade ao carregar o `.sav`.
3. **Subir a API localmente:**
   ```bash
   cd backend
   python -m venv venv
   # Windows: venv\Scripts\activate  |  Linux/Mac: source venv/bin/activate
   pip install -r requirements.txt
   uvicorn api:app --host 0.0.0.0 --port 8000
   ```
4. **Testar no navegador:**
   * `http://localhost:8000/health`
   * `http://localhost:8000/docs`
5. **Conectar o app Flutter:** aponte o servidor para `http://SEU_IP_LOCAL:8000` (mesma rede Wi-Fi) ou `http://10.0.2.2:8000` no emulador Android. Para gerar o APK:
   ```bash
   cd mobile_flutter
   flutter build apk --release
   ```

---

## `.gitignore` recomendado

```gitignore
dataset_faces/
*.zip
*.npz
backend/academia.db
__pycache__/
*.pyc
venv/
.venv/
.env
mobile_flutter/build/
mobile_flutter/.dart_tool/
```
