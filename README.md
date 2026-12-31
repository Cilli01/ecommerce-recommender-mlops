# E-commerce | Estimativa de transações por visitante

**Quanto as visualizações e as adições ao carrinho ajudam a estimar o número de transações de cada visitante?** Este projeto acadêmico compara cinco modelos de regressão usando o conjunto RetailRocket, com cerca de 2,75 milhões de eventos antes da filtragem.

| Resultado na validação | Modelo | Valor |
| --- | --- | ---: |
| Menor erro absoluto médio (MAE) | Random Forest | 0,1004 |
| Menor raiz do erro quadrático médio (RMSE) | KNN | 0,5891 |
| Maior R² | KNN | 0,8546 |

O Random Forest reduziu o erro absoluto médio em **50,2%** em relação ao modelo de referência (de 0,2017 para 0,1004). Quando erros grandes recebem peso maior, o KNN se destaca. A rede neural em PyTorch foi o modelo principal do desafio acadêmico.

**Limite da análise** — Os eventos são agregados por visitante no período observado. Prever compras futuras exigiria separar as janelas de observação e previsão no tempo. A recomendação de itens individuais permanece como possível extensão.

[Vídeo de demonstração](https://youtu.be/zhFcVT0Ukbw) · [Model card](docs/model_card.md) · [Engenharia de atributos](src/feature_eng.py)

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.14+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white" alt="MLflow">
  <img src="https://img.shields.io/badge/DVC-945DD6?logo=dvc&logoColor=white" alt="DVC">
  <img src="https://img.shields.io/badge/Maintained%3F-yes-green.svg" alt="Maintained">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License MIT">
</p>

## Do evento à estimativa

```mermaid
flowchart LR
    A["RetailRocket<br/>2,75 milhões de eventos"] --> B["Visitantes com<br/>3 ou mais interações"]
    B --> C["Visualizações e<br/>adições ao carrinho"]
    B --> D["Alvo<br/>Transações por visitante"]
    C --> E["Treino e validação<br/>de 5 modelos"]
    D --> E
    E --> F["Comparação<br/>MAE, RMSE e R²"]
    classDef input fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef result fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    class A,B input
    class E,F result
```

## 📌 Visão Geral

O pipeline usa **DVC** para versionar os dados e **MLflow** para registrar experimentos e modelos. Compara uma rede neural em **PyTorch** com quatro modelos de referência do **scikit-learn** usando MSE, RMSE, MAE e R².

## 🛠 Tech Stack

| Categoria | Tecnologia |
|---|---|
| **Linguagem** | Python 3.14+ |
| **Deep Learning** | PyTorch (MLP com Early Stopping) |
| **ML Baselines** | Scikit-Learn (Dummy, LR, KNN, RF) |
| **Gerenciamento de Deps** | uv + `pyproject.toml` |
| **Versionamento de Dados** | DVC (Data Version Control) |
| **Experiment Tracking** | MLflow (Tracking + Model Registry) |
| **Configuração** | Pydantic Settings (`.env`) |
| **Qualidade de Código** | Ruff + pre-commit |
| **Containerização** | Docker (multi-stage) |

## 📁 Estrutura do Projeto

```
ecommerce-recommender-mlops/
├── configs/                  # Arquivos de configuração
├── data/
│   ├── raw/                  # Dataset bruto (RetailRocket, versionado via DVC)
│   ├── processed/            # Dados limpos (gerado pelo pipeline)
│   └── features/             # Features agregadas (gerado pelo pipeline)
├── docs/
│   └── model_card.md         # Model Card detalhado
├── models/                   # Modelos treinados (versionados via DVC)
├── scripts/
│   └── validate_env.py       # Validação de variáveis de ambiente
├── src/
│   ├── __init__.py
│   ├── feature_eng.py        # Feature engineering (Stage 2)
│   ├── models.py             # Definição dos modelos (Factory Pattern)
│   ├── preprocess.py         # Pré-processamento (Stage 1)
│   ├── registry.py           # MLflow Model Registry
│   ├── settings.py           # Configuração com Pydantic Settings
│   ├── train.py              # Treinamento e avaliação (Stage 3)
│   └── utils.py              # Utilitários compartilhados
├── tests/
│   ├── test_metrics.py       # Testes de métricas
│   ├── test_models.py        # Testes de modelos
│   └── test_registry.py      # Testes do registry
├── .env                      # Variáveis de ambiente (não versionado)
├── .env.example              # Template das variáveis de ambiente
├── .pre-commit-config.yaml   # Hooks de pre-commit (Ruff)
├── dvc.yaml                  # Pipeline DVC (3 stages)
├── dvc.lock                  # Lock do pipeline (hashes dos dados)
├── Dockerfile                # Imagem Docker multi-stage do projeto
├── docker-compose.yml        # Serviços de treino e MLflow Server
└── pyproject.toml            # Dependências (prod + dev separadas)
```

## 🚀 Getting Started

### Pré-requisitos

- **Python 3.14+** — [Download](https://www.python.org/downloads/)
- **uv** — [Instalação](https://github.com/astral-sh/uv): `pip install uv`

### 1. Clonar o repositório

```bash
git clone https://github.com/Cilli01/ecommerce-recommender-mlops.git
cd ecommerce-recommender-mlops
git checkout daniel
```

### 2. Instalar dependências

```bash
uv sync
```

### 3. Configurar variáveis de ambiente

```bash
# Copiar o template (se o .env não existir)
cp .env.example .env
```

### 4. Validar o ambiente

```bash
uv run python scripts/validate_env.py
```

### 5. Baixar dados e modelos (DVC)

Os dados (~1 GB) e modelos treinados são versionados com **DVC** e armazenados no [DagsHub](https://dagshub.com/danielbispo3015/ecommerce-recomender-mlops).

```bash
# Configurar credenciais de leitura (token read-only)
uv run dvc remote modify storage --local auth basic
uv run dvc remote modify storage --local user "$DAGSHUB_USER"
uv run dvc remote modify storage --local password "$DAGSHUB_TOKEN"

# Baixar dados e modelos
uv run dvc pull
```

> Defina `DAGSHUB_USER` e `DAGSHUB_TOKEN` no ambiente local antes de executar os comandos. Use um token pessoal com acesso de leitura. Não inclua segredos no repositório.

### 6. Executar o pipeline completo

```bash
# No Windows, definir encoding UTF-8 (necessário para caracteres especiais nos logs)
# PowerShell:
$env:PYTHONIOENCODING = "utf-8"

# Executar os 3 stages do pipeline DVC
uv run dvc repro
```

### 7. Rodar os testes

```bash
uv run pytest
```
## 🐳 Execução com Docker

O projeto também pode ser executado em ambiente containerizado usando **Docker** e **Docker Compose**.

Essa abordagem padroniza o ambiente de execução, reduz problemas de configuração entre diferentes máquinas e facilita a execução dos serviços necessários para o pipeline, como o servidor do MLflow e o serviço de treinamento.

> Antes de executar os comandos abaixo, certifique-se de que o **Docker Desktop** está aberto e em execução.

### Construir a imagem Docker

```bash
docker build -t ecommerce-recommender:dev .
```

Esse comando cria a imagem Docker do projeto a partir do `Dockerfile` multi-stage.

### Validar o ambiente dentro do container

```bash
docker run --rm --env-file .env ecommerce-recommender:dev
```

Resultado esperado:

```bash
Ambiente validado com sucesso.
DATA_DIR=data/
MODEL_DIR=models/
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=ecommerce_recommender
```

### Subir o MLflow Server com Docker Compose

```bash
docker compose up -d mlflow-server
```

Após o serviço iniciar, acesse a interface do MLflow em:

```text
http://localhost:5000
```

Para verificar se o container está em execução e saudável:

```bash
docker compose ps
```

### Validar o serviço de treino via Docker Compose

```bash
docker compose run --rm train python scripts/validate_env.py
```

Dentro do Docker Compose, o serviço de treino usa o endereço interno do MLflow:

```bash
MLFLOW_TRACKING_URI=http://mlflow-server:5000
```

Isso permite que o container de treinamento se comunique corretamente com o container do MLflow Server.

### Executar o treinamento via Docker Compose

Antes de executar o treinamento completo, garanta que os dados foram baixados com DVC:

```bash
uv run dvc pull
```

Depois, execute:

```bash
docker compose run --rm train
```

Esse comando executa primeiro a validação do ambiente e, em seguida, roda o script de treinamento definido em `src/train.py`.

### Encerrar os containers

```bash
docker compose down
```

Esse comando encerra os containers criados pelo Docker Compose. O volume usado pelo MLflow permanece salvo, permitindo manter os dados de tracking entre execuções.

## ☁️ Deploy em Nuvem (VPS)

Na avaliação acadêmica, o MLflow foi hospedado temporariamente em uma VPS usando a mesma imagem Docker do projeto. Para reproduzir o experimento, use a execução local descrita acima.

**Como funciona:**

- [`docker-compose.prod.yml`](docker-compose.prod.yml) sobe o `mlflow-server` com a porta 5000 exposta publicamente, artefatos servidos via `--serve-artifacts` (permite logar modelos remotamente) e `restart: unless-stopped`.
- [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml) roda lint + testes em todo PR/push e, a cada push na `main` (exceto mudanças só em documentação), builda a imagem e sobe/atualiza o `mlflow-server` na VPS via SSH.
- O treino dos 5 modelos **não** roda na VPS (ela tem só 1 vCPU, insuficiente para treinar a MLP em tempo hábil). Em vez disso, o Model Registry é populado rodando `src/train.py` localmente com `MLFLOW_TRACKING_URI` apontando para a URL pública acima — o treino local publica runs, métricas e artefatos diretamente no MLflow da VPS.

## 🔄 Pipeline DVC

O pipeline é definido no [`dvc.yaml`](dvc.yaml) com 3 stages reprodutíveis:

```
preprocess → feature_eng → train
```

| Stage | Script | Entrada | Saída |
|---|---|---|---|
| `preprocess` | `src/preprocess.py` | `data/raw/events.csv` | `data/processed/events_clean.csv` |
| `feature_eng` | `src/feature_eng.py` | `data/processed/events_clean.csv` | `data/features/user_features.csv` |
| `train` | `src/train.py` | `data/features/user_features.csv` | `models/*.joblib`, `models/*.pth` |

**Comandos úteis:**

```bash
uv run dvc repro          # Executar pipeline completo (pula stages sem mudanças)
uv run dvc status         # Verificar se algum stage precisa ser re-executado
uv run dvc dag            # Visualizar o DAG do pipeline
```

## 📊 Dados

**Fonte:** [RetailRocket E-commerce Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) — ~2,75M interações reais de um e-commerce (2015).

| Atributo | Valor |
|---|---|
| Eventos totais | ~2,75M |
| Visitantes únicos | ~1,4M |
| Itens únicos | ~235K |
| Tipos de evento | `view`, `addtocart`, `transaction` |
| Filtro aplicado | Usuários com ≥ 3 interações |

**Features geradas** (por usuário):

| Feature | Tipo | Descrição |
|---|---|---|
| `view` | int | Contagem de visualizações |
| `addtocart` | int | Contagem de adições ao carrinho |
| `transaction` | int | **Target** — contagem de transações |

## 🤖 Modelos e Resultados

5 modelos treinados e comparados no conjunto de validação (20%, `random_state=42`):

| Modelo | MSE ↓ | RMSE ↓ | MAE ↓ | R² ↑ |
|---|---|---|---|---|
| `DummyRegressor` (sanity) | 2,3864 | 1,5448 | 0,2017 | -0,0000 |
| `LinearRegression` | 0,6039 | 0,7771 | 0,2170 | 0,7469 |
| **`MLP` (PyTorch)** | 0,4913 | 0,7009 | 0,1143 | 0,7941 |
| `RandomForestRegressor` | 0,3726 | 0,6104 | 0,1004 | 0,8439 |
| `KNeighborsRegressor` | 0,3470 | 0,5891 | 0,1060 | 0,8546 |

> ↓ menor é melhor · ↑ maior é melhor

Para detalhes completos sobre arquitetura, limitações, vieses e próximos passos, consulte o [Model Card](docs/model_card.md).

## 📈 MLflow Tracking

O pipeline loga automaticamente parâmetros, métricas e artefatos no MLflow.

```bash
# Iniciar o MLflow UI (após executar o pipeline)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

# Acessar: http://localhost:5000
```

**Modelos registrados no Model Registry:**

| Nome no Registry | Algoritmo | Stage |
|---|---|---|
| `ecommerce-recommender-dummy` | DummyRegressor | Production |
| `ecommerce-recommender-lr` | LinearRegression | Production |
| `ecommerce-recommender-knn` | KNeighborsRegressor | Production |
| `ecommerce-recommender-rf` | RandomForestRegressor | Production |
| `ecommerce-recommender-mlp` | MLP (PyTorch) | Production |

## 📄 Licença

Este projeto está licenciado sob a [MIT License](LICENSE).
