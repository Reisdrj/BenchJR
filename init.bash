#!/usr/bin/env bash

set -e

# echo "==> Criando projeto com uv..."

# # Inicializa o projeto sem criar código desnecessário
# uv init --bare --python 3.11

# echo "==> Criando ambiente virtual..."

# uv venv

# echo "==> Criando estrutura de diretórios..."

mkdir -p \
    data/interim \
    data/processed/dpgnn \
    models/dpgnn \
    src/datasets \
    src/evaluation \
    src/benchmark \
    src/interfaces \
    utils \
    configs/datasets \
    configs/experiments \
    results \
    tests

echo "==> Criando arquivos Python..."

touch \
    src/__init__.py \
    src/datasets/__init__.py \
    src/evaluation/__init__.py \
    src/benchmark/__init__.py \
    src/interfaces/__init__.py \
    utils/__init__.py \
    models/dpgnn/__init__.py

echo "==> Instalando dependências básicas..."

uv add \
    pandas \
    numpy \
    pyarrow \
    pyyaml \
    scikit-learn

echo "==> Criando .gitignore..."

cat > .gitignore <<'EOF'
# Python
__pycache__/
*.py[cod]
*.so

# Virtual environment
.venv/

# UV
.uv/

# IDE
.vscode/
.idea/

# Jupyter
.ipynb_checkpoints/

# Logs
*.log

# Benchmark results
results/*

# Processed/intermediate data
data/interim/*
data/processed/*

# Keep directory structure
!data/interim/.gitkeep
!data/processed/.gitkeep
!data/processed/dpgnn/.gitkeep

# Large datasets
*.zip

# OS
.DS_Store
EOF

echo "==> Criando arquivos .gitkeep..."

touch \
    data/interim/.gitkeep \
    data/processed/.gitkeep \
    data/processed/dpgnn/.gitkeep

echo "==> Criando README..."

cat > README.md <<'EOF'
# Job Recommendation Benchmarking

Framework for benchmarking job recommendation and person-job fit models.

## Structure

- `data/` - datasets
- `models/` - model-specific implementations and adapters
- `src/` - core benchmarking framework
- `utils/` - generic utilities
- `configs/` - dataset and experiment configurations
- `results/` - experiment results
- `tests/` - tests
EOF

echo ""
echo "========================================="
echo " Projeto criado com sucesso!"
echo "========================================="
echo ""
echo "Ambiente virtual:"
echo "  .venv/"
echo ""
echo "Para ativar:"
echo "  source .venv/bin/activate"
echo ""
echo "Para verificar:"
echo "  uv run python --version"
echo ""
echo "Para adicionar dependências:"
echo "  uv add <pacote>"
echo ""