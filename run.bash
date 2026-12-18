#!/usr/bin/env bash
#SBATCH --job-name=my_little_job  # Job name
#SBATCH --time=3:00:00           # Time limit hrs:min:sec
#SBATCH -N 1                      # Number of nodes
#SBATCH --mail-type=ALL
#SBATCH --mail-user=reisdrj@gmail.com

set -ex

cd /sonic_home/davireis/Mestrado-Benchmarking

VENV_DIR=".venv-test"

if [ ! -d "$VENV_DIR" ]; then
    echo "Ambiente virtual não encontrado. Configurando o ambiente..."

    # Instala o uv apenas se ainda não estiver instalado
    if ! command -v uv >/dev/null 2>&1; then
        echo "Instalando uv..."
        curl -LsSf https://astral.sh/uv/install.sh | sh

        # Adiciona o diretório de instalação ao PATH desta sessão
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi

    # Cria o ambiente virtual
    /usr/bin/python3 -m venv "$VENV_DIR"

    # Ativa o ambiente e instala as dependências
    source "$VENV_DIR/bin/activate"
    uv sync --active
else
    echo "Ambiente virtual encontrado. Pulando instalação."
    source "$VENV_DIR/bin/activate"
fi

# Executa o benchmarking
echo "=============================================="
echo "RODANDO EXECUÇÃO"
python3 -u -m src.benchmark.main