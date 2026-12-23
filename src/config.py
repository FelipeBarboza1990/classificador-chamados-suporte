"""Configurações do projeto: caminhos, categorias e parâmetros fixos."""

import logging
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_DATA = RAIZ / "data"
DIR_DOCS = RAIZ / "docs"
DIR_REPORTS = RAIZ / "reports"
DIR_MODELS = RAIZ / "models"

ARQ_CHAMADOS = DIR_DATA / "chamados_sinteticos.csv"
ARQ_MODELO = DIR_MODELS / "modelo.joblib"

# Semente única para o gerador, a divisão treino/teste e a validação cruzada.
SEMENTE = 42
TAMANHO_TESTE = 0.25
FOLDS_CV = 5

# Categoria (rótulo usado no CSV e no modelo) -> nome exibido para o usuário.
CATEGORIAS = {
    "financeiro": "Financeiro / pagamento",
    "conexao": "Conexão / lag / queda",
    "configuracao": "Configuração / permissões",
    "ddos": "DDoS / instabilidade",
    "cancelamento": "Cancelamento",
    "comercial": "Dúvida comercial / upgrade",
}

# Quantidade de chamados por categoria no conjunto sintético (total 600).
# A proporção é desbalanceada de propósito, como num suporte de verdade:
# problema de conexão e dúvida de configuração chegam mais que cancelamento.
QTD_POR_CATEGORIA = {
    "conexao": 130,
    "configuracao": 120,
    "financeiro": 110,
    "comercial": 90,
    "ddos": 80,
    "cancelamento": 70,
}


def configurar_log() -> None:
    """Configura o logging dos scripts (hora, nível e mensagem)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
