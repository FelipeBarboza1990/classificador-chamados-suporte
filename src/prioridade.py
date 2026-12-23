"""Regras de prioridade do chamado (alta, média, baixa).

A prioridade não vem do modelo: são regras escritas à mão, fáceis de explicar e de
mudar, do jeito que eu fazia no suporte da TS3 Smart.

1. Alta: servidor fora do ar/ataque (categoria DDoS) ou mensagem com termo de
   urgência (ex.: "urgente", "fora do ar", "cobrado duas vezes").
2. Média: problemas que afetam o uso ou o dinheiro do cliente (conexão,
   financeiro, cancelamento).
3. Baixa: dúvidas (configuração, comercial) sem termo de urgência.
"""

from src.preprocessamento import normalizar_texto

# Termos já no formato de normalizar_texto (minúsculo, sem acento, gírias expandidas).
TERMOS_URGENCIA = [
    "urgente",
    "fora do ar",
    "caiu tudo",
    "ninguem consegue entrar",
    "ninguem entra",
    "todo mundo caiu",
    "cobrado duas vezes",
    "cobranca duplicada",
    "campeonato",
]

CATEGORIAS_ALTA = {"ddos"}
CATEGORIAS_MEDIA = {"conexao", "financeiro", "cancelamento"}


def definir_prioridade(mensagem: str, categoria: str) -> tuple[str, str]:
    """Retorna (prioridade, motivo) a partir do texto e da categoria prevista."""
    texto = normalizar_texto(mensagem)
    termos = [termo for termo in TERMOS_URGENCIA if termo in texto]
    if categoria in CATEGORIAS_ALTA:
        return "alta", "categoria DDoS/instabilidade: servidor do cliente pode estar fora do ar"
    if termos:
        return "alta", f"termo de urgência na mensagem: {', '.join(termos)}"
    if categoria in CATEGORIAS_MEDIA:
        return "média", "afeta o uso do servidor ou o pagamento do cliente"
    return "baixa", "dúvida sem sinal de urgência"
