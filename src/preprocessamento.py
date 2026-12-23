"""Pré-processamento do texto dos chamados, usado antes do TF-IDF.

Mensagens de suporte chegam escritas como no chat: sem acento, com abreviações
("vc", "pq", "ta") e com IPs e números que não ajudam a dizer o assunto. A função
normalizar_texto deixa tudo num formato único para o modelo.
"""

import re
import unicodedata

# Abreviações e gírias comuns no suporte -> forma escrita por extenso (sem acento).
GIRIAS = {
    "vc": "voce",
    "vcs": "voces",
    "pq": "porque",
    "q": "que",
    "n": "nao",
    "tb": "tambem",
    "tbm": "tambem",
    "ta": "esta",
    "tao": "estao",
    "to": "estou",
    "pra": "para",
    "pfv": "por favor",
    "pf": "por favor",
    "obg": "obrigado",
    "vlw": "valeu",
    "mt": "muito",
    "mto": "muito",
    "hj": "hoje",
    "ngm": "ninguem",
    "td": "tudo",
    "server": "servidor",
    "sv": "servidor",
    "ts": "teamspeak",
    "ts3": "teamspeak",
}

PADRAO_URL = re.compile(r"https?://\S+|www\.\S+")
PADRAO_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
PADRAO_NUMERO = re.compile(r"\d+")
PADRAO_PALAVRA = re.compile(r"[a-z0-9]+")


def remover_acentos(texto: str) -> str:
    """Remove acentos e cedilha ('ação' -> 'acao')."""
    decomposto = unicodedata.normalize("NFKD", texto)
    return decomposto.encode("ascii", "ignore").decode("ascii")


def normalizar_texto(texto: str) -> str:
    """Deixa o texto minúsculo, sem acento, com gírias expandidas e IPs/URLs/números trocados por marcadores.

    Exemplo: 'Vc pode ver o IP 10.0.0.1:9987?? ta caindo' -> 'voce pode ver o ip ip esta caindo'
    """
    texto = remover_acentos(str(texto).lower())
    texto = PADRAO_URL.sub(" url ", texto)
    texto = PADRAO_IP.sub(" ip ", texto)
    palavras = [GIRIAS.get(palavra, palavra) for palavra in PADRAO_PALAVRA.findall(texto)]
    texto = PADRAO_NUMERO.sub(" num ", " ".join(palavras))
    return " ".join(texto.split())
