"""Classifica uma mensagem de suporte: categoria, confiança, prioridade e resposta sugerida.

Uso:
    python -m src.classificar "paguei o boleto e o servidor continua suspenso"

O modelo precisa ter sido treinado antes com: python -m src.treinar
"""

import argparse
import sys
from pathlib import Path

import joblib

from src.config import ARQ_MODELO, CATEGORIAS
from src.prioridade import definir_prioridade
from src.respostas import RESPOSTAS

# Abaixo dessa confiança, a sugestão é revisar o chamado manualmente.
CONFIANCA_MINIMA = 0.5


def carregar_modelo(caminho: Path = ARQ_MODELO) -> dict:
    """Lê o arquivo salvo pelo treino: {'modelo': Pipeline, 'nome': nome do modelo}."""
    if not caminho.exists():
        raise FileNotFoundError(f"Modelo não encontrado em {caminho}. Rode antes: python -m src.treinar")
    return joblib.load(caminho)


def classificar_mensagem(modelo, mensagem: str) -> dict:
    """Aplica o modelo e as regras de prioridade a uma mensagem."""
    probabilidades = modelo.predict_proba([mensagem])[0]
    ordem = probabilidades.argsort()[::-1]
    categoria = modelo.classes_[ordem[0]]
    confianca = float(probabilidades[ordem[0]])
    prioridade, motivo = definir_prioridade(mensagem, categoria)
    return {
        "categoria": categoria,
        "categoria_nome": CATEGORIAS[categoria],
        "confianca": confianca,
        "revisar": confianca < CONFIANCA_MINIMA,
        "prioridade": prioridade,
        "motivo_prioridade": motivo,
        "resposta": RESPOSTAS[categoria],
        "probabilidades": {modelo.classes_[i]: float(probabilidades[i]) for i in ordem},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mensagem", help="texto do chamado, entre aspas")
    argumentos = parser.parse_args()

    try:
        salvo = carregar_modelo()
    except FileNotFoundError as erro:
        sys.exit(str(erro))

    resultado = classificar_mensagem(salvo["modelo"], argumentos.mensagem)
    print(f"Categoria:  {resultado['categoria_nome']} (confiança {resultado['confianca']:.0%})")
    if resultado["revisar"]:
        print("            confiança baixa: revisar manualmente")
    print(f"Prioridade: {resultado['prioridade']} ({resultado['motivo_prioridade']})")
    print(f"Resposta sugerida:\n{resultado['resposta']}")


if __name__ == "__main__":
    main()
