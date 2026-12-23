"""Testes do gerador de chamados sintéticos."""

import random

import pandas as pd

from src.config import ARQ_CHAMADOS, QTD_POR_CATEGORIA
from src.gerar_dados import abreviar, gerar_chamados, inserir_erros


def test_mesma_semente_gera_os_mesmos_chamados():
    pd.testing.assert_frame_equal(gerar_chamados(semente=7), gerar_chamados(semente=7))


def test_semente_diferente_gera_mensagens_diferentes():
    assert not gerar_chamados(semente=1)["mensagem"].equals(gerar_chamados(semente=2)["mensagem"])


def test_quantidade_por_categoria_e_ids_unicos():
    chamados = gerar_chamados()
    assert chamados["categoria"].value_counts().to_dict() == QTD_POR_CATEGORIA
    assert chamados["id"].is_unique
    assert chamados["mensagem"].str.strip().ne("").all()


def test_parte_dos_chamados_e_ambigua():
    proporcao = gerar_chamados()["ambigua"].mean()
    assert 0.1 < proporcao < 0.35


def test_csv_versionado_e_igual_ao_gerado():
    # garante que data/chamados_sinteticos.csv pode ser refeito com python -m src.gerar_dados
    salvo = pd.read_csv(ARQ_CHAMADOS, encoding="utf-8")
    pd.testing.assert_frame_equal(salvo, gerar_chamados())


def test_abreviar_troca_so_palavras_inteiras():
    rng = random.Random(0)
    resultados = {abreviar("você está aqui para isso", rng) for _ in range(50)}
    assert "vc ta aqui pra isso" in resultados
    assert all("aqui" in r and "isso" in r for r in resultados)


def test_inserir_erros_mantem_numero_de_palavras_e_palavras_curtas():
    rng = random.Random(0)
    texto = "o servidor de voz caiu de novo hoje"
    com_erros = inserir_erros(texto, rng, taxa=1.0)
    assert com_erros != texto
    assert len(com_erros.split()) == len(texto.split())
    assert com_erros.split()[0] == "o"
