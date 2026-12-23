"""Testes do treino e da classificação, com os dados sintéticos gerados em memória."""

import pytest

from src.classificar import classificar_mensagem
from src.config import CATEGORIAS
from src.gerar_dados import gerar_chamados
from src.treinar import (
    acuracia_por_ambiguidade,
    avaliar,
    com_probabilidade,
    criar_modelos,
    dividir_treino_teste,
    treinar_baseline,
)


@pytest.fixture(scope="module")
def divisao():
    return dividir_treino_teste(gerar_chamados())


@pytest.fixture(scope="module")
def metricas_baseline(divisao):
    treino, teste = divisao
    baseline = treinar_baseline(treino["mensagem"], treino["categoria"])
    return avaliar(teste["categoria"], baseline.predict(teste["mensagem"]))


def test_divisao_estratificada_mantem_proporcao(divisao):
    treino, teste = divisao
    assert len(teste) == 150
    proporcao_treino = treino["categoria"].value_counts(normalize=True)
    proporcao_teste = teste["categoria"].value_counts(normalize=True)
    assert (proporcao_treino - proporcao_teste).abs().max() < 0.01


@pytest.mark.parametrize("nome", ["Regressão Logística", "Naive Bayes", "LinearSVC"])
def test_cada_modelo_supera_o_baseline_no_teste(divisao, metricas_baseline, nome):
    treino, teste = divisao
    modelo = criar_modelos()[nome].fit(treino["mensagem"], treino["categoria"])
    metricas = avaliar(teste["categoria"], modelo.predict(teste["mensagem"]))
    assert metricas["teste_acuracia"] > metricas_baseline["teste_acuracia"] + 0.4
    assert metricas["teste_f1_macro"] > metricas_baseline["teste_f1_macro"] + 0.5


def test_modelo_calibrado_classifica_mensagem_clara(divisao):
    treino, _ = divisao
    modelo = com_probabilidade(criar_modelos()["LinearSVC"]).fit(treino["mensagem"], treino["categoria"])

    resultado = classificar_mensagem(modelo, "quero cancelar meu servidor, nao vou mais usar")

    assert resultado["categoria"] == "cancelamento"
    assert resultado["prioridade"] == "média"
    assert sum(resultado["probabilidades"].values()) == pytest.approx(1.0)
    assert set(resultado["probabilidades"]) == set(CATEGORIAS)
    assert resultado["confianca"] == max(resultado["probabilidades"].values())


def test_acuracia_por_ambiguidade_separa_claras_e_ambiguas(divisao):
    _, teste = divisao
    resumo = acuracia_por_ambiguidade(teste, teste["categoria"].to_numpy())
    assert resumo["acuracia"].tolist() == [1.0, 1.0]
    assert resumo["mensagens"].sum() == len(teste)
