"""Testes das regras de prioridade."""

import pytest

from src.prioridade import definir_prioridade


def test_ddos_e_sempre_alta():
    prioridade, motivo = definir_prioridade("o servidor está estranho", "ddos")
    assert prioridade == "alta"
    assert "DDoS" in motivo


@pytest.mark.parametrize(
    "mensagem",
    [
        "URGENTE: preciso mudar a senha do canal",
        "o server ta fora do ar",
        "fui cobrado duas vezes",
        "ngm consegue entrar no ts",  # gíria expandida antes de procurar o termo
        "Cobrança duplicada no cartão",  # acento removido antes de procurar o termo
    ],
)
def test_termo_de_urgencia_deixa_alta_em_qualquer_categoria(mensagem):
    prioridade, motivo = definir_prioridade(mensagem, "configuracao")
    assert prioridade == "alta"
    assert "termo de urgência" in motivo


@pytest.mark.parametrize("categoria", ["conexao", "financeiro", "cancelamento"])
def test_categorias_de_prioridade_media(categoria):
    assert definir_prioridade("bom dia, preciso de ajuda", categoria)[0] == "média"


@pytest.mark.parametrize("categoria", ["configuracao", "comercial"])
def test_duvidas_sem_urgencia_sao_baixa(categoria):
    assert definir_prioridade("como faço para mudar o banner?", categoria)[0] == "baixa"


def test_motivo_lista_os_termos_encontrados():
    _, motivo = definir_prioridade("urgente, caiu tudo no campeonato", "conexao")
    assert motivo == "termo de urgência na mensagem: urgente, caiu tudo, campeonato"
