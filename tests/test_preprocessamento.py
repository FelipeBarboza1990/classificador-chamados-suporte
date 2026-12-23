"""Testes do pré-processamento do texto."""

from src.preprocessamento import normalizar_texto, remover_acentos


def test_remover_acentos():
    assert remover_acentos("conexão instável, não é ação") == "conexao instavel, nao e acao"


def test_normalizar_texto_minusculo_sem_acento_e_sem_pontuacao():
    assert normalizar_texto("  O Servidor CAIU!!! Não consigo...  ") == "o servidor caiu nao consigo"


def test_normalizar_texto_expande_girias_e_abreviacoes():
    assert normalizar_texto("vc pode ver pq o ts ta caindo? ngm entra") == (
        "voce pode ver porque o teamspeak esta caindo ninguem entra"
    )


def test_normalizar_texto_nao_troca_parte_de_palavra():
    # "ta" vira "esta" só como palavra inteira; "tarde" e "porta" não mudam
    assert normalizar_texto("boa tarde, qual porta") == "boa tarde qual porta"


def test_normalizar_texto_troca_ip_url_e_numeros_por_marcadores():
    texto = "o ip 191.42.180.143:9987 deu ping 250ms, veja https://painel.exemplo.com/x?id=3"
    assert normalizar_texto(texto) == "o ip ip deu ping num ms veja url"


def test_normalizar_texto_ts3_vira_teamspeak_antes_de_tirar_numeros():
    assert normalizar_texto("meu TS3 caiu") == "meu teamspeak caiu"


def test_normalizar_texto_aceita_valor_nao_texto():
    assert normalizar_texto(123) == "num"
