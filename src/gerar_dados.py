"""Gera o conjunto SINTÉTICO de chamados de suporte (data/chamados_sinteticos.csv).

As mensagens reais de clientes da TS3 Smart são privadas e não podem ser publicadas.
Este gerador monta mensagens parecidas com as que chegam no suporte de uma hospedagem
de TeamSpeak 3, a partir de frases-modelo por categoria, com:
- saudações, detalhes (slots, valores, IP, ping) e despedidas variadas;
- gírias e abreviações (vc, pq, ta, mt), falta de acento e erros de digitação;
- uma parte de mensagens ambíguas, que misturam duas categorias ou são vagas.

A semente é fixa: rodar de novo gera exatamente o mesmo arquivo.

Uso:
    python -m src.gerar_dados
"""

import random
import unicodedata

import pandas as pd

from src.config import ARQ_CHAMADOS, QTD_POR_CATEGORIA, SEMENTE

# Frases principais de cada categoria. {chaves} são preenchidas com valores aleatórios.
FRASES = {
    "financeiro": [
        "paguei o boleto e o servidor ainda está suspenso",
        "fiz o pix ontem e até agora não liberou",
        "fui cobrado duas vezes esse mês",
        "a fatura veio com valor diferente do combinado",
        "preciso da nota fiscal do mês passado",
        "o cartão foi recusado na renovação",
        "quero trocar a forma de pagamento para pix",
        "o boleto venceu, consigo gerar outro?",
        "minha mensalidade aumentou sem aviso",
        "mandei o comprovante e ninguém deu baixa",
        "o servidor foi bloqueado por falta de pagamento mas eu já paguei",
        "quero o estorno da cobrança duplicada",
        "a fatura de R$ {valor},00 não bate com o meu plano",
        "o pagamento consta como pendente no painel",
        "pode mandar a segunda via do boleto?",
        "debitou no cartão mas a renovação não foi confirmada",
    ],
    "conexao": [
        "está dando lag no servidor desde ontem",
        "a voz está picotando muito",
        "fico caindo do servidor toda hora",
        "ping alto, {ms}ms, antes era 30",
        "não consigo conectar, aparece failed to connect to server",
        "a galera está reclamando de delay na voz",
        "minha conexão com o ts cai a cada {minutos} minutos",
        "o áudio fica robotizado quando tem muita gente falando",
        "aparece connection lost toda hora",
        "dá timeout quando eu tento entrar",
        "perda de pacote alta no ts, uns {perda}%",
        "o servidor demora muito para conectar",
        "só eu estou com lag, os outros estão normais",
        "minha voz chega atrasada para os outros",
        "o ts desconecta e reconecta sozinho",
        "travando a voz na hora da partida",
    ],
    "configuracao": [
        "como dou permissão de admin para um amigo",
        "perdi a privilege key do server admin",
        "não consigo criar canal, diz insufficient client permissions",
        "como coloco senha num canal",
        "quero mudar o nome do servidor",
        "como configuro o banner e o ícone do servidor",
        "o grupo de moderador não consegue mover ninguém",
        "como faço backup das configurações e dos canais",
        "preciso resetar as permissões que eu baguncei",
        "como configuro a mensagem de boas-vindas",
        "como habilito o envio de arquivos no servidor",
        "o token de admin não funciona",
        "quero colocar um bot de música, qual porta eu libero",
        "como crio um grupo de servidor novo com ícone",
        "como deixo um canal só para membros registrados",
        "esqueci como acessa o painel de controle",
    ],
    "ddos": [
        "o servidor caiu do nada, acho que é ataque",
        "tomamos ddos de novo",
        "todo mundo caiu ao mesmo tempo",
        "o servidor fica on e off, muito instável",
        "estão derrubando nosso servidor",
        "um cara de outro clã ameaçou derrubar o ts e logo depois caiu",
        "o servidor está fora do ar",
        "instabilidade geral, ninguém consegue entrar",
        "o painel mostra tráfego muito alto",
        "flood de conexões, vários clientes fake entrando",
        "o ts reinicia sozinho várias vezes por dia",
        "a proteção anti ddos está ativa? derrubaram de novo",
        "caiu tudo no meio do campeonato",
        "o servidor sumiu da lista e ninguém entra",
        "está vindo ataque de vários ips diferentes",
        "derrubaram o ts {vezes} vezes hoje",
    ],
    "cancelamento": [
        "quero cancelar meu servidor",
        "não vou mais usar, como eu cancelo",
        "pode encerrar o plano no fim do mês",
        "quero cancelar e pegar o dinheiro de volta",
        "o clã acabou, pode desativar o ts",
        "vou migrar para outra hospedagem",
        "não quero renovar",
        "como faço para cancelar a renovação automática",
        "quero cancelar por causa das quedas",
        "desisto, cancela tudo",
        "por favor encerrem minha conta",
        "não tenho mais interesse no serviço, podem cancelar",
        "quero encerrar o contrato",
        "o grupo parou de jogar, quero cancelar a assinatura",
    ],
    "comercial": [
        "quanto custa um servidor de {slots} slots",
        "quero fazer upgrade de {slots} para {slots_maior} slots",
        "vocês têm plano anual com desconto",
        "dá para testar antes de comprar",
        "onde fica o servidor, tem no Brasil",
        "vocês fazem preço para comunidade grande",
        "o plano tem proteção ddos incluída?",
        "quero contratar mais um servidor para o meu outro clã",
        "aceitam pix na contratação?",
        "quais as formas de pagamento para assinar",
        "tem como aumentar os slots só por um fim de semana",
        "quero mudar para o plano maior",
        "qual a diferença entre os planos",
        "vocês revendem servidor para parceiro",
        "tem desconto para pagar {meses} meses adiantado",
    ],
}

# Mensagens vagas: dão pouca pista e ficam difíceis até para uma pessoa.
VAGAS = {
    "conexao": ["o ts está ruim hoje", "está tudo travando aqui", "não está bom o servidor"],
    "ddos": ["o servidor está estranho hoje", "deu problema no ts de novo", "o ts parou"],
    "configuracao": ["preciso de ajuda com o servidor", "como mexe nisso aqui", "tem um tutorial?"],
    "financeiro": ["sobre o pagamento", "dúvida sobre a fatura", "e o meu pagamento?"],
    "cancelamento": ["sobre meu plano", "não quero mais", "quero falar sobre a assinatura"],
    "comercial": ["quero saber dos planos", "tenho interesse", "quanto fica?"],
}

# Pares de categorias que se confundem na vida real (queda por ataque x queda de
# conexão; cobrança x cancelamento; pagamento x contratação).
PARES_CONFUSOS = {
    "financeiro": ["cancelamento", "comercial"],
    "conexao": ["ddos", "configuracao"],
    "configuracao": ["conexao", "comercial"],
    "ddos": ["conexao", "cancelamento"],
    "cancelamento": ["financeiro", "ddos"],
    "comercial": ["financeiro", "configuracao"],
}

SAUDACOES = [
    "", "", "", "oi", "olá", "bom dia", "boa tarde", "boa noite", "eae", "salve",
    "opa", "fala aí", "oi pessoal do suporte", "boa noite equipe", "oi tudo bem?",
]
DETALHES = [
    "", "", "", "", "meu servidor é o {clan}", "cliente desde {ano}", "tenho {slots} slots",
    "o ip é {ip}", "pedido #{pedido}", "sou do clã {clan}", "o servidor é {ip}",
]
DESPEDIDAS = [
    "", "", "", "obrigado", "vlw", "valeu", "aguardo", "obg", "agradeço", "me ajuda aí",
    "tmj", "por favor", "pfv", "urgente", "aguardo retorno",
]
CLANS = ["Lobos", "BR Squad", "Os Brabos", "Tropa RJ", "Família CS", "Guild Fênix", "NI Gamers"]

# Formas informais (escrita de chat) usadas para "sujar" o texto.
ABREVIACOES = {
    "você": "vc", "vocês": "vcs", "porque": "pq", "que": "q", "não": "n",
    "também": "tbm", "está": "ta", "estão": "tão", "para": "pra",
    "muito": "mt", "hoje": "hj", "ninguém": "ngm", "servidor": "server", "tudo": "td",
}


def preencher(frase: str, rng: random.Random) -> str:
    """Troca as {chaves} da frase por valores aleatórios plausíveis."""
    slots = rng.choice([10, 16, 20, 25, 32, 50, 64])
    return frase.format(
        valor=rng.choice([19, 25, 29, 35, 49, 59, 89]),
        ms=rng.randint(120, 600),
        minutos=rng.choice([2, 5, 10, 15, 30]),
        perda=rng.randint(5, 40),
        vezes=rng.randint(2, 6),
        slots=slots,
        slots_maior=slots * 2,
        meses=rng.choice([3, 6, 12]),
        clan=rng.choice(CLANS),
        ano=rng.randint(2020, 2026),
        ip=f"{rng.randint(100, 200)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}:9987",
        pedido=rng.randint(1000, 9999),
    )


def remover_acentos(texto: str) -> str:
    """Tira os acentos, como muita gente faz ao digitar rápido."""
    decomposto = unicodedata.normalize("NFKD", texto)
    return decomposto.encode("ascii", "ignore").decode("ascii")


def abreviar(texto: str, rng: random.Random) -> str:
    """Troca algumas palavras pela forma abreviada (vc, pq, ta...)."""
    palavras = texto.split(" ")
    resultado = []
    for palavra in palavras:
        if palavra in ABREVIACOES and rng.random() < 0.6:
            resultado.append(ABREVIACOES[palavra])
        else:
            resultado.append(palavra)
    return " ".join(resultado)


def inserir_erros(texto: str, rng: random.Random, taxa: float = 0.05) -> str:
    """Introduz erros de digitação: troca, apaga ou repete uma letra em algumas palavras."""
    palavras = texto.split(" ")
    for i, palavra in enumerate(palavras):
        if len(palavra) < 4 or rng.random() >= taxa:
            continue
        pos = rng.randint(1, len(palavra) - 2)
        tipo = rng.choice(["trocar", "apagar", "repetir"])
        if tipo == "trocar":
            palavra = palavra[:pos] + palavra[pos + 1] + palavra[pos] + palavra[pos + 2:]
        elif tipo == "apagar":
            palavra = palavra[:pos] + palavra[pos + 1:]
        else:
            palavra = palavra[:pos] + palavra[pos] + palavra[pos:]
        palavras[i] = palavra
    return " ".join(palavras)


def sujar(texto: str, rng: random.Random) -> str:
    """Aplica o "ruído" de chat: abreviações, acentos, erros, caixa e pontuação."""
    texto = abreviar(texto, rng)
    if rng.random() < 0.5:
        texto = remover_acentos(texto)
    texto = inserir_erros(texto, rng)
    sorteio = rng.random()
    if sorteio < 0.08:
        texto = texto.upper()
    elif sorteio < 0.5:
        texto = texto[:1].upper() + texto[1:]
    return texto + rng.choice(["", "", "", "!", "!!!", "?", "...", "??"])


def montar_mensagem(categoria: str, rng: random.Random) -> tuple[str, bool]:
    """Monta uma mensagem da categoria. Retorna (texto, se é ambígua)."""
    sorteio = rng.random()
    if sorteio < 0.06:
        # mensagem vaga: só uma frase curta, sem palavra-chave forte
        corpo = [rng.choice(VAGAS[categoria])]
        ambigua = True
    elif sorteio < 0.22:
        # mensagem mista: a frase principal vem junto com uma de outra categoria
        outra = rng.choice(PARES_CONFUSOS[categoria])
        principal = preencher(rng.choice(FRASES[categoria]), rng)
        secundaria = preencher(rng.choice(FRASES[outra]), rng)
        corpo = [principal, secundaria] if rng.random() < 0.6 else [secundaria, principal]
        ambigua = True
    else:
        frases = rng.sample(FRASES[categoria], k=rng.choice([1, 1, 1, 2]))
        corpo = [preencher(frase, rng) for frase in frases]
        ambigua = False

    partes = [rng.choice(SAUDACOES), *corpo, preencher(rng.choice(DETALHES), rng), rng.choice(DESPEDIDAS)]
    texto = ", ".join(parte for parte in partes if parte)
    return sujar(texto, rng), ambigua


def gerar_chamados(semente: int = SEMENTE, qtd_por_categoria: dict[str, int] = QTD_POR_CATEGORIA) -> pd.DataFrame:
    """Gera o DataFrame de chamados (id, mensagem, categoria, ambigua), embaralhado."""
    rng = random.Random(semente)
    linhas = []
    for categoria, quantidade in qtd_por_categoria.items():
        for _ in range(quantidade):
            texto, ambigua = montar_mensagem(categoria, rng)
            linhas.append({"mensagem": texto, "categoria": categoria, "ambigua": ambigua})
    rng.shuffle(linhas)
    chamados = pd.DataFrame(linhas)
    chamados.insert(0, "id", range(1, len(chamados) + 1))
    return chamados


def main() -> None:
    chamados = gerar_chamados()
    ARQ_CHAMADOS.parent.mkdir(parents=True, exist_ok=True)
    chamados.to_csv(ARQ_CHAMADOS, index=False, encoding="utf-8", lineterminator="\n")
    print(f"{len(chamados)} chamados gravados em {ARQ_CHAMADOS}")
    print(chamados["categoria"].value_counts().to_string())
    print(f"ambíguos: {chamados['ambigua'].sum()} ({chamados['ambigua'].mean():.1%})")


if __name__ == "__main__":
    main()
