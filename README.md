# Classificador de chamados de suporte

[![Testes](https://github.com/FelipeBarboza1990/classificador-chamados-suporte/actions/workflows/tests.yml/badge.svg)](https://github.com/FelipeBarboza1990/classificador-chamados-suporte/actions/workflows/tests.yml)

Modelo de texto que lê a mensagem de um cliente de hospedagem de TeamSpeak 3, diz de qual assunto ela trata (6 categorias), define a prioridade por regras e sugere um modelo de resposta. Comparo três classificadores do scikit-learn (Regressão Logística, Naive Bayes e LinearSVC) sobre o mesmo TF-IDF, com validação cruzada e um conjunto de teste separado. O uso é por linha de comando ou por um app Streamlit que roda localmente.

**Problema.** Desde 2020 eu atendo o suporte da TS3 Smart, minha empresa de hospedagem de servidores TeamSpeak 3 com proteção DDoS. As mensagens chegam pelo chat, escritas com pressa: "vc", "ta", sem acento, com erro de digitação, IP no meio do texto e, muitas vezes, dois assuntos juntos ("paguei o boleto e o server continua caindo"). Separar o que é pagamento, queda por ataque, problema de conexão ou dúvida de configuração, e decidir o que atender primeiro, é trabalho manual. Este projeto testa se um classificador simples dá conta dessa triagem e onde ele erra.

![Matriz de confusão do modelo escolhido no conjunto de teste](docs/matriz_confusao.png)

## Os dados são sintéticos

As mensagens reais dos clientes da TS3 Smart são privadas (têm nome, e-mail, IP do servidor e dados de pagamento) e não podem ser publicadas. Por isso, **os 600 chamados de `data/chamados_sinteticos.csv` foram gerados por código** (`src/gerar_dados.py`), imitando o tipo de mensagem que eu recebo no suporte:

- frases-modelo por categoria (de 14 a 16 por categoria), com valores sorteados: slots, ping, valor da fatura, IP, número do pedido;
- saudação, detalhe e despedida variados ("eae", "salve", "vlw", "aguardo retorno", "urgente");
- ruído de chat: abreviações (vc, pq, ta, ngm, server) com 60% de chance em cada palavra que tem forma curta, 50% de chance de a mensagem perder os acentos, erro de digitação (troca, apaga ou repete uma letra) com 5% de chance por palavra de 4 letras ou mais, caixa alta e pontuação repetida;
- **126 mensagens ambíguas (21,0%)**: o gerador sorteia 6% de mensagens vagas ("sobre meu plano", "o ts parou") e 16% que misturam a frase da categoria com uma frase de outra categoria que costuma se confundir com ela (queda por ataque x queda de conexão, cobrança x cancelamento, pagamento x contratação). O rótulo é sempre o da frase principal. A coluna `ambigua` marca essas mensagens e não é usada pelo modelo.

A semente é fixa (42): `python -m src.gerar_dados` gera sempre o mesmo arquivo, e um teste confere isso. A distribuição é desbalanceada de propósito: conexão 130, configuração 120, financeiro 110, comercial 90, DDoS 80, cancelamento 70.

## Stack

- Python 3.12
- scikit-learn: `TfidfVectorizer`, `LogisticRegression`, `MultinomialNB`, `LinearSVC`, `CalibratedClassifierCV`, `StratifiedKFold`, `DummyClassifier`
- pandas, matplotlib (gráficos), joblib (modelo salvo)
- Streamlit (app local)
- pytest

## Fonte dos dados

| Dado | Origem | Arquivo |
|---|---|---|
| 600 chamados de suporte rotulados em 6 categorias | Sintéticos, gerados por `src/gerar_dados.py` (semente 42) a partir de frases-modelo escritas com base no suporte da TS3 Smart | `data/chamados_sinteticos.csv` |

Data da geração: 23/12/2026. Nenhum dado de cliente real foi usado. Não há fonte externa nem download.

## Categorias e prioridade

| Categoria | Exemplo do conjunto | Prioridade pela regra |
|---|---|---|
| Financeiro / pagamento | "fiz o pix ontem e até agora n liberou" | média |
| Conexão / lag / queda | "ping alto, 407ms, antes era 30" | média |
| Configuração / permissões | "perdi a privilege key do server admin" | baixa |
| DDoS / instabilidade | "tomamos ddos de novo" | alta |
| Cancelamento | "o clã acabou, pode desativar o ts" | média |
| Dúvida comercial / upgrade | "quero fazer upgrade de 25 pra 50 slots" | baixa |

A prioridade não vem do modelo. São regras em `src/prioridade.py`: DDoS é sempre alta; qualquer categoria sobe para alta se a mensagem tiver um termo de urgência ("urgente", "fora do ar", "caiu tudo", "ninguém consegue entrar", "cobrado duas vezes", "cobrança duplicada", "campeonato"); conexão, financeiro e cancelamento são média; o resto é baixa. Os termos são procurados depois da normalização do texto, então "ngm consegue entrar" e "cobranca duplicada" também contam.

## Arquitetura

```mermaid
flowchart LR
    G[gerar_dados.py<br>frases-modelo + ruído<br>semente 42] --> D[(data/<br>chamados_sinteticos.csv)]
    D --> S[treinar.py<br>treino 450 / teste 150<br>estratificado]
    S --> CV[validação cruzada<br>5 folds no treino]
    CV --> E[escolha pelo<br>F1 macro médio]
    E --> M[(models/modelo.joblib)]
    S --> R[reports/*.csv<br>docs/*.png]
    M --> C[classificar.py<br>CLI]
    M --> A[app/streamlit_app.py]
    P[prioridade.py<br>regras] --> C
    P --> A
    T[respostas.py<br>modelos de resposta] --> C
    T --> A
```

Cada modelo é um `Pipeline` com os mesmos dois passos:

1. `normalizar_texto` (`src/preprocessamento.py`): minúsculas, sem acento, gírias expandidas (vc → voce, ta → esta, ngm → ninguem, ts → teamspeak), IP, URL e números trocados pelos marcadores `ip`, `url` e `num`;
2. TF-IDF com palavras e pares de palavras (`ngram_range=(1, 2)`, `sublinear_tf=True`), seguido do classificador.

O modelo é escolhido pela média do F1 macro na validação cruzada (5 folds estratificados, só no treino), não pelo resultado no teste. O F1 macro dá o mesmo peso às 6 categorias, então cancelamento (70 chamados) pesa tanto quanto conexão (130). O LinearSVC não calcula probabilidade; para mostrar a confiança no app, o modelo salvo é o LinearSVC dentro de um `CalibratedClassifierCV` (sigmoide, 5 folds internos), treinado no mesmo treino.

## Resultados

Divisão estratificada: 450 chamados no treino e 150 no teste. Baseline: um `DummyClassifier` que sempre responde a categoria mais frequente do treino (conexão) acerta 22,0% do teste, com F1 macro 0,060.

![Comparação dos três modelos pelo F1 macro](docs/comparacao_modelos.png)

| Modelo | Acurácia CV | F1 macro CV (média ± desvio) | Acurácia teste | F1 macro teste |
|---|---|---|---|---|
| **LinearSVC** | 0,909 | **0,907 ± 0,024** | 0,887 | 0,875 |
| Regressão Logística | 0,891 | 0,883 ± 0,043 | 0,893 | 0,886 |
| Naive Bayes | 0,887 | 0,878 ± 0,037 | 0,873 | 0,864 |
| Baseline (classe mais frequente) | | | 0,220 | 0,060 |

F1 de cada categoria no teste (`reports/f1_por_classe.csv`):

| Categoria | Regressão Logística | Naive Bayes | LinearSVC |
|---|---|---|---|
| Financeiro | 0,846 | 0,889 | 0,846 |
| Conexão | 0,930 | 0,889 | 0,957 |
| Configuração | 0,951 | 0,906 | 0,951 |
| DDoS | 0,872 | 0,842 | 0,842 |
| Cancelamento | 0,882 | 0,800 | 0,833 |
| Comercial | 0,837 | 0,857 | 0,818 |

**Modelo salvo** (LinearSVC calibrado): acurácia 0,893 e F1 macro 0,882 no teste; 16 erros em 150 chamados (`reports/relatorio_modelo_final.txt` e `reports/erros_teste.csv`).

O que os números mostram:

1. **Os três modelos ficam perto um do outro.** O LinearSVC teve o maior F1 macro na validação cruzada (0,907), mas no teste a Regressão Logística ficou um pouco acima (0,886 contra 0,875). A diferença entre eles é menor que o desvio entre os folds (0,024 a 0,043), então com 600 mensagens não dá para dizer que um é claramente melhor. Mantive a escolha pela validação cruzada para não usar o teste para escolher modelo.
2. **Todos ficam muito acima do baseline:** F1 macro de 0,864 a 0,886 no teste, contra 0,060 de quem chuta sempre "conexão".
3. **O erro está quase todo nas mensagens ambíguas.** No teste, o modelo salvo acertou 116 de 118 mensagens claras (98,3%) e 18 de 32 ambíguas (56,25%) (`reports/acuracia_por_ambiguidade.csv`). Dos 16 erros, 14 são ambíguos.
4. **As confusões são as esperadas no suporte:** financeiro previsto como comercial (3 casos, mensagens que falam de pagamento e de plano), DDoS como conexão (2) e DDoS como cancelamento (2), cancelamento como DDoS (2). Os 2 erros em mensagens claras são a mesma frase, "todo mundo caiu ao mesmo tempo" (DDoS), prevista como cancelamento: sem a palavra "ataque" ou "ddos", o modelo não tem pista forte.
5. **A confiança ajuda pouco a achar os erros.** A confiança média é 0,829 nos acertos e 0,611 nos erros, mas só 7 mensagens do teste ficam abaixo de 50%, e elas pegam 2 dos 16 erros.

## Como executar

Pré-requisito: Python 3.12.

```bash
git clone https://github.com/FelipeBarboza1990/classificador-chamados-suporte.git
cd classificador-chamados-suporte
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# (opcional) gera de novo o CSV sintético; o arquivo já está no repositório
python -m src.gerar_dados

# treina e compara os 3 modelos, grava reports/, docs/ e models/modelo.joblib
python -m src.treinar

# classifica uma mensagem pela linha de comando
python -m src.classificar "fiz o pix ontem e o server continua suspenso"

# app local no navegador (http://localhost:8501)
streamlit run app/streamlit_app.py

# testes
pytest
```

Saída do exemplo acima:

```
Categoria:  Financeiro / pagamento (confiança 83%)
Prioridade: média (afeta o uso do servidor ou o pagamento do cliente)
Resposta sugerida:
Olá! Obrigado pelo contato. Para verificar o seu pagamento, envie o comprovante (PIX ou boleto) e o e-mail da conta. ...
```

O app Streamlit roda só localmente; não está publicado. Ele mostra categoria, confiança, prioridade com o motivo, a resposta sugerida (editável) e a probabilidade de cada categoria, e avisa para revisar quando a confiança fica abaixo de 50%. `models/modelo.joblib` fica fora do Git e é recriado por `python -m src.treinar`. Quem usa [uv](https://docs.astral.sh/uv/) pode trocar `python` por `uv run python` (o `pyproject.toml` tem as mesmas versões do `requirements.txt`).

## Estrutura

```
classificador-chamados-suporte/
├── app/
│   └── streamlit_app.py      # app local: mensagem -> categoria, confiança, prioridade, resposta
├── data/
│   └── chamados_sinteticos.csv
├── docs/                     # gráficos gerados por src/treinar.py
├── reports/                  # métricas, F1 por classe, erros do teste
├── src/
│   ├── config.py             # caminhos, categorias, semente, tamanho do teste
│   ├── gerar_dados.py        # gerador dos chamados sintéticos
│   ├── preprocessamento.py   # normalização do texto
│   ├── prioridade.py         # regras de prioridade
│   ├── respostas.py          # modelos de resposta por categoria
│   ├── treinar.py            # comparação dos modelos e gravação do escolhido
│   └── classificar.py        # CLI e função usada pelo app
└── tests/                    # pytest, sem rede
```

## Testes

`pytest` roda 32 testes, sem acesso à rede:

- `tests/test_preprocessamento.py`: acentos, pontuação, gírias só como palavra inteira ("ta" vira "esta", "tarde" não muda), IP, URL e números trocados por marcadores, "TS3" virando "teamspeak".
- `tests/test_prioridade.py`: DDoS sempre alta, termos de urgência (inclusive escritos com gíria ou sem acento), categorias de prioridade média e baixa, texto do motivo.
- `tests/test_gerar_dados.py`: mesma semente gera os mesmos chamados, quantidade por categoria, proporção de ambíguos, CSV do repositório igual ao gerado, abreviação e erros de digitação.
- `tests/test_modelo.py`: divisão estratificada; cada um dos 3 modelos supera o baseline da classe mais frequente no teste (acurácia +0,4 e F1 macro +0,5, no mínimo); modelo calibrado devolve probabilidades que somam 1 e classifica uma mensagem clara de cancelamento.

## Limitações

- **Dados sintéticos.** O vocabulário vem de cerca de 90 frases-modelo, então as mensagens claras se repetem bastante e ficam fáceis (98,3% de acerto). Com mensagens reais, mais variadas, a acurácia deve ser menor; o próximo passo é rotular uma amostra de chamados reais da TS3 Smart, sem dados pessoais, e medir de novo.
- **Rótulo único.** Mensagens que tratam de dois assuntos recebem uma só categoria. Um modelo multirrótulo (uma saída por categoria) representaria melhor esses casos, que são onde o modelo mais erra.
- **Prioridade por palavra-chave.** A regra não entende negação: "não é urgente" vira prioridade alta. Também não considera o plano do cliente nem há quanto tempo o chamado está aberto.
- **Confiança pouco útil como alerta.** O limite de 50% marca só 2 dos 16 erros do teste.
- **Modelo treinado só com o treino.** O modelo salvo usa os 450 chamados de treino, para que as métricas do teste valham para ele. Retreinar com os 600 daria um pouco mais de dados, mas sem uma medida independente.
- **Respostas fixas.** São 6 modelos de resposta, um por categoria, para o atendente revisar; não são respostas geradas para cada mensagem.

## Autor

**Felipe Barboza** · [LinkedIn](https://www.linkedin.com/in/felipe-barboza) · [GitHub](https://github.com/FelipeBarboza1990)

Licença MIT.
