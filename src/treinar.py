"""Treina e compara 3 classificadores de chamados e salva o melhor.

Modelos comparados, todos com o mesmo TF-IDF (palavras e pares de palavras):
- Regressão Logística
- Naive Bayes Multinomial
- LinearSVC (SVM linear)

Etapas:
1. divisão estratificada treino/teste (75/25);
2. validação cruzada estratificada (5 folds) no treino, para escolher o modelo pela média do F1 macro;
3. avaliação no teste: acurácia, F1 macro, F1 por classe e matriz de confusão;
4. comparação com um baseline que sempre chuta a classe mais frequente;
5. gravação do modelo escolhido em models/modelo.joblib.

Uso:
    python -m src.treinar
"""

import logging

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.classificar import CONFIANCA_MINIMA
from src.config import (
    ARQ_CHAMADOS,
    ARQ_MODELO,
    CATEGORIAS,
    DIR_DOCS,
    DIR_REPORTS,
    FOLDS_CV,
    SEMENTE,
    TAMANHO_TESTE,
    configurar_log,
)
from src.preprocessamento import normalizar_texto

logger = logging.getLogger(__name__)

ORDEM_CLASSES = list(CATEGORIAS)


def carregar_chamados(caminho=ARQ_CHAMADOS) -> pd.DataFrame:
    """Lê o CSV de chamados (id, mensagem, categoria, ambigua)."""
    return pd.read_csv(caminho, encoding="utf-8")


def dividir_treino_teste(chamados: pd.DataFrame):
    """Divisão estratificada: cada categoria fica com a mesma proporção no treino e no teste."""
    return train_test_split(
        chamados,
        test_size=TAMANHO_TESTE,
        stratify=chamados["categoria"],
        random_state=SEMENTE,
    )


def criar_vetorizador() -> TfidfVectorizer:
    """TF-IDF com palavras soltas e pares de palavras, depois do normalizar_texto."""
    return TfidfVectorizer(preprocessor=normalizar_texto, ngram_range=(1, 2), sublinear_tf=True)


def criar_modelos() -> dict[str, Pipeline]:
    """Os 3 candidatos, cada um num Pipeline TF-IDF -> classificador."""
    classificadores = {
        "Regressão Logística": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "LinearSVC": LinearSVC(),
    }
    return {
        nome: Pipeline([("tfidf", criar_vetorizador()), ("clf", classificador)])
        for nome, classificador in classificadores.items()
    }


def validar_cruzado(modelo: Pipeline, textos: pd.Series, rotulos: pd.Series) -> dict[str, float]:
    """Validação cruzada estratificada no treino; devolve média e desvio de acurácia e F1 macro."""
    folds = StratifiedKFold(n_splits=FOLDS_CV, shuffle=True, random_state=SEMENTE)
    resultado = cross_validate(modelo, textos, rotulos, cv=folds, scoring=["accuracy", "f1_macro"])
    return {
        "cv_acuracia_media": resultado["test_accuracy"].mean(),
        "cv_f1_macro_media": resultado["test_f1_macro"].mean(),
        "cv_f1_macro_desvio": resultado["test_f1_macro"].std(),
    }


def avaliar(rotulos: pd.Series, previstos) -> dict[str, float]:
    """Acurácia e F1 macro (média simples do F1 de cada classe)."""
    return {
        "teste_acuracia": accuracy_score(rotulos, previstos),
        "teste_f1_macro": f1_score(rotulos, previstos, average="macro"),
    }


def treinar_baseline(textos: pd.Series, rotulos: pd.Series) -> DummyClassifier:
    """Baseline: sempre responde a categoria mais frequente do treino."""
    return DummyClassifier(strategy="most_frequent").fit(textos, rotulos)


def com_probabilidade(modelo: Pipeline) -> Pipeline:
    """Garante que o modelo final tenha predict_proba, usado para mostrar a confiança.

    O LinearSVC não calcula probabilidade; nesse caso ele é envolvido num
    CalibratedClassifierCV, que ajusta uma curva sigmoide sobre as pontuações do SVM
    com validação cruzada interna. Os outros dois modelos já têm predict_proba.
    """
    classificador = modelo.named_steps["clf"]
    if hasattr(classificador, "predict_proba"):
        return clone(modelo)
    calibrado = CalibratedClassifierCV(clone(classificador), method="sigmoid", cv=FOLDS_CV)
    return Pipeline([("tfidf", criar_vetorizador()), ("clf", calibrado)])


def comparar_modelos(treino: pd.DataFrame, teste: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Roda validação cruzada e teste para cada modelo; devolve a tabela de métricas e os modelos treinados."""
    linhas = []
    treinados = {}
    for nome, modelo in criar_modelos().items():
        logger.info("Avaliando %s", nome)
        metricas = validar_cruzado(modelo, treino["mensagem"], treino["categoria"])
        modelo.fit(treino["mensagem"], treino["categoria"])
        metricas |= avaliar(teste["categoria"], modelo.predict(teste["mensagem"]))
        linhas.append({"modelo": nome, **metricas})
        treinados[nome] = modelo
    tabela = pd.DataFrame(linhas).sort_values("cv_f1_macro_media", ascending=False, ignore_index=True)
    return tabela, treinados


def f1_por_classe(teste: pd.DataFrame, treinados: dict[str, Pipeline]) -> pd.DataFrame:
    """F1 de cada categoria no teste, uma coluna por modelo."""
    colunas = {}
    for nome, modelo in treinados.items():
        previstos = modelo.predict(teste["mensagem"])
        colunas[nome] = f1_score(teste["categoria"], previstos, average=None, labels=ORDEM_CLASSES)
    return pd.DataFrame(colunas, index=pd.Index(ORDEM_CLASSES, name="categoria"))


def acuracia_por_ambiguidade(teste: pd.DataFrame, previstos) -> pd.DataFrame:
    """Acurácia separada entre mensagens claras e ambíguas (mistas ou vagas)."""
    resultado = teste.assign(acertou=teste["categoria"].to_numpy() == previstos)
    resumo = resultado.groupby("ambigua")["acertou"].agg(["count", "sum", "mean"])
    resumo.columns = ["mensagens", "acertos", "acuracia"]
    return resumo.rename(index={False: "clara", True: "ambígua"})


def grafico_comparacao(tabela: pd.DataFrame, baseline_f1: float, caminho) -> None:
    """Barras com o F1 macro de cada modelo (validação cruzada e teste) e a linha do baseline."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    posicoes = range(len(tabela))
    largura = 0.38
    ax.bar(
        [p - largura / 2 for p in posicoes],
        tabela["cv_f1_macro_media"],
        largura,
        yerr=tabela["cv_f1_macro_desvio"],
        capsize=4,
        label=f"Validação cruzada ({FOLDS_CV} folds, treino)",
        color="#4c72b0",
    )
    ax.bar(
        [p + largura / 2 for p in posicoes],
        tabela["teste_f1_macro"],
        largura,
        label="Conjunto de teste",
        color="#dd8452",
    )
    for p, (cv, desvio, teste) in enumerate(
        zip(tabela["cv_f1_macro_media"], tabela["cv_f1_macro_desvio"], tabela["teste_f1_macro"])
    ):
        ax.text(p - largura / 2, cv + desvio + 0.02, f"{cv:.3f}", ha="center", fontsize=9)
        ax.text(p + largura / 2, teste + 0.03, f"{teste:.3f}", ha="center", fontsize=9)
    ax.axhline(baseline_f1, color="gray", linestyle="--", label=f"Baseline classe mais frequente ({baseline_f1:.3f})")
    ax.set_xticks(list(posicoes), tabela["modelo"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1 macro")
    ax.set_title("Comparação dos modelos: TF-IDF + classificador")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(caminho, dpi=120)
    plt.close(fig)


def grafico_matriz_confusao(rotulos: pd.Series, previstos, titulo: str, caminho) -> None:
    """Matriz de confusão do modelo escolhido no conjunto de teste."""
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ConfusionMatrixDisplay.from_predictions(
        rotulos,
        previstos,
        labels=ORDEM_CLASSES,
        display_labels=[CATEGORIAS[c].replace(" / ", "/\n", 1) for c in ORDEM_CLASSES],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_xlabel("Categoria prevista")
    ax.set_ylabel("Categoria real")
    ax.set_title(titulo)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(caminho, dpi=120)
    plt.close(fig)


def main() -> None:
    configurar_log()
    DIR_DOCS.mkdir(exist_ok=True)
    DIR_REPORTS.mkdir(exist_ok=True)
    ARQ_MODELO.parent.mkdir(exist_ok=True)

    chamados = carregar_chamados()
    treino, teste = dividir_treino_teste(chamados)
    logger.info("%d chamados: %d no treino, %d no teste", len(chamados), len(treino), len(teste))

    baseline = treinar_baseline(treino["mensagem"], treino["categoria"])
    metricas_baseline = avaliar(teste["categoria"], baseline.predict(teste["mensagem"]))
    logger.info(
        "Baseline (sempre '%s'): acurácia %.3f, F1 macro %.3f",
        baseline.classes_[baseline.class_prior_.argmax()],
        metricas_baseline["teste_acuracia"],
        metricas_baseline["teste_f1_macro"],
    )

    tabela, treinados = comparar_modelos(treino, teste)
    tabela.to_csv(DIR_REPORTS / "metricas_modelos.csv", index=False, float_format="%.4f", lineterminator="\n")
    f1_por_classe(teste, treinados).to_csv(DIR_REPORTS / "f1_por_classe.csv", float_format="%.4f", lineterminator="\n")
    logger.info("Comparação:\n%s", tabela.round(3).to_string(index=False))
    grafico_comparacao(tabela, metricas_baseline["teste_f1_macro"], DIR_DOCS / "comparacao_modelos.png")

    # Escolha pela validação cruzada, não pelo teste, para o teste continuar sendo uma avaliação justa.
    nome_escolhido = tabela.loc[0, "modelo"]
    final = com_probabilidade(treinados[nome_escolhido])
    final.fit(treino["mensagem"], treino["categoria"])
    probabilidades = final.predict_proba(teste["mensagem"])
    previstos = final.classes_[probabilidades.argmax(axis=1)]
    confianca = probabilidades.max(axis=1)
    acertou = previstos == teste["categoria"].to_numpy()
    baixa = confianca < CONFIANCA_MINIMA
    metricas_final = avaliar(teste["categoria"], previstos)
    logger.info(
        "Modelo escolhido: %s (salvo com predict_proba): acurácia %.3f, F1 macro %.3f no teste",
        nome_escolhido,
        metricas_final["teste_acuracia"],
        metricas_final["teste_f1_macro"],
    )

    relatorio = classification_report(teste["categoria"], previstos, labels=ORDEM_CLASSES, digits=3)
    (DIR_REPORTS / "relatorio_modelo_final.txt").write_text(
        f"Modelo escolhido: TF-IDF + {nome_escolhido} "
        f"(classificador salvo: {type(final.named_steps['clf']).__name__})\n"
        f"Baseline classe mais frequente: acurácia {metricas_baseline['teste_acuracia']:.3f}, "
        f"F1 macro {metricas_baseline['teste_f1_macro']:.3f}\n"
        f"Confiança média: {confianca[acertou].mean():.3f} nos acertos, {confianca[~acertou].mean():.3f} nos erros; "
        f"{baixa.sum()} mensagens com confiança < {CONFIANCA_MINIMA:.0%}, "
        f"que pegam {(baixa & ~acertou).sum()} dos {(~acertou).sum()} erros\n\n{relatorio}",
        encoding="utf-8",
        newline="\n",
    )
    por_ambiguidade = acuracia_por_ambiguidade(teste, previstos)
    por_ambiguidade.to_csv(DIR_REPORTS / "acuracia_por_ambiguidade.csv", float_format="%.4f", lineterminator="\n")
    logger.info("Acurácia por tipo de mensagem:\n%s", por_ambiguidade.round(3).to_string())

    erros = teste.assign(prevista=previstos, confianca=confianca.round(3)).loc[~acertou]
    erros.to_csv(DIR_REPORTS / "erros_teste.csv", index=False, encoding="utf-8", lineterminator="\n")

    grafico_matriz_confusao(
        teste["categoria"],
        previstos,
        f"Matriz de confusão: {nome_escolhido} (teste, {len(teste)} chamados)",
        DIR_DOCS / "matriz_confusao.png",
    )

    joblib.dump({"modelo": final, "nome": nome_escolhido}, ARQ_MODELO)
    logger.info("Modelo gravado em %s", ARQ_MODELO)


if __name__ == "__main__":
    main()
