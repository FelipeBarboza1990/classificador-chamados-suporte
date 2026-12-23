"""App Streamlit: digita a mensagem do cliente e vê categoria, confiança, prioridade e resposta sugerida.

Uso (na raiz do projeto, depois de python -m src.treinar):
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Permite importar o pacote src/ quando o app é executado pelo streamlit.
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.classificar import carregar_modelo, classificar_mensagem  # noqa: E402
from src.config import CATEGORIAS  # noqa: E402

EXEMPLOS = [
    "boa noite, o servidor caiu do nada e ninguem consegue entrar, acho q é ddos",
    "fiz o pix ontem e o server continua suspenso, segue comprovante",
    "como dou permissao de admin pro meu amigo?",
    "quanto fica pra passar de 32 pra 64 slots?",
]


@st.cache_resource
def obter_modelo() -> dict:
    return carregar_modelo()


st.set_page_config(page_title="Classificador de chamados", layout="centered")
st.title("Classificador de chamados de suporte")
st.caption(
    "Modelo treinado com chamados sintéticos no estilo do suporte de uma hospedagem de TeamSpeak 3. "
    "A resposta é uma sugestão para o atendente revisar."
)

try:
    salvo = obter_modelo()
except FileNotFoundError as erro:
    st.error(str(erro))
    st.stop()

exemplo = st.selectbox("Exemplo (opcional)", [""] + EXEMPLOS)
mensagem = st.text_area("Mensagem do cliente", value=exemplo, height=120)

if st.button("Classificar", type="primary") and mensagem.strip():
    resultado = classificar_mensagem(salvo["modelo"], mensagem)

    col1, col2, col3 = st.columns(3)
    col1.metric("Categoria", resultado["categoria_nome"])
    col2.metric("Confiança", f"{resultado['confianca']:.0%}")
    col3.metric("Prioridade", resultado["prioridade"])
    st.caption(f"Prioridade: {resultado['motivo_prioridade']}")
    if resultado["revisar"]:
        st.warning("Confiança baixa: a mensagem pode ser de mais de uma categoria. Revise antes de responder.")

    st.subheader("Resposta sugerida")
    st.text_area("Edite antes de enviar", value=resultado["resposta"], height=150)

    st.subheader("Probabilidade por categoria")
    probabilidades = pd.Series(
        {CATEGORIAS[c]: p for c, p in resultado["probabilidades"].items()}, name="probabilidade"
    )
    st.bar_chart(probabilidades, horizontal=True)

st.divider()
st.caption(f"Modelo: TF-IDF + {salvo['nome']}")
