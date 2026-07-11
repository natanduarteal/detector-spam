import json
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences
# Configurações de página do Streamlit
st.set_page_config(page_title="Detector de Spam", page_icon="🛡️")

st.title("🛡️ Detector Inteligente de Spam")
st.write("Insira a mensagem abaixo para verificar se ela é segura ou um potencial spam.")


# Usamos o cache do Streamlit para carregar o modelo apenas uma vez e poupar memória
@st.cache_resource
def carregar_recursos():
    # Carrega o modelo do TensorFlow
    modelo = tf.keras.models.load_model("modelo_salvo/modelo_spam.keras")

    # Carrega o tokenizador salvo
    with open("tokenizer.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        tokenizador = tokenizer_from_json(data)

    return modelo, tokenizador


try:
    model, tokenizer = carregar_recursos()
except Exception as e:
    st.error(
        "Erro ao carregar o modelo. Certifique-se de rodar o train.py primeiro."
    )
    st.stop()

# Input do usuário
usuario_input = st.text_area(
    "Mensagem:",
    placeholder="Ex: Parabéns! Você foi selecionado para uma vaga de emprego...",
    height=150,
)

# Botão de ação
if st.button("Analisar Mensagem", type="primary"):
    if usuario_input.strip() == "":
        st.warning("Por favor, digite alguma mensagem antes de analisar.")
    else:
        # Pré-processamento do texto inserido
        sequencia = tokenizer.texts_to_sequences([usuario_input])
        # O maxlen precisa ser idêntico ao usado no treino (20)
        padded = pad_sequences(sequencia, maxlen=20, padding="post")

        # Predição
        predicao = model.predict(padded)[0][0]

        # Exibição do resultado
        st.subheader("Resultado da Análise:")
        if predicao > 0.5:
            st.error(
                f"🚨 **Alerta de Spam!** (Probabilidade: {predicao*100:.2f}%)"
            )
            st.markdown(
                "Esta mensagem possui fortes padrões de mensagens fraudulentas ou indesejadas."
            )
        else:
            st.success(
                f"✅ **Mensagem Segura!** (Probabilidade de Spam: {predicao*100:.2f}%)"
            )
            st.markdown(
                "O modelo não encontrou padrões suspeitos nesta mensagem."
            )