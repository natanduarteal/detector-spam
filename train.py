import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import tokenizer_from_json, Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# 1. Dados de exemplo (Substitua por um dataset real como o SMS Spam Collection se quiser)
# 1. Dados de exemplo expandidos
mensagens = [
    # --- EXEMPLOS DE SPAM (Label: 1) ---
    "Ganhe um prêmio grátis agora! Clique no link para resgatar",
    "Você recebeu um bônus de 1000 reais, acesse já o site",
    "Urgente! Sua conta vai ser bloqueada, altere a senha imediatamente",
    "Trabalhe de casa e ganhe 500 reais por dia. Vagas limitadas!",
    "Parabéns! Seu número foi sorteado para receber um Pix de R$ 5.000",
    "Cansado de dívidas? Conheça o método secreto para ficar rico rápido",
    "Seu CPF restrito! Regularize agora clicando neste link seguro",
    "Aviso importante: Sua entrega falhou. Atualize seus dados cadastrais aqui",
    "Empréstimo liberado sem consulta ao SPC/Serasa! Aproveite a taxa zero",
    "Você ganhou uma viagem com acompanhante. Cadastre seu cartão para validar",
    "Seu banco informa: Atualização de segurança obrigatória disponível no app",
    "Ganhe seguidores reais no Instagram em menos de 24 horas! Clique aqui",
    "Oferta exclusiva! Compre um iPhone por apenas R$ 999 hoje",
    "Atenção: Processo judicial em seu nome detetado. Veja os detalhes no link",
    "Multiplique seu dinheiro investindo em criptomoedas com retorno garantido",
    
    # --- EXEMPLOS SEGUROS / HAM (Label: 0) ---
    "Oi mãe, tudo bem? Me liga mais tarde quando puder",
    "Segue em anexo o relatório da reunião de ontem sobre as vendas",
    "Podemos almoçar amanhã para alinhar o projeto da faculdade?",
    "A apresentação foi adiada para as 15h de quarta-feira",
    "Oi, você lembra qual é o nome daquele restaurante que fomos?",
    "Me envia o código do repositório do GitHub para eu revisar?",
    "Fiquei sabendo do seu novo emprego, parabéns pelo sucesso!",
    "Você pode comprar um litro de leite quando voltar do trabalho?",
    "Obrigado pelo feedback no relatório, vou ajustar os pontos que você citou",
    "Preciso de ajuda com um bug no código Python, você tem tempo hoje?",
    "Vamos jogar futebol hoje à noite com o pessoal do escritório?",
    "A chave da casa ficou em cima da mesa da cozinha",
    "Não vou conseguir chegar a tempo para o jantar, pode começar sem mim",
    "Você viu onde deixei o carregador do notebook?",
    "O boleto da internet já foi pago, o comprovante está no seu e-mail"
]

# 1 = Spam, 0 = Seguro
# Garanta que a ordem dos números bate exatamente com a ordem das frases acima
labels = np.array([
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, # 15 Spams
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0  # 15 Seguros
])
# 1 = Spam, 0 = Seguro
# Certifique-se de que a lista de mensagens tem as 30 frases que passamos antes

# 1 = Spam, 0 = Seguro (Exatamente 15 uns e 15 zeros)
labels = np.array([
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # 15 Spams
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0   # 15 Seguros
])
# 2. Tokenização
max_palavras = 1000
max_len = 20

tokenizer = Tokenizer(num_words=max_palavras, oov_token="<OOV>")
tokenizer.fit_on_texts(mensagens)
sequences = tokenizer.texts_to_sequences(mensagens)
padded_sequences = pad_sequences(sequences, maxlen=max_len, padding='post')

# 3. Modelo Simples e Leve
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(max_palavras, 16, input_length=max_len),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(padded_sequences, labels, epochs=20, verbose=0)

# 4. Salvar o Modelo e o Tokenizador
model.save('modelo_salvo/modelo_spam.keras')

tokenizer_json = tokenizer.to_json()
with open('tokenizer.json', 'w', encoding='utf-8') as f:
    f.write(json.dumps(tokenizer_json, ensure_ascii=False))

print("Modelo e tokenizador salvos com sucesso!")