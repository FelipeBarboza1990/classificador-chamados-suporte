"""Modelos de resposta sugeridos para cada categoria de chamado.

São pontos de partida para o atendente revisar antes de enviar, não respostas automáticas.
"""

RESPOSTAS = {
    "financeiro": (
        "Olá! Obrigado pelo contato. Para verificar o seu pagamento, envie o comprovante "
        "(PIX ou boleto) e o e-mail da conta. Assim que o financeiro confirmar, o servidor é "
        "liberado e a fatura é atualizada. Se houve cobrança em duplicidade, o estorno é feito "
        "na mesma forma de pagamento."
    ),
    "conexao": (
        "Olá! Vamos verificar a sua conexão. Pode nos enviar o resultado de um ping e de um "
        "tracert para o IP do servidor, o horário em que o problema acontece e se afeta só você "
        "ou outros usuários? Enquanto isso, confira se o cliente do TeamSpeak está atualizado."
    ),
    "configuracao": (
        "Olá! Para essa configuração, acesse o servidor com a conta de Server Admin. Se perdeu "
        "a privilege key, podemos gerar uma nova pelo painel. Envie o nome do servidor e o que "
        "deseja configurar (grupos, permissões, canais, banner) que enviamos o passo a passo."
    ),
    "ddos": (
        "Olá! Já estamos verificando o servidor. A proteção anti-DDoS fica ativa o tempo todo "
        "e estamos analisando o tráfego agora. Informe o horário em que caiu e se alguém "
        "ameaçou derrubar o servidor; isso ajuda a ajustar o filtro. Retornamos em seguida."
    ),
    "cancelamento": (
        "Olá! Sentimos muito que queira cancelar. Podemos encerrar o plano ao fim do período "
        "já pago, sem nova cobrança. Antes, pode nos contar o motivo? Se for algum problema "
        "técnico, gostaríamos de tentar resolver primeiro."
    ),
    "comercial": (
        "Olá! Obrigado pelo interesse. Temos planos por quantidade de slots, todos com proteção "
        "anti-DDoS e servidor no Brasil, e o upgrade pode ser feito a qualquer momento sem "
        "perder as configurações. Informe quantos slots precisa que enviamos os valores."
    ),
}
