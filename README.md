# PROJ_IA_2025_Turma48
# Gerador de Letras Musicais com Char-RNN

## Equipe
- Matheus gomes santos — RA: 2225108463
Turma: 48 | Curso: Ciencia da computação | Período: Noturno | Ano: 2025

## Problema
Compor letras musicais é uma tarefa criativa que exige tempo e experiência. 
Para artistas iniciantes, criar ideias consistentes pode ser difícil. 
Este projeto busca automatizar parcialmente esse processo usando um modelo Char-RNN 
capaz de gerar letras originais a partir de um texto inicial fornecido pelo usuário.


## Abordagem de IA
Foi utilizado um modelo Char-RNN baseado em uma rede LSTM, treinado caracter por 
caractere para aprender padrões linguísticos do dataset de letras musicais. 
A métrica principal acompanhada durante o treinamento foi a curva de loss e a 
perplexidade, usadas para avaliar a qualidade do aprendizado.


## Dados
O dataset consiste em um arquivo .txt contendo letras musicais em português, 
coletadas manualmente. Todo o texto foi unificado em um único arquivo, 
convertido para minúsculas e limpo para remover caracteres inválidos.

Arquivo utilizado:
data/corpse.txt


## Como reproduzir
pip install -r requirements.txt
python train_char_rnn.py --data_path data/corpus.txt
python generate.py

## Resultados do Projeto
<img width="604" height="457" alt="image" src="https://github.com/user-attachments/assets/df3c9a0d-d4d2-41b3-a42a-ac450fa6ce88" />
<img width="1400" height="600" alt="image" src="https://github.com/user-attachments/assets/afcdd1a0-482b-4fee-b834-62b62da6eba0" />
<img width="800" height="500" alt="image" src="https://github.com/user-attachments/assets/40bce3ff-1474-4bee-af4f-e8ed31842264" />

# Estrutura

project/
│
├── data/
│ └── corpse.txt
│
├── plots/
│ ├── loss_curve.png
│ ├── perplexity_curve.png
│ ├── char_distribution.png
│
├── checkpoints/
│ ├── ck_epoch20.pt
│
├── train_char_rnn.py
├── generate.py
├── requirements.txt
└── README.md

Estrutura

(src/, data/, models/, reports/, notebooks/)
