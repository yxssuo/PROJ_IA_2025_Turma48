# Projeto: Char-RNN para Geração de Letras de Música

Este projeto implementa uma IA generativa **treinada do zero**, utilizando uma **Rede Neural Recorrente (RNN) com LSTM** para gerar textos letra por letra. O modelo é treinado em um conjunto de letras de músicas, permitindo gerar novas letras no mesmo estilo.

---

## 🎯 Objetivo do Projeto

Criar um modelo de IA capaz de:

* Aprender padrões de escrita de músicas
* Gerar texto original baseado em um dataset
* Demonstrar domínio de preparação de dados, modelagem, treinamento e visualização
* Incluir gráficos de perda de treinamento (requisito do professor)

---

## 📁 Estrutura do Projeto

```
char-rnn-project/
│
├── data/
│   └── corpus.txt           # Dataset com letras de músicas
│
├── train_char_rnn.py        # Script de treinamento
├── generate.py              # Script para gerar texto treinado
├── README.md                # Este arquivo
└── models/
    └── char_rnn.pth         # Modelo treinado salvo (gerado após treinamento)
```

---

## 🧠 Como o Modelo Funciona

A IA usa uma RNN com LSTM que aprende sequência de caracteres. Ela prevê o próximo caractere dado um histórico anterior.

Fluxo:

1. Carrega o dataset
2. Cria um vocabulário de caracteres únicos
3. Converte texto em índices
4. Treina a RNN para prever o próximo caractere
5. Salva o modelo
6. Usa temperatura para gerar texto

---

## 🚀 Como Treinar o Modelo

Execute no terminal:

```
python train_char_rnn.py
```

O script vai:

* Ler `data/corpus.txt`
* Preparar os dados
* Treinar o modelo
* Gerar gráficos de perda
* Salvar `models/char_rnn.pth`

---

## 🎵 Como Gerar Texto

Após treinar o modelo, execute:

```
python generate.py
```

Isso irá gerar uma nova letra baseada no estilo do dataset.

---

## 📊 Gráficos Incluídos

O script de treinamento gera automaticamente:

* Curva de perda (loss) por epoch

Arquivo salvo:

```
plots/loss.png
```

Você pode usar essa imagem no relatório do projeto.