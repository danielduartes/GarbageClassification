# ♻️ Garbage Classification

Modelo de visão computacional para classificar automaticamente tipos de lixo reciclável a partir de imagens, usando Transfer Learning com EfficientNetB0.

---

## 🎯 Objetivo

A separação incorreta do lixo é um dos maiores obstáculos para a reciclagem eficiente. Este projeto automatiza a identificação do tipo de material — podendo ser aplicado em lixeiras inteligentes, apps de coleta seletiva ou sistemas de triagem industrial.

---

## 📦 Dataset

- **Fonte:** [Garbage Classification — Kaggle](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)
- **Tamanho:** 2.527 imagens divididas em 6 categorias
- **Divisão:** 80% treino (2.022 imagens) / 20% validação (505 imagens)

| Categoria | Imagens |
|---|---|
| Paper | 594 |
| Glass | 501 |
| Plastic | 482 |
| Metal | 410 |
| Cardboard | 403 |
| Trash | 137 |

> ⚠️ Dataset desbalanceado — `trash` tem menos de 1/4 das imagens de `paper`, o que impacta o desempenho nessa categoria.

---

## 🗂️ Estrutura do Projeto

```
garbage-classification/
│
├── data/
│   └── Garbage classification/
│       ├── cardboard/
│       ├── glass/
│       ├── metal/
│       ├── paper/
│       ├── plastic/
│       └── trash/
│
├── models/
│   └── garbage_classifier.keras   # modelo treinado
│
├── garbage_classification.ipynb   # treinamento e avaliação
├── app.py                         # interface Gradio
└── requirements.txt
```

---

## 🤖 Modelagem

### Arquitetura — Transfer Learning com EfficientNetB0

- **Base:** EfficientNetB0 pré-treinado no ImageNet (4M parâmetros congelados)
- **Camadas adicionadas:** GlobalAveragePooling2D → Dropout(0.3) → Dense(6, softmax)
- **Parâmetros treináveis:** apenas 7.686 (0,2% do total)

### Data Augmentation
Aplicado durante o treino pra aumentar a variabilidade e reduzir overfitting:
- Espelhamento horizontal aleatório
- Rotação de até 20%
- Zoom aleatório de até 20%
- Variação de contraste de até 20%

### Treinamento
- **Otimizador:** Adam
- **Loss:** Sparse Categorical Crossentropy
- **Épocas:** 10 (com EarlyStopping patience=3)
- **Hardware:** CPU

---

## 📊 Resultados

### Acurácia por época
O modelo saiu de 60% na primeira época para 88% no treino e 87% na validação ao final — sem sinais de overfitting.

### Classification Report

| Classe | Precision | Recall | F1-Score |
|---|---|---|---|
| cardboard | 0.84 | 0.91 | 0.88 |
| glass | 0.85 | 0.82 | 0.84 |
| metal | 0.82 | 0.92 | 0.87 |
| paper | 0.90 | 0.87 | 0.88 |
| plastic | 0.84 | 0.81 | 0.82 |
| trash | 0.81 | 0.65 | 0.72 |
| **accuracy** | | | **0.85** |

### Principais observações
- **Paper e cardboard** tiveram os melhores resultados — materiais com texturas bem distintas
- **Glass e plastic** se confundem entre si — ambos são transparentes, o que é esperado até para humanos
- **Trash** teve o pior desempenho pelo desbalanceamento e pela natureza genérica da categoria

---

## 🚀 Interface — Gradio

A aplicação permite enviar uma foto e retorna as probabilidades para cada categoria em tempo real.

**Como rodar:**

```bash
pip install -r requirements.txt
python app.py
```

---

## 🛠️ Tecnologias

- Python 3.11
- TensorFlow / Keras
- EfficientNetB0 (ImageNet)
- Scikit-learn
- Gradio
- Matplotlib, NumPy