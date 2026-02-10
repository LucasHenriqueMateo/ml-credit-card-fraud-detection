# Credit Card Fraud Detection 💳

Este projeto aborda o desafio de detectar transações fraudulentas em cartões de crédito utilizando um conjunto de dados altamente desbalanceado. O notebook explora diversas técnicas de Machine Learning e Deep Learning, juntamente com métodos de balanceamento de classes, para identificar fraudes com precisão.

## 📋 Descrição do Projeto
O notebook `cc-fraud-detection-unbalanced-classes.ipynb` analisa transações realizadas por portadores de cartões europeus em setembro de 2013. O dataset contém 284.807 transações, das quais apenas 492 são fraudes (0,172%), apresentando um cenário clássico de dados desbalanceados.

## 🎯 Objetivo
- Realizar Análise Exploratória de Dados (EDA) para entender a distribuição das classes.
- Aplicar técnicas de pré-processamento, incluindo normalização de dados e remoção de colunas irrelevantes.
- Utilizar a técnica **SMOTE (Synthetic Minority Over-sampling Technique)** para balancear o conjunto de treinamento.
- Treinar e avaliar múltiplos modelos de classificação para distinguir transações legítimas de fraudulentas.

## 🚀 Fluxo de Trabalho
1.  **Aquisição de Dados**: Download do dataset via Kaggle API (`mlg-ulb/creditcardfraud`).
2.  **EDA**: Análise estatística e visualização da distribuição de classes (Fraude vs. Normal).
3.  **Pré-processamento**:
    - Normalização da coluna `Amount` usando `StandardScaler`.
    - Remoção da coluna `Time`.
    - Divisão em conjuntos de treino (70%) e teste (30%).
4.  **Balanceamento**: Aplicação do SMOTE apenas nos dados de treino para gerar exemplos sintéticos da classe minoritária.
5.  **Modelagem**:
    - **Random Forest**: Otimização com `RandomizedSearchCV`.
    - **Decision Tree**: Otimização com `GridSearchCV`.
    - **XGBoost**: Classificador baseado em gradiente boosting.
    - **Logistic Regression**: Modelo de linha de base.
    - **Deep Learning**: Rede Neural com camadas densas e Dropout (Keras/TensorFlow).
6.  **Avaliação**: Comparação de métricas como Acurácia, Precision, Recall, F1-Score e AUC-ROC.

## 🛠️ Técnicas e Bibliotecas Utilizadas
- **Python**: Linguagem principal.
- **Pandas & NumPy**: Manipulação de dados.
- **Seaborn & Matplotlib**: Visualização de dados (Matrizes de Confusão, Curvas ROC).
- **Imbalanced-learn (SMOTE)**: Técnica de oversampling para dados desbalanceados.
- **Scikit-learn**: Algoritmos de ML (Random Forest, Decision Tree, Logistic Regression) e métricas.
- **XGBoost**: Algoritmo de Gradient Boosting.
- **TensorFlow/Keras**: Construção da Rede Neural Artificial.

## 📈 Principais Resultados
- O **Random Forest** apresentou um dos melhores desempenhos gerais, com alto F1-Score (0.85) e precisão para a classe de fraude.
- O **XGBoost** e o modelo de **Deep Learning** mostraram excelente AUC-ROC (>98%), indicando boa capacidade de separação entre classes, embora com precisões variadas.
- A **Regressão Logística** teve alta taxa de falsos positivos (baixa precisão), apesar de um recall alto.
- O uso do SMOTE foi crucial para permitir que os modelos aprendessem padrões da classe minoritária.

## 💻 Como executar o notebook
1.  Instale as dependências:
    ```bash
    pip install -r requirements.txt
    ```
2.  Configure o arquivo `kaggle.json` para o download dos dados ou baixe manualmente o dataset `creditcard.csv`.
3.  Execute as células do notebook sequencialmente em um ambiente Jupyter.