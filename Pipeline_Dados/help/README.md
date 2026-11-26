# Nome: Henrique Runte de Mattos - Data: 26/11/2026
# Projeto: Pipeline de dados
#
# Detecção de Fraudes em Cartões de Crédito

## 1. O problema e o impacto do desbalanceamento

Este projeto tem como objetivo desenvolver um pipeline de Machine Learning para identificar transações fraudulentas em cartões de crédito, utilizando a base pública `creditcard.csv`, disponibilizada pelo TensorFlow:

<https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv>

A variável `Class` identifica o tipo da transação:

- `0`: transação legítima (não fraude);
- `1`: transação fraudulenta.

O conjunto de dados é altamente DESBALANCEADO: a quantidade de transações legítimas é muito superior à quantidade de fraudes. Esse cenário afeta diretamente o treinamento e, principalmente, a avaliação dos modelos.

Em uma base desbalanceada, a acurácia isolada pode transmitir uma impressão incorreta de desempenho. Um classificador que prevê todas as transações como legítimas pode alcançar uma acurácia elevada e, ainda assim, não identificar nenhuma fraude.

Por esse motivo, a avaliação prioriza as métricas da classe positiva (`Class = 1`):

- **Recall (revocação):** proporção das fraudes reais que foram identificadas. É importante para medir quantas fraudes deixam de passar despercebidas.
- **Precisão:** proporção das transações classificadas como fraude que realmente são fraudulentas. Ajuda a avaliar o volume de alertas incorretos.
- **F1-score:** média harmônica entre precisão e recall. Permite observar o equilíbrio entre a identificação de fraudes e a geração de falsos alertas.

A escolha do melhor modelo deve considerar o custo de falsos negativos (fraudes não detectadas) e falsos positivos (transações legítimas sinalizadas como fraude), e não apenas a acurácia.

## 2. Preparação dos dados

A preparação dos dados foi organizada em etapas para manter o processo reproduzível e evitar vazamento de informações entre treino e teste.

1. **Carregamento:** leitura do arquivo `creditcard.csv` a partir da fonte pública disponibilizado pelo tensorflow.
2. **Verificação inicial:** análise das dimensões, tipos de dados, valores ausentes, valores duplicados e distribuição da variável `Class`.
3. **Remoção de duplicidades:** exclusão de registros duplicados e nulos, quando existentes.
4. **Tratamento de valores ausentes:** remoção dos registros com valores ausentes / duplicados, conforme a estratégia adotada no pipeline.
5. **Transformação de `Amount`:** aplicação de `log1p` (`log(1 + Amount)`) para reduzir a assimetria da variável de valor da transação.
6. **Separação entre atributos e alvo:** `Class` foi definida como variável alvo; as demais colunas foram utilizadas como atributos preditores.
7. **Divisão estratificada:** separação entre treino e teste preservando, tanto quanto possível, a proporção de fraudes e transações legítimas em cada subconjunto.
8. **Padronização:** utilização de `StandardScaler` para padronizar os atributos. O scaler deve ser ajustado somente com os dados de treino e depois aplicado aos dados de teste, evitando vazamento de dados.

A transformação `log1p` é aplicada à variável `Amount`. A padronização é especialmente relevante para a Regressão Logística, pois modelos baseados em distância ou otimização podem ser sensíveis à escala dos atributos.

## 3. Modelos avaliados

Foram considerados três algoritmos, permitindo comparar um modelo linear de referência com métodos baseados em árvores.

### 3.1 Regressão Logística — baseline

A Regressão Logística foi utilizada como modelo inicial de referência. Para lidar com o desbalanceamento, foi configurada com:

```python
class_weight="balanced"
```

Essa configuração aumenta o peso atribuído à classe minoritária durante o treinamento.

### 3.2 Random Forest

O Random Forest combina várias árvores de decisão e consegue representar relações não lineares entre os atributos. Foi configurado com ponderação de classes:

class_weight="balanced"

Configuração utilizada no pipeline:

- `thershold=0.3`

### 3.3 XGBoost

O XGBoost utiliza boosting de árvores, construindo os modelos de forma sequencial para corrigir erros das etapas anteriores. Para tratar o desbalanceamento, foi utilizado `scale_pos_weight`, calculado pela razão entre a quantidade de exemplos negativos e positivos no conjunto de treino.

Configuração utilizada no pipeline:

- `n_estimators=100`
- `max_depth=6`
- `learning_rate=0.1`
- `scale_pos_weight=10`
- `random_state=42`
- `eval_metric="logloss"`

O peso da classe positiva deve ser calculado com base nos dados de treino, sem utilizar informações do conjunto de teste.

## 4. Comparação dos modelos

A comparação deve considerar exclusivamente as métricas da classe de fraude (`Class = 1`). Preencha a tabela abaixo com os resultados efetivamente obtidos na execução do pipeline.

| Modelo              | Precisão — fraude | Recall — fraude | F1-score — fraude |
| pipeline            |    1.00 - 0.82    |   1.00 - 0.63   |     1.00 - 0.71   |
| Regressão Logística |    1.00 - 0.86    |   1.00 - 0.59   |     1.00 - 0.70   |
| Random Forest       |    1.00 - 0.78    |   1.00 - 0.78   |     1.00 - 0.78   |
| XGBoost             |    1.00 - 0.92    |   1.00 - 0.76   |     1.00 - 0.83   |

### Interpretação dos resultados

- Um recall maior significa que o modelo identificou uma parcela maior das fraudes existentes.
- Uma precisão maior significa que uma parcela maior dos alertas de fraude estava correta.
- Um F1-score maior indica melhor equilíbrio entre precisão e recall.

Em uma aplicação de prevenção a fraudes, pode ser adequado priorizar recall, pois deixar uma fraude passar pode gerar prejuízo. Entretanto, reduzir demais o limiar pode aumentar os falsos positivos e gerar bloqueios ou verificações desnecessárias. A decisão deve considerar o impacto operacional e financeiro.

## 5. Limiar de decisão

Por padrão, muitos classificadores utilizam `0.5` como limiar: uma transação é classificada como fraude quando a probabilidade estimada para a classe `1` é igual ou superior a esse valor.

Neste projeto, foi considerado o limiar de **0.30** como ponto inicial de avaliação. Com esse limiar, o modelo sinaliza uma transação como fraude quando:

max_depth:5 
n_estimators: 50

Um limiar menor que `0.5` tende a aumentar a quantidade de transações classificadas como fraude. Isso pode elevar o recall, mas também pode reduzir a precisão, pois mais transações legítimas podem gerar alertas.

O limiar `0.30` deve ser tratado como uma escolha experimental inicial, e não como um valor universalmente ideal. A seleção definitiva deve ser feita com dados de validação, observando a curva precisão-recall, a matriz de confusão e o custo dos erros. O conjunto de teste deve permanecer reservado para a avaliação final.

**Limiar adotado nesta análise:** `0.30` (a confirmar após a avaliação final).

## 6. Explicabilidade com SHAP

O SHAP (*SHapley Additive exPlanations*) foi utilizado para interpretar as previsões do modelo baseado em árvores, especialmente o XGBoost.

A análise global pode ser feita calculando a média dos valores absolutos de SHAP de cada atributo. Em seguida, um gráfico de barras apresenta os atributos com maior impacto médio nas previsões.

Exemplo da abordagem:

```python
import shap
import matplotlib.pyplot as plt

explainer = shap.Explainer(xgb)
shap_values = explainer(x_test[:100])
shap.plots.bar(shap_values)

```

O gráfico permite identificar quais atributos mais influenciaram as previsões do modelo, considerando a magnitude média de suas contribuições.

**Resultado da análise SHAP:** inserir aqui os atributos que apareceram no topo do gráfico gerado na execução, na ordem observada. Não se deve assumir previamente que `V14`, `V12`, `V10` ou `V17` são os mais importantes: esses nomes são apenas exemplos e precisam ser confirmados pelo resultado real.

É importante destacar que importância SHAP representa contribuição para as previsões do modelo. Ela não comprova, por si só, causalidade nem significa que uma variável isoladamente determina a ocorrência de fraude.

## 7. O que foi aprimorado em relação à solução da Expert

A implementação foi ampliada para formar um fluxo de trabalho mais completo, modular e comparável. As principais evoluções consideradas foram:

1. **Pipeline estruturado:** organização das etapas de carregamento, preparação, treinamento, avaliação e explicabilidade, em vez de concentrar todo o processamento em um único bloco.
2. **Preparação explícita dos dados:** inclusão da transformação `log1p` em `Amount`, padronização com `StandardScaler` e divisão estratificada entre treino e teste.
3. **Comparação de algoritmos:** utilização da Regressão Logística como baseline e comparação com Random Forest e XGBoost.
4. **Tratamento do desbalanceamento:** uso de `class_weight="balanced"` nos modelos compatíveis e de `scale_pos_weight` no XGBoost.
5. **Avaliação orientada à fraude:** destaque para precisão, recall e F1-score da classe `1`, em vez de depender somente da acurácia.
6. **Ajuste do limiar:** consideração de um limiar de `0.30`, permitindo avaliar o efeito da mudança do ponto de decisão sobre falsos positivos e falsos negativos.
7. **Explicabilidade:** inclusão de SHAP para investigar quais atributos mais contribuíram para as previsões do modelo.
8. **Organização e rastreabilidade:** separação das responsabilidades do código e registro das etapas e resultados, facilitando manutenção e reprodução dos             experimentos.
---

## 8. Conclusão

O projeto de detecção de fraudes demonstrou  que a análise exige mais do que maximizar a acurácia. 
O forte desbalanceamento da base torna essencial avaliar o desempenho na classe minoritária e analisar o compromisso entre recall e precisão. 
A comparação entre Regressão Logística, Random Forest e XGBoost permite observar diferentes abordagens para o problema. O ajuste do limiar complementa a avaliação, enquanto o SHAP acrescenta transparência ao mostrar quais atributos contribuíram para as previsões.
A escolha final do modelo deve combinar três fatores: 
    1. Custo operacional dos falsos positivos e falsos negativos.
    2. Resultados quantitativos obtidos no conjunto de teste.
    3. Capacidade de explicar as decisões do sistema.
---

## Como executar

1. Instale as dependências utilizadas pelo projeto:
    1.1 Pandas
    1.2 numpy
    1.3 Matplotlib
    1.4 scikit-learn
    1.5 logging
    1.6 XGBoost
    1.7 SHAP
2. Disponibilize o arquivo `creditcard.csv` no caminho configurado no projeto ou utilize a rotina de carregamento da URL.
3. Execute o ponto de entrada do pipeline (por exemplo, `src/run.py`).
4. Atualize a tabela de métricas e a seção de SHAP com os resultados reais gerados pela execução.
5. Carrega o arquivo tratado na pasta data/output/creditcard_tratado.csv
6. Gera um arquivo de logs com informações das etapas realizadas no pipeline
---

## Tecnologias utilizadas

- Python
- Pandas e NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- logging
