import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve
from utils.logging_config import LoggingConfig

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV

class DataLoader:

    def __init__(self):
        self.logger = LoggingConfig.configurar_logger()
        self.scaler = StandardScaler()

    # Função para carregar arquivo no formato CSV passado como parâmetro
    def load_csv(self, url: str) -> pd.DataFrame:

        try:
            self.logger.info("Iniciando leitura do arquivo CSV: %s", url)
            dataframe = pd.read_csv(url)
            
            self.logger.info("Arquivo carregado com sucesso!")

            return dataframe

        except Exception as error:
            self.logger.error("Erro ao carregar arquivo CSV!")
            raise RuntimeError(
                f"Erro ao carregar CSV: {error}"
            ) from error

    # Função para remover registros duplicados no dataframe
    def remover_duplicados(self, dataframe):

        self.logger.info("Removendo registros duplicados...")

        return dataframe.drop_duplicates()

    # Função para remover registros nulos
    def remover_nulos(self, dataframe):

        self.logger.info("Removendo registros nulos...")

        return dataframe.dropna()

    # Função de verificação da distribuição de classes Fraudes / não fraudes
    def verificar_distribuicao_classes(self, dataframe):
    
        self.logger.info("Verificar distribuição das classes:")

        distribuicao = dataframe["Class"].value_counts(
            normalize=True
        )

        self.logger.info("%s", distribuicao)

        return distribuicao

    # Separar variáveis independentes e dependentes
    def separar_variaveis(self, dataframe):

        x = dataframe.drop("Class", axis=1)
        y = dataframe["Class"]

        return x, y

    # Dividir dados em treino e teste
    def dividir_dados(self, x, y):

        self.logger.info("Dividindo dados em treino e teste...")

        return train_test_split(
            x,
            y,
            stratify=y,
            test_size=0.3,
            random_state=42
        )
    
    # Função para normalização e valores
    def normalizar_valores(self, dataframe):

        self.logger.info("Normalizando coluna Amount...")

        dataframe["Amount_scaled"] = self.scaler.fit_transform(
            dataframe[["Amount"]]
        )

        return dataframe

    # Função para criar a variável logarítmica no dataframe - amount_log 
    def criar_variavel_log(self, dataframe):

        self.logger.info("Criando variável amount_log...")

        dataframe["amount_log"] = np.log1p(dataframe["Amount"])

        return dataframe

    # Função para treinamento do modelo
    def treinar_modelo(self, x_train, y_train):

        self.logger.info("Treinando modelo Logistic Regression...")

        model = LogisticRegression(max_iter=1000)

        model.fit(x_train, y_train)

        return model

    # Avaliar modelo
    def avaliar_modelo(self, model, x_test, y_test):

        self.logger.info("Avaliando modelo...")

        y_pred = model.predict(x_test)

        relatorio = classification_report(
            y_test,
            y_pred
        )

        self.logger.info("%s", relatorio)

        return y_pred
    
    # Gerar probabilidades
    def gerar_probabilidades(self, model, x_test):
        
        return model.predict_proba(x_test)[:, 1]
    
    # Gerar a curva ROC
    def gerar_curva_roc(self, y_test, y_probs):
        try:
            fpr, tpr, _ = roc_curve(y_test, y_probs)

            auc = roc_auc_score(y_test, y_probs)

            self.logger.info("AUC: %.4f", auc)

            plt.figure(figsize=(8, 5))
            plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
            plt.plot([0, 1], [0, 1], linestyle="--")

            plt.title("ROC Curve")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.legend()
            plt.grid()
            plt.show()    
            
        except Exception as error:
            self.logger.error("Erro ao gerar curva ROC.")
            raise RuntimeError(
                f"Erro ao gerar curva ROC: {error}"
            ) from error 

    # Função para gerar a curva de precisão
    def gerar_curva_precision_recall(self, y_test, y_probs):
        try:
            precision, recall, _ = precision_recall_curve(
                y_test,
                y_probs
            )
    
            plt.figure(figsize=(8, 5))
            plt.plot(recall, precision)
    
            plt.title("Precision Recall Curve")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.grid()
            plt.show()      
            
        except Exception as error:
            self.logger.error("Erro ao gerar curva de precisão e recall.")
            raise RuntimeError(
                f"Erro ao gerar curva de precisão e recall: {error}"
            ) from error

    # Gerar o relatório de classificação - árvore de decisão
    def gerar_relatorio_classificacao(self, x_train, y_train, x_test, y_test):
        try:

            self.logger.info("Gerando relatório de classificação...")
            
            rf = RandomForestClassifier(
                n_estimators=50,
                max_depth=10,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42                
            )
            rf.fit(x_train, y_train)
            y_pred_rf = rf.predict(x_test)

            self.logger.info("%s", classification_report(y_test, y_pred_rf))
            
        except Exception as error:
            self.logger.error("Erro ao gerar o relatório de classificação.")
            raise RuntimeError(
                f"Erro ao gerar o relatório de classificação: {error}"
            ) from error  

    # Gerar relatório de classificação por pipeline
    def gerar_relatorio_classificacao_pipeline(self, x_test, y_test, x_train, y_train, y_probs):
        try:
            self.logger.info("Gerando relatório de classificação por pipeline...")

            pipeline = Pipeline([("Scaler", StandardScaler()),
                                 ("Model", LogisticRegression(max_iter=1000))])

            pipeline.fit(x_train, y_train)

            y_pred = pipeline.predict(x_test)

            threshold = 0.3

            y_pred_custom = (y_probs > threshold).astype(int)

            self.logger.info(classification_report(y_test, y_pred_custom))

        except Exception as error:
            self.logger.error("Erro ao gerar o relatorio de classificação por pipeline.")
            raise RuntimeError(
                f"Erro ao gerar o relatório de classificação por pipeline: {error}"
            ) from error    

    # Função para geração do relatório de classificação com XGBoost
    def gerar_relatorio_classificacao_xgboost(self, x_test, y_test, x_train, y_train):
        try:
            self.logger.info("Gerando relatório de classificação por XGBoost...")

            # Instanciar o modelo
            xgb = XGBClassifier(
                scale_pos_weight=10,
                eval_metric="logloss",
                random_state=42,
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1
            )
    
            # Treinar o modelo
            xgb.fit(x_train, y_train)
            
            # Realizar previsões
            y_pred_xgb = xgb.predict(x_test)
    
            self.logger.info(classification_report(y_test, y_pred_xgb, zero_division=0))

            self.logger.info("Gerando gráfico em barra da importãncia das variáveis...")
            
            importancias = xgb.feature_importances_

            plt.bar(range(len(importancias)), importancias)
            plt.title("Importãncia das variáveis")
            plt.show()

            self.logger.info("Gerando gráfico de explicabilidade usando SHAP...")
            explainer = shap.Explainer(xgb)
            shap_values = explainer(x_test[:100])
            shap.plots.bar(shap_values)
        
        except Exception as error:
            self.logger.error("Erro ao gerar o relatório de classificação XGBoost.")
            raise RuntimeError(
                f"Erro ao gerar o relatório de classificação xgboost: {error}"
            ) from error

    # função para gerar melhor modelo
    def gerar_melhor_modelo(self, x_train, y_train):
        try:
            self.logger.info("Gerando melhor modelo...")
            
            param_grid = {
                "max_depth": [3, 5],
                "n_estimators": [50, 100]
            }

            grid = GridSearchCV(XGBClassifier(eval_metric="logloss"),
                                param_grid,
                                scoring="recall",
                                cv = 3)
            grid.fit(x_train, y_train)
            
            self.logger.info(grid.best_params_)
            
        except Exception as error:
            self.logger.error("Erro ao gerar melhor modelo.")
            raise RuntimeError(
                f"Erro ao gerar o melhor modelo: {error}"
            ) from error      
    
    