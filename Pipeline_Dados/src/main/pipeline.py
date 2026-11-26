import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from utils.utilities import DataLoader
from utils.logging_config import LoggingConfig

class DataPipeline:

    def __init__(self):
        self.logger = LoggingConfig.configurar_logger()
        self.loader = DataLoader()

    def extract(self, url: str) -> pd.DataFrame:

        self.logger.info(">>>>>> ETAPA 1 - EXTRACT")

        return self.loader.load_csv(url)

    def transform(self, dataframe: pd.DataFrame) -> pd.DataFrame:

        self.logger.info(">>>>>> ETAPA 2 - TRANSFORM")

        # Remover registros duplicados do dataframe
        dataframe = self.loader.remover_duplicados(dataframe)

        # Remover registros nulos do dataframe
        dataframe = self.loader.remover_nulos(dataframe)

        # Verificar distribuição das classes de fraude (1) e não fraude (0)
        self.loader.verificar_distribuicao_classes(dataframe)

        # Criar variável logarítmica
        self.loader.criar_variavel_log(dataframe)

        # Função para normalizar valores
        self.loader.normalizar_valores(dataframe)

        # Função para separar variáveis
        x, y = self.loader.separar_variaveis(dataframe)

        # Divisão treino e teste
        x_train, x_test, y_train, y_test = (self.loader.dividir_dados(x, y))

        # Treinamento
        model = self.loader.treinar_modelo(x_train, y_train)

        # Avaliação
        self.loader.avaliar_modelo(model, x_test, y_test)

        # Probabilidades
        y_probs = self.loader.gerar_probabilidades(model, x_test)

        # Gerar curva ROC
        self.loader.gerar_curva_roc(y_test, y_probs)

        # Gerar curva de precisão / recall
        self.loader.gerar_curva_precision_recall(y_test, y_probs)

        # Gerar o relatório de classificação
        self.loader.gerar_relatorio_classificacao(x_train, y_train, x_test, y_test)

        # Gerar o relatório de classificação por pipeline
        self.loader.gerar_relatorio_classificacao_pipeline(x_test, y_test, x_train, y_train, y_probs)

        # Gerar o relatório de classificação com XGBoost
        self.loader.gerar_relatorio_classificacao_xgboost(x_test, y_test, x_train, y_train)

        # Gerar melhor modelo
        self.loader.gerar_melhor_modelo(x_train, y_train)
        
        self.logger.info("Transformação concluída!")

        return dataframe

    def load(self, dataframe: pd.DataFrame):

        self.logger.info(">>>>>> ETAPA 3 - LOAD")

        dataframe.to_csv(
            "data/output/creditcard_tratado.csv",
            index=False
        )

        self.logger.info("Arquivo salvo com sucesso!")

    def execute(self, url: str):

        dataframe = self.extract(url)

        dataframe = self.transform(dataframe)

        self.load(dataframe)
