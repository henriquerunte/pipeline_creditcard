from main.pipeline import DataPipeline

url = (
    "https://storage.googleapis.com/download.tensorflow.org/"
    "data/creditcard.csv"
)

pipeline = DataPipeline()

pipeline.execute(url)