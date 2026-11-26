import logging
from pathlib import Path

class LoggingConfig:

    @staticmethod
    def configurar_logger(nome="Pipeline"):

        # Diretório raiz do projeto
        project_dir = Path(__file__).resolve().parent.parent

        # Diretório de logs
        log_dir = project_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        log_file = log_dir / "pipeline.log"

        logger = logging.getLogger(nome)
        logger.setLevel(logging.INFO)

        # Evita duplicação de mensagens
        logger.propagate = False

        if logger.handlers:
            return logger

        # Formato das mensagens
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - "
            "%(levelname)s - %(message)s",
            datefmt="%d-%m-%Y"
        )

        # Log no console
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)

        # Log em arquivo
        file_handler = logging.FileHandler(
            log_file,
            encoding="utf-8"
        )
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)

        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

        return logger