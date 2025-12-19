import os
import logging
from logging.handlers import RotatingFileHandler


def get_logger():
    logger = logging.getLogger("tmu_reports")
    if not logger.handlers:
        os.makedirs("debug_reports", exist_ok=True)
        fh = RotatingFileHandler(os.path.join("debug_reports", "report_generation.log"), maxBytes=1_000_000, backupCount=5)
        fh.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.setLevel(logging.INFO)
    return logger


def save_buffer(buffer, filename):
    os.makedirs("debug_reports", exist_ok=True)
    path = os.path.join("debug_reports", filename)
    # buffer may be str, bytes, or BytesIO
    try:
        if isinstance(buffer, str):
            with open(path, "w", encoding="utf-8") as f:
                f.write(buffer)
        else:
            data = buffer.getvalue() if hasattr(buffer, "getvalue") else buffer
            with open(path, "wb") as f:
                f.write(data)
        return path
    except Exception as e:
        logger = get_logger()
        logger.exception(f"Failed to save buffer to {path}: {e}")
        raise
