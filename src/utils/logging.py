"""
src/utils/logging.py

Small shared logger so nodes can use logger.info(...) instead of bare
print(). Note: this file is named logging.py inside src/utils/, so
always import it as `from src.utils.logging import get_logger` —
never `import logging` from inside src/utils/ itself, or Python will
pick up this file instead of the standard library.
"""

import logging as _stdlib_logging


def get_logger(name: str = "torq") -> _stdlib_logging.Logger:
    logger = _stdlib_logging.getLogger(name)
    if not logger.handlers:
        handler = _stdlib_logging.StreamHandler()
        handler.setFormatter(_stdlib_logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(_stdlib_logging.INFO)
    return logger