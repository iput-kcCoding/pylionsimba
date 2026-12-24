from __future__ import annotations

import logging

logger = logging.getLogger("pylionsimba")
logger.addHandler(logging.NullHandler())


def set_logging_level(level: int | str) -> None:
    """
    Set the level of the package logger and send its records to the console.

    Parameters
    ----------
    level : int or str
        Level understood by :mod:`logging`, for example ``"INFO"``.
    """
    if not any(type(handler) is logging.StreamHandler for handler in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s - [%(levelname)s] %(name)s: %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
