from __future__ import annotations


class OptionError(Exception):
    """An unknown option, or an invalid combination of options, was given."""


class ParameterError(Exception):
    """A parameter value is missing or outside its valid range."""


class ModelError(Exception):
    """The model cannot be used in the requested way."""


class SolverError(Exception):
    """No solution could be found with the chosen settings."""
