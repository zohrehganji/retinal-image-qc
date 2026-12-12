"""retinal-image-qc: fast, dependency-light quality scoring for fundus, OCTA and OCT B-scan images."""

from .metrics import assess

__all__ = ["assess"]
__version__ = "0.1.0"
