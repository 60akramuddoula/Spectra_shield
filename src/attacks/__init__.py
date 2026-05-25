# SpectraShield — Attacks module
from .nearest_neighbor import NearestNeighborDecodingAttack
from .inverse_mapping import InverseMappingModelAttack

__all__ = ["NearestNeighborDecodingAttack", "InverseMappingModelAttack"]
