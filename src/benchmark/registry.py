"""
Registro genérico usado por datasets, modelos e avaliadores.

Antes havia um dict manual por categoria (DATASET_REGISTRY, MODEL_REGISTRY),
cada um reimplementando a mesma lógica de "registra por nome / busca por
nome / erro claro se não existir". Um único mecanismo genérico (Registry[T])
padroniza esse comportamento: cada runner/loader/evaluator se registra via
decorator no ponto em que é definido, e o resto do framework nunca precisa
conhecer a lista completa de opções disponíveis — adicionar um modelo novo
não exige tocar em main.py nem em execution/.
"""
from __future__ import annotations

from typing import Callable, Dict, Generic, List, Type, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Registro nomeado de classes de um mesmo tipo T (modelos, datasets, avaliadores...)."""

    def __init__(self, kind: str):
        self._kind = kind
        self._items: Dict[str, Type[T]] = {}

    def register(self, name: str) -> Callable[[Type[T]], Type[T]]:
        """Uso como decorator: @REGISTRY.register("nome") na classe.
        Também funciona como chamada direta — REGISTRY.register("nome")(Classe) —
        para registrar uma classe definida em código que não queremos editar."""

        def decorator(cls: Type[T]) -> Type[T]:
            if name in self._items:
                raise ValueError(
                    f"{self._kind} '{name}' já registrado (classe {self._items[name].__name__})."
                )
            self._items[name] = cls
            return cls

        return decorator

    def get(self, name: str) -> Type[T]:
        if name not in self._items:
            raise ValueError(f"{self._kind} '{name}' não registrado. Disponíveis: {self.available()}")
        return self._items[name]

    def available(self) -> List[str]:
        return sorted(self._items)


DATASET_REGISTRY: Registry = Registry("Dataset loader")
MODEL_REGISTRY: Registry = Registry("Model runner")
EVALUATOR_REGISTRY: Registry = Registry("Evaluator")
