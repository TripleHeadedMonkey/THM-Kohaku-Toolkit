"""Explicit, dependency-free extension points for feature translators.

Registration is intentional: no filesystem scanning, arbitrary imports or execution
of plugin names supplied by job files. Plugins translate data; they do not launch.
"""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Translator:
    name: str
    translate: Callable[[dict[str, Any]], dict[str, Any]]
    description: str = ''


class Registry:
    def __init__(self):
        self._items: dict[str, Translator] = {}

    def register(self, plugin: Translator) -> None:
        if not plugin.name or plugin.name in self._items:
            raise ValueError(f'Invalid or duplicate translator name: {plugin.name!r}')
        if not callable(plugin.translate):
            raise TypeError('Translator must be callable')
        self._items[plugin.name] = plugin

    def get(self, name: str) -> Translator:
        try:
            return self._items[name]
        except KeyError as exc:
            raise ValueError(f'No translator registered for {name!r}') from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))
