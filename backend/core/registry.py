"""Explicit registration of engines and skins; no arbitrary dynamic imports."""


class Registry:
    def __init__(self, kind):
        self.kind, self._items = kind, {}

    def register(self, name, component):
        if not isinstance(name, str) or not name or name in self._items:
            raise ValueError(f'Invalid or duplicate {self.kind}: {name!r}')
        self._items[name] = component

    def get(self, name):
        try:
            return self._items[name]
        except KeyError as exc:
            raise ValueError(f'Unknown {self.kind}: {name!r}') from exc

    def names(self):
        return tuple(sorted(self._items))
