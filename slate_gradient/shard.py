from dataclasses import dataclass
from .sample import Row

@dataclass(frozen=True, slots=True)
class Shard:
    key: str
    rows: tuple[Row, ...]

    def __post_init__(self):
        if not self.key:
            raise ValueError('missing shard key')
        object.__setattr__(self, 'rows', tuple(self.rows))
