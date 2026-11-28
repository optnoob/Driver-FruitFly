"""FruitFlyLight — MaleCNS v1.0 connectome in HighwayEnv.

Layers (imports flow downward only, CLAUDE.md §3):
    api/      transport + CLI     -> types, service
    service/  business logic      -> types, repo, bank
    bank/     action accounting   -> types
    repo/     IO + SDK adapters   -> types
    types/    dataclasses, enums  -> nothing
"""

__version__ = "0.1.0"
