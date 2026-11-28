"""Shared fixtures. Builders live in tests/factories.py."""

from __future__ import annotations

import pytest
from factories import make_graph, make_manifest, make_nodes

from flylight.types.connectome import GraphArrays, GraphManifest, NodeTable


@pytest.fixture
def graph() -> GraphArrays:
    return make_graph()


@pytest.fixture
def nodes() -> NodeTable:
    return make_nodes()


@pytest.fixture
def manifest() -> GraphManifest:
    return make_manifest()
