"""The HTTP search request must expose the same retrieval options as LeannSearcher.search()."""

from unittest.mock import Mock

import numpy as np
import pytest
from leann import server
from leann.api import BACKEND_REGISTRY, LeannBuilder
from pydantic import ValidationError


class _RouteRecorder:
    """Stands in for FastAPI so the handlers can be called without installing it."""

    def __init__(self, **_kwargs):
        self.handlers = {}

    def get(self, path, **_kwargs):
        return lambda handler: self.handlers.setdefault(path, handler)

    post = get


@pytest.fixture
def search_handler(monkeypatch):
    calls = []

    class RecordingSearcher:
        def __init__(self, index_path, **_kwargs):
            pass

        def search(self, **kwargs):
            calls.append(kwargs)
            return []

    monkeypatch.setattr(server, "_ensure_fastapi", lambda: (_RouteRecorder, RuntimeError, None))
    monkeypatch.setattr(server, "_resolve_index_path", lambda name: name)
    monkeypatch.setattr(server, "LeannSearcher", RecordingSearcher)
    return server.create_app().handlers["/indexes/{index_name}/search"], calls


def test_metadata_filters_and_vector_weight_reach_the_searcher(search_handler):
    handler, calls = search_handler
    filters = {"chapter": {"<=": 5}, "tags": {"in": ["fiction", "drama"]}}

    handler("docs", server.SearchRequest(query="q", metadata_filters=filters, vector_weight=0.4))

    assert calls[0]["metadata_filters"] == filters
    assert calls[0]["vector_weight"] == 0.4


def test_defaults_keep_the_previous_behaviour(search_handler):
    handler, calls = search_handler

    handler("docs", server.SearchRequest(query="q"))

    assert calls[0]["metadata_filters"] is None
    assert calls[0]["vector_weight"] == 1.0


@pytest.mark.parametrize("weight", [-0.1, 1.5])
def test_vector_weight_outside_zero_to_one_is_rejected(weight):
    with pytest.raises(ValidationError):
        server.SearchRequest(query="q", vector_weight=weight)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_k": 0},
        {"top_k": -1},
        {"complexity": 0},
        {"beam_width": 0},
        {"prune_ratio": -0.1},
        {"prune_ratio": 1.5},
        {"pruning_strategy": "bogus"},
    ],
)
def test_out_of_range_search_options_are_rejected(kwargs):
    # LeannSearcher.search() documents prune_ratio as 0.0-1.0 and a fixed set
    # of pruning strategies; the counts are positive. A negative top_k would
    # otherwise reach the BM25 query as LIMIT -1, returning every match.
    with pytest.raises(ValidationError):
        server.SearchRequest(query="q", **kwargs)


def test_boundary_search_options_reach_the_searcher(search_handler):
    handler, calls = search_handler

    handler(
        "docs",
        server.SearchRequest(
            query="q",
            top_k=1,
            complexity=1,
            beam_width=1,
            prune_ratio=1.0,
            pruning_strategy="local",
        ),
    )

    assert calls[0]["top_k"] == 1
    assert calls[0]["prune_ratio"] == 1.0
    assert calls[0]["pruning_strategy"] == "local"


@pytest.fixture
def search_with_backend(tmp_path, monkeypatch):
    """Run the handler against a real searcher, and return it with the searcher's backend."""
    factory = Mock()
    backend = factory.searcher.return_value
    backend.compute_query_embedding.return_value = np.zeros((1, 2), dtype=np.float32)
    backend.search.return_value = {"labels": [["reef"]], "distances": [[0.5]]}
    monkeypatch.setitem(BACKEND_REGISTRY, "http-test", factory)
    path = str(tmp_path / "docs.leann")
    builder = LeannBuilder(backend_name="http-test", dimensions=2)
    builder.add_text("coral reefs")
    builder.build_index_from_arrays(path, ["reef"], np.zeros((1, 2), dtype=np.float32))

    monkeypatch.setattr(server, "_ensure_fastapi", lambda: (_RouteRecorder, RuntimeError, None))
    monkeypatch.setattr(server, "_resolve_index_path", lambda name: path)
    handler = server.create_app().handlers["/indexes/{index_name}/search"]
    return lambda **options: handler(
        "docs", server.SearchRequest(query="coral", **options)
    ), backend


@pytest.mark.parametrize("options", [{"vector_weight": 0.0}, {"use_grep": True}])
def test_text_only_search_does_not_load_the_embedding_model(search_with_backend, options):
    search, backend = search_with_backend

    assert [hit.id for hit in search(**options)] == ["reef"]
    backend.compute_query_embedding.assert_not_called()
    backend._ensure_server_running.assert_not_called()


@pytest.mark.parametrize("recompute", [True, False])
def test_recompute_embeddings_decides_whether_the_embedding_server_is_used(
    search_with_backend, recompute
):
    search, backend = search_with_backend

    assert [hit.id for hit in search(recompute_embeddings=recompute)] == ["reef"]
    # One call warms the model up and one embeds the query
    uses_server = [
        call.kwargs["use_server_if_available"]
        for call in backend.compute_query_embedding.call_args_list
    ]
    assert uses_server == [recompute, recompute]
    assert backend._ensure_server_running.called is recompute
