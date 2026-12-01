"""Save and load per-dataset graphs + embeddings to/from disk."""
from __future__ import annotations
import pickle
import logging
from pathlib import Path
from typing import Optional, Tuple
import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "graphs"


class GraphCache:
    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _graph_path(self, dataset: str) -> Path:
        return self.cache_dir / f"{dataset}_graph.pkl"

    def _emb_path(self, dataset: str) -> Path:
        return self.cache_dir / f"{dataset}_embeddings.npz"

    def save(self, dataset: str, graph: nx.DiGraph,
             node_ids: list, embeddings: np.ndarray) -> None:
        with open(self._graph_path(dataset), "wb") as f:
            pickle.dump(graph, f)
        np.savez_compressed(self._emb_path(dataset),
                            node_ids=np.array(node_ids, dtype=object),
                            embeddings=embeddings)
        logger.info(f"Saved graph for '{dataset}': {graph.number_of_nodes()} nodes")

    def load(self, dataset: str) -> Tuple[Optional[nx.DiGraph], Optional[list], Optional[np.ndarray]]:
        gp = self._graph_path(dataset)
        ep = self._emb_path(dataset)
        if not gp.exists() or not ep.exists():
            return None, None, None
        with open(gp, "rb") as f:
            graph = pickle.load(f)
        data = np.load(ep, allow_pickle=True)
        node_ids = data["node_ids"].tolist()
        embeddings = data["embeddings"]
        return graph, node_ids, embeddings

    def exists(self, dataset: str) -> bool:
        return self._graph_path(dataset).exists()

    def list_datasets(self) -> list:
        return [p.stem.replace("_graph", "") for p in self.cache_dir.glob("*_graph.pkl")]
