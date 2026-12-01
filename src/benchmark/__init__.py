"""Russian СП (TAPIR) retrieval components.

- SPQueryPlanner          : blind intent classifier (route + structure extraction)
- SPHybridRetriever       : Cypher routes (point-in-time / provenance / hybrid / diff)
- SPHierarchicalRetriever : embedding hierarchical descent (topical / semantic)

The earlier Brazilian-Constitution benchmark systems live on the
`brazilian-archive` branch. Imports are kept lazy (done by callers) so this
package has no heavy import-time dependencies.
"""
