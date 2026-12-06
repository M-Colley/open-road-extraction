# Vendored CosmiQ APLS

Upstream: https://github.com/CosmiQ/apls, commit 4a78807cafde62b773e3a1190177526853c61207, Apache-2.0 (`LICENSE.txt`).

Vendored modules: `apls.py`, `apls_utils.py`, `osmnx_funcs.py`, `apls_plots.py`. `osmnx_funcs.py` and `apls_plots.py` are unchanged. `apls.py` and `apls_utils.py` start with a two-line header comment naming the commit.

Used code path: `apls.make_graphs` and `apls.compute_apls_metric`, called from `orx.graph.apls`.

Not vendored: `graphTools.py` (needs fiona), `wkt_to_G.py`, `topo_metric.py`, `sp_metric.py`. `apls.execute`, `apls.main` and the other functions that use them raise `NameError` when called.

## Patches

| File | Location | Change | Reason |
|---|---|---|---|
| `apls.py` | imports | `import utm` wrapped in try/except ImportError, `utm = None` | `utm` is optional. `insert_point_into_G` calls it inside a bare `except` that falls back to `lat, lon = y, x`. These attributes are not used by the metric. |
| `apls.py` | imports | `sys.path.append(...)` and the sibling imports replaced by `from . import apls_utils, apls_plots, osmnx_funcs` | Package import. |
| `apls.py` | imports | Imports of `graphTools`, `wkt_to_G`, `topo_metric`, `sp_metric` removed | Modules are not vendored and are not on the code path. `graphTools` needs fiona. |
| `apls.py` | `_clean_sub_graphs` | `nx.connected_component_subgraphs(G_)` replaced by `(G_.subgraph(c) for c in nx.connected_components(G_))` | Removed in networkx 2.4. Not on the code path. |
| `apls_utils.py` | imports | `from osgeo import gdal, ogr, osr` wrapped in try/except ImportError, names set to None | GDAL Python bindings are not installed. Only functions off the code path use them. |
| `apls_utils.py` | `_nodes_near_origin`, `G_to_kdtree`, `_get_graph_extent`, `_get_node_positions` | `G_.node[n]` replaced by `G_.nodes[n]` (5 places) | `Graph.node` was removed in networkx 2.4. `insert_control_points` calls `G_to_kdtree` for graphs with more than 1,000 nodes, which real proposal graphs reach. |
| `apls_utils.py` | imports | `sys.path.append(...)` and `import osmnx_funcs` replaced by `from . import osmnx_funcs` | Package import. |
