"""Contagion chains for the HFTCRNet port: upstream generate_contagionlist.py, seeded.

Upstream's `sort_edges_by_weight` shuffles each node's out-edges with the global, unseeded
`random.shuffle`, so its chains are not reproducible; here the global RNG is seeded right before
the same upstream function runs. Upstream reads the features with `load_data_for_quarter(q)`,
which also opens file(q+1); here only file(q) is read (hft_data.load_file, same parsing).

Panel size. Upstream indexes the chains by the raw bank id, takes the number of banks from the
largest id on an edge, and pads short chains with the id 4548 (AI4Risk's bank count, i.e. the zero
row appended after the last bank). Here the number of banks n comes from the node file (ids 0..n-1
in file order), a bank after the largest id on an edge gets no out-edge (as any bank without one
does upstream), and the padding id is n (`chain_paths`: upstream's get_all_paths_from_edge_index
with that one constant replaced). On AI4Risk every bank is on an edge in every quarter, so both
numbers are upstream's own (test_hft_generalize checks the chains against upstream's on every
readable quarter).
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "upstream"))
from generate_contagionlist import (  # noqa: E402  (upstream, verbatim)
    adjacency_list,
    find_paths,
    sort_edges_by_weight,
)

from hft_data import check_readable, load_file, read_rows  # noqa: E402

MAX_PATH_LENGTH = 8
MAX_PATHLIST_LENGTH = 8


def chain_paths(adjacency: list[list[int]], n: int) -> list[list[list[int]]]:
    """upstream get_all_paths_from_edge_index(adjacency, n, 8, 8), line for line (upstream's own find_paths), with its
    padding id, the literal 4548 there, replaced by n: the zero row after the last of n banks."""
    all_paths = []
    visited = [False] * n
    for node in range(n):
        current_path = []
        one_node_paths = []
        find_paths(adjacency, node, visited, current_path, one_node_paths, MAX_PATH_LENGTH)
        for sublist in one_node_paths:
            if len(sublist) < MAX_PATH_LENGTH:
                sublist.extend([n] * (MAX_PATH_LENGTH - len(sublist)))
        if len(one_node_paths) < MAX_PATHLIST_LENGTH:
            missing_paths = MAX_PATHLIST_LENGTH - len(one_node_paths)
            one_node_paths.extend([[n] * MAX_PATH_LENGTH] * missing_paths)
        all_paths.append(one_node_paths[0:MAX_PATHLIST_LENGTH])
    return all_paths


def contagion_chains(root: Path, q: str, seed: int) -> torch.Tensor:
    """[N, 8, 8, 70]: for every bank, up to 8 chains of up to 8 banks along file(q)'s directed
    edges, each bank replaced by its scaled features (padding = a zero row), as upstream."""
    check_readable(q)
    rows = read_rows(root / "edges" / f"edge_{q}.csv")
    edge_attr = torch.FloatTensor([float(w) for _, _, w in rows]).unsqueeze(0).permute(1, 0)
    single_edge_index = torch.IntTensor([[int(s), int(e)] for s, e, _ in rows])
    random.seed(seed)
    sort_edges = sort_edges_by_weight(single_edge_index, edge_attr)
    adjacency = adjacency_list(sort_edges, MAX_PATH_LENGTH)
    node_file = load_file(root, q)
    feature = node_file["features"]
    n = feature.shape[0]
    # upstream indexes chains by the raw bank id and pads with the row after the last bank: ids must be
    # 0..n-1 in file order, and every edge must join two of them
    if node_file["ids"] != [str(i) for i in range(n)]:
        raise RuntimeError(f"{q}: bank ids are not 0..{n - 1} in file order")
    if int(single_edge_index.min()) < 0 or len(adjacency) > n:
        raise RuntimeError(f"{q}: an edge names a bank id outside 0..{n - 1}")
    adjacency = adjacency + [[] for _ in range(n - len(adjacency))]     # banks after the largest id on an edge
    all_paths = chain_paths(adjacency, n)
    feature_extended = torch.cat((feature, torch.zeros((1, feature.shape[1]))), dim=0)
    return feature_extended[torch.IntTensor(all_paths).long()]
