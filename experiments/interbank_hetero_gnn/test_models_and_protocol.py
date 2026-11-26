"""Unit tests for GraphSAGE, BWGNN, GPR-GNN, protocol boundaries, and GCN parity."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from data_protocol import assert_allowed_path, check_readable, load_pair
from models import (
    BWGNN,
    GCN,
    GPRGNN,
    GraphSAGE,
    MLP,
    UpstreamTrainer,
    calculate_theta2,
    get_gpr_norm_cache,
    get_sym_laplacian_cache,
    make_model,
    seed_everything,
    unn_laplacian,
)


class TestModelsAndWavelets(unittest.TestCase):
    def _toy_graph(self, n: int = 32, f: int = 16) -> Data:
        rng = np.random.RandomState(7)
        x = torch.tensor(rng.randn(n, f), dtype=torch.float32)
        # Keep nodes 0..3 isolated to test isolated-node handling.
        edges = []
        for u in range(4, n - 1):
            edges.append([u, u + 1])
            edges.append([u + 1, u])
        # Include a duplicate edge and a self-loop to verify clean coalescing.
        edges.append([5, 6])
        edges.append([6, 5])
        edges.append([7, 7])
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        y = torch.tensor(rng.randint(0, 4, size=n), dtype=torch.long)
        return Data(x=x, edge_index=edge_index, y=y)

    def test_shapes_and_log_softmax_normalization(self):
        data = self._toy_graph()
        for name in ("MLP", "GCN", "GraphSAGE", "BWGNN", "GPRGNN"):
            net = make_model(name, data.x.size(1), 4)
            net.eval()
            out = net(data)
            self.assertEqual(tuple(out.shape), (data.x.size(0), 4), name)
            self.assertTrue(bool(torch.isfinite(out).all()), name)
            probs = out.exp().sum(dim=-1)
            self.assertTrue(torch.allclose(probs, torch.ones_like(probs), atol=1e-5), name)

    def test_gradient_flow_all_parameters(self):
        data = self._toy_graph()
        for name in ("MLP", "GCN", "GraphSAGE", "BWGNN", "GPRGNN"):
            seed_everything(42)
            net = make_model(name, data.x.size(1), 4)
            net.train()
            out = net(data)
            loss = F.nll_loss(out, data.y)
            loss.backward()
            for pname, p in net.named_parameters():
                self.assertIsNotNone(p.grad, f"{name}.{pname} has None grad")
                self.assertTrue(bool(torch.isfinite(p.grad).all()), f"{name}.{pname} non-finite grad")
                if "bias" not in pname:
                    self.assertGreater(float(p.grad.abs().sum()), 0.0, f"{name}.{pname} zero grad")

    def test_graphsage_ego_preservation_on_isolated_nodes(self):
        data1 = self._toy_graph()
        data2 = data1.clone()
        # Perturb all non-isolated nodes (indices >= 4); isolated nodes 0..3 must remain identical.
        data2.x = data1.x.clone()
        data2.x[4:] = data2.x[4:] * 5.0 + 3.0
        net = GraphSAGE(data1.x.size(1), 4, hiddim=64, droprate=0.5)
        net.eval()
        out1 = net(data1)
        out2 = net(data2)
        self.assertTrue(torch.equal(out1[:4], out2[:4]))
        # Perturbing an isolated node's own features must move its logits via root_weight.
        data3 = data1.clone()
        data3.x = data1.x.clone()
        data3.x[0] = data3.x[0] + 2.0
        out3 = net(data3)
        self.assertFalse(torch.equal(out1[0], out3[0]))

    def test_bwgnn_beta_wavelet_exactness_and_partition_of_unity(self):
        thetas = calculate_theta2(d=2)
        expected = [
            [3.0, -3.0, 0.75],
            [0.0, 3.0, -1.5],
            [0.0, 0.0, 0.75],
        ]
        self.assertEqual(len(thetas), 3)
        for got_row, exp_row in zip(thetas, expected):
            np.testing.assert_allclose(got_row, exp_row, rtol=0, atol=1e-12)
        # Partition of unity: sum_p W_{p,2-p}(L) H == 3 * H for any graph and signal, including isolated nodes.
        data = self._toy_graph()
        net = BWGNN(data.x.size(1), 4, hiddim=16, d=2, droprate=0.0, lin=False)
        u, v, d_invsqrt = get_sym_laplacian_cache(data, data.x.size(0), data.x.dtype)
        h = torch.randn(data.x.size(0), 16)
        summed = sum(conv(h, u, v, d_invsqrt) for conv in net.convs)
        self.assertTrue(torch.allclose(summed, 3.0 * h, atol=1e-5))
        # Isolated nodes 0..3 have L_sym h_i = h_i -> filter outputs [0.75 h_i, 1.5 h_i, 0.75 h_i].
        c0, c1, c2 = [conv(h, u, v, d_invsqrt) for conv in net.convs]
        self.assertTrue(torch.allclose(c0[:4], 0.75 * h[:4], atol=1e-6))
        self.assertTrue(torch.allclose(c1[:4], 1.50 * h[:4], atol=1e-6))
        self.assertTrue(torch.allclose(c2[:4], 0.75 * h[:4], atol=1e-6))

    def test_gprgnn_ppr_init_norm_match_and_signed_learning(self):
        net = GPRGNN(16, 4, hiddim=32, K=10, alpha=0.1, droprate=0.0, dprate=0.0)
        gamma0 = net.gamma.detach().numpy()
        self.assertAlmostEqual(float(gamma0.sum()), 1.0, places=6)
        self.assertAlmostEqual(float(gamma0[0]), 0.1, places=7)
        self.assertAlmostEqual(float(gamma0[-1]), 0.9 ** 10, places=7)

        # Verify 1-step propagation matches PyG gcn_norm on simple undirected graph.
        data = self._toy_graph()
        u_nl, v_nl = data.edge_index[0], data.edge_index[1]
        keep = u_nl != v_nl
        pairs = torch.unique(
            torch.stack([torch.cat([u_nl[keep], v_nl[keep]]), torch.cat([v_nl[keep], u_nl[keep]])], dim=1), dim=0
        )
        ei_simple = pairs.t().contiguous()
        ei_norm, ew_norm = gcn_norm(ei_simple, None, num_nodes=data.x.size(0), improved=False, add_self_loops=True)
        h = torch.randn(data.x.size(0), 4)
        ref = torch.zeros_like(h)
        ref.index_add_(0, ei_norm[1], h[ei_norm[0]] * ew_norm.unsqueeze(-1))

        u, v, d_inv = get_gpr_norm_cache(data, data.x.size(0), data.x.dtype)
        scaled = h * d_inv
        agg = torch.zeros_like(h)
        agg.index_add_(0, v, scaled[u])
        got = agg * d_inv
        self.assertTrue(torch.allclose(got, ref, atol=1e-6))

        # Heterophilic bipartite toy task where neighbor labels are opposite, but node features are identical noise:
        # signed odd-step weights must become negative to separate bipartite sides given one seed feature.
        n = 20
        edges = [[i, i + 1] for i in range(n - 1)] + [[i + 1, i] for i in range(n - 1)]
        x_het = torch.zeros(n, 4)
        x_het[0, 0] = 1.0
        x_het[2, 0] = 1.0
        y_het = torch.tensor([i % 2 for i in range(n)], dtype=torch.long)
        het_data = Data(x=x_het, edge_index=torch.tensor(edges, dtype=torch.long).t().contiguous(), y=y_het)
        seed_everything(0)
        gpr = GPRGNN(4, 2, hiddim=16, K=4, alpha=0.1, droprate=0.0, dprate=0.0)
        opt = torch.optim.Adam(gpr.parameters(), lr=0.05)
        for _ in range(80):
            opt.zero_grad()
            loss = F.nll_loss(gpr(het_data), y_het)
            loss.backward()
            opt.step()
        self.assertTrue(bool((gpr.gamma.detach() < 0).any()))

    def test_zero_leakage_and_path_guards(self):
        with self.assertRaises(PermissionError):
            assert_allowed_path(Path("results/fdic_panel/nodes.csv"))
        with self.assertRaises(PermissionError):
            check_readable("2023Q4")
        with self.assertRaises(PermissionError):
            check_readable("2024Q1")

        # Synthetic 2-half leakage canary: corrupting test-half labels in [n:2n] leaves weights & outputs identical.
        n = 24
        rng = np.random.RandomState(11)
        x = torch.tensor(rng.randn(2 * n, 12), dtype=torch.float32)
        e1 = [[i, i + 1] for i in range(n - 1)] + [[i + 1, i] for i in range(n - 1)]
        e2 = [[n + i, n + i + 1] for i in range(n - 1)] + [[n + i + 1, n + i] for i in range(n - 1)]
        ei = torch.tensor(e1 + e2, dtype=torch.long).t().contiguous()
        y_clean = torch.tensor(list(rng.randint(0, 4, size=n)) + [-1] * n, dtype=torch.long)
        y_poison = y_clean.clone()
        y_poison[n:] = torch.tensor(rng.randint(0, 4, size=n), dtype=torch.long)

        for name in ("GraphSAGE", "BWGNN", "GPRGNN"):
            d_clean = Data(x=x.clone(), edge_index=ei.clone(), y=y_clean.clone())
            d_clean.batch_size = n
            d_poison = Data(x=x.clone(), edge_index=ei.clone(), y=y_poison.clone())
            d_poison.batch_size = n

            seed_everything(1234)
            tr1 = UpstreamTrainer(make_model(name, 12, 4), torch.device("cpu"))
            for _ in range(10):
                tr1.fit(d_clean)
            tr1.model.eval()
            out1 = tr1.model(d_clean)[n:].detach()

            seed_everything(1234)
            tr2 = UpstreamTrainer(make_model(name, 12, 4), torch.device("cpu"))
            for _ in range(10):
                tr2.fit(d_poison)
            tr2.model.eval()
            out2 = tr2.model(d_poison)[n:].detach()
            self.assertTrue(torch.equal(out1, out2), name)

        # Omitting batch_size must raise explicitly rather than falling back to full-graph loss.
        d_missing = Data(x=x.clone(), edge_index=ei.clone(), y=y_clean.clone())
        tr_err = UpstreamTrainer(make_model("GraphSAGE", 12, 4), torch.device("cpu"))
        with self.assertRaises(AttributeError):
            tr_err.fit(d_missing)

    def test_hand_computed_3node_irregular_wavelet_and_cache_invalidation(self):
        # 3-node irregular path 0 - 1 - 2: degrees [1, 2, 1].
        ei = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
        x = torch.eye(3, dtype=torch.float32)
        d3 = Data(x=x, edge_index=ei)
        net = BWGNN(3, 4, hiddim=3, d=2, droprate=0.0, lin=False)
        u, v, d_invsqrt = get_sym_laplacian_cache(d3, 3, x.dtype)

        s = 1.0 / np.sqrt(2.0)
        l_mat = np.array([[1.0, -s, 0.0], [-s, 1.0, -s], [0.0, -s, 1.0]], dtype=np.float64)
        l2_mat = l_mat @ l_mat
        i3 = np.eye(3, dtype=np.float64)
        exp_c0 = 3.0 * i3 - 3.0 * l_mat + 0.75 * l2_mat
        exp_c1 = 3.0 * l_mat - 1.5 * l2_mat
        exp_c2 = 0.75 * l2_mat
        c0, c1, c2 = [conv(x, u, v, d_invsqrt).numpy() for conv in net.convs]
        np.testing.assert_allclose(c0, exp_c0, atol=1e-6)
        np.testing.assert_allclose(c1, exp_c1, atol=1e-6)
        np.testing.assert_allclose(c2, exp_c2, atol=1e-6)

        # Multi-step signed GPR-GNN propagation vs explicit normalized adjacency powers.
        gpr = GPRGNN(3, 3, hiddim=8, K=2, alpha=0.1, droprate=0.0, dprate=0.0)
        with torch.no_grad():
            gpr.lin1.weight.zero_()
            gpr.lin1.bias.zero_()
            gpr.lin2.weight.zero_()
            gpr.lin2.bias.zero_()
            gpr.gamma.copy_(torch.tensor([0.5, -0.3, 0.2], dtype=torch.float32))
        # Test propagation directly on a known H0 via forward override check:
        a_tilde = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float64)
        deg_t = np.diag(1.0 / np.sqrt(a_tilde.sum(axis=1)))
        p_sym = deg_t @ a_tilde @ deg_t
        u_g, v_g, dinv_g = get_gpr_norm_cache(d3, 3, x.dtype)
        h0 = torch.tensor([[1.0, 0.0], [0.0, 2.0], [-1.0, 1.0]], dtype=torch.float32)
        h1 = torch.zeros_like(h0).index_add_(0, v_g, (h0 * dinv_g)[u_g]) * dinv_g
        h2 = torch.zeros_like(h1).index_add_(0, v_g, (h1 * dinv_g)[u_g]) * dinv_g
        got_poly = (0.5 * h0 - 0.3 * h1 + 0.2 * h2).numpy()
        exp_poly = (0.5 * i3 - 0.3 * p_sym + 0.2 * (p_sym @ p_sym)) @ h0.numpy()
        np.testing.assert_allclose(got_poly, exp_poly, atol=1e-6)

        # In-place edge_index.copy_ must invalidate both topology caches (0-1 vs 0-2).
        ei_mut = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        d_mut = Data(x=torch.tensor([[1.0], [0.0], [0.0]]), edge_index=ei_mut)
        u1, v1, di1 = get_sym_laplacian_cache(d_mut, 3, torch.float32)
        le_before = unn_laplacian(d_mut.x, u1, v1, di1).squeeze(-1).numpy()
        np.testing.assert_allclose(le_before, [1.0, -1.0, 0.0], atol=1e-6)
        ei_mut.copy_(torch.tensor([[0, 2], [2, 0]], dtype=torch.long))
        u2, v2, di2 = get_sym_laplacian_cache(d_mut, 3, torch.float32)
        le_after = unn_laplacian(d_mut.x, u2, v2, di2).squeeze(-1).numpy()
        np.testing.assert_allclose(le_after, [1.0, 0.0, -1.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
