# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""v7 contact-token additions and the network's hidden state (design spec section 13): the 23-channel token with
the partner mass ratio and the partner velocity at the contact point on body pairs (zero on plane, disc and
static-face pairs, identical across the capacity layout, the 19 old channels in their old order), the width shared
by contact and features, NetOutput.hidden, and the checkpoint adapter that zero-pads a pre-v7 token encoder and
keeps the parameters a checkpoint lacks."""

import math
import unittest

import torch

from experiments.lido import contact, features, physics
from experiments.lido.augment import Augmenter
from experiments.lido.config import TrainConfig
from experiments.lido.features import EDGE_WIDTH, NODE_WIDTH, SENDER_WIDTH, TOKEN_WIDTH, unpack
from experiments.lido.grid import Grid, GridCache
from experiments.lido.network import TOKEN_ENCODER_WEIGHT, Net, adapt_state_dict
from experiments.lido.rollout import load_network
from experiments.lido.runner import scene_batch
from experiments.lido.scenes_v5 import sample_scene
from experiments.lido.structs import Features, NetOutput
from experiments.lido.tests.test_body_contact import SMALL_CFG, two_boxes
from experiments.lido.tests.test_contact import DOWN, make_batch, make_scene, proper_rotation
from experiments.lido.tests.test_scene_runner import MASTER, scene_cfg
from experiments.lido.tests.test_static_faces import boxes_with_faces, quad, static_rows

# the capped forms these tests describe (the squash formula, the sigmoid step, the zero step-head start); the
# defaults are the capless forms since 2026-10-14
CAPPED_CFG = TrainConfig.from_dict(
    {**SMALL_CFG.to_dict(), "correction_direction": "squash", "translation_mode": "absolute"}
)

DT = torch.float64
OLD = contact.TOKEN_DIM_V6  # the 19 channels of v5 / v6
MASS = 19  # log(M_partner / M_owner)
VEL = slice(20, 23)  # partner velocity at the contact point, cell frame
NEW = slice(OLD, contact.TOKEN_DIM)
V_BODY = torch.tensor([[0.1, -0.2, 0.3], [-0.4, 0.5, 0.6]], dtype=DT)  # rigid velocities of the two boxes


def box_pile(**kw):
    """A 2x2x2 box resting on a 3x3x3 box (mass ratio 8 : 27), pairs detected at rest, then the bodies given the
    rigid velocities V_BODY (the pairs are frozen: the detection margin does not see them)."""
    b = two_boxes(sides=((3, 3, 3), (2, 2, 2)), noise=0.02, **kw)
    b.pairs = contact.detect(b, b.X, b.V)
    b.V = V_BODY[b.corner_obj]
    return b


def partner_velocity(b, R):
    """The expected channels 20-22: R[cell]^T of the mean of V over the partner face's corners, body rows only."""
    p = b.pairs
    is_body = p.partner_body >= 0
    face = p.partner_face.masked_fill(~is_body, 0)
    v = b.V[b.sample_corners[face]].mean(1)
    Rt = R[p.cell].transpose(-1, -2).to(v.dtype)
    return torch.einsum("qab,qb->qa", Rt, v) * is_body[:, None].to(v.dtype)


def log_mass_ratio(b):
    """The expected channel 19 from `physics.total_mass`, body rows only."""
    p = b.pairs
    is_body = p.partner_body >= 0
    M = physics.total_mass(b)
    ratio = (M[p.partner_body.masked_fill(~is_body, 0)].log() - M[p.obj].log()).clamp(-7.0, 7.0)
    return ratio * is_body.to(ratio.dtype)


class TestWidth(unittest.TestCase):
    def test_one_source_of_truth(self):
        self.assertEqual(contact.TOKEN_DIM, 23)
        self.assertEqual(TOKEN_WIDTH, contact.TOKEN_DIM)
        self.assertIs(features.TOKEN_WIDTH, contact.TOKEN_DIM)
        self.assertEqual(contact.TOKEN_DIM_V6, 19)
        self.assertEqual(contact.TOKEN_DIM, contact.TOKEN_DIM_V6 + 4)


class TestBodyPairs(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.b = box_pile()
        self.R = proper_rotation(self.b.C)
        p = self.b.pairs
        self.assertTrue((p.kind == contact.KIND_BODY).all())
        self.rows0, self.rows1 = p.obj == 0, p.obj == 1  # owned by the big box (partner small) and the reverse
        self.assertGreater(int(self.rows0.sum()), 0)
        self.assertGreater(int(self.rows1.sum()), 0)

    def test_mass_ratio_channel(self):
        b = self.b
        M = physics.total_mass(b)
        self.assertAlmostEqual((M[1] / M[0]).item(), 8.0 / 27.0, places=12)  # lumped masses sum to the volumes
        t = contact.contact_tokens(b, b.X, self.R)
        self.assertEqual(t.shape, (b.pairs.count, 23))
        self.assertTrue(
            torch.allclose(t[self.rows0, MASS], torch.full((int(self.rows0.sum()),), math.log(8 / 27), dtype=DT))
        )
        self.assertTrue(
            torch.allclose(t[self.rows1, MASS], torch.full((int(self.rows1.sum()),), math.log(27 / 8), dtype=DT))
        )
        self.assertTrue(torch.allclose(t[:, MASS], log_mass_ratio(b)))

    def test_mass_ratio_is_clipped(self):
        b = self.b
        b.material.rho[0] *= 1e5  # the big box becomes a wall: log(8 / 27) - log(1e5) = -12.7 -> -7
        t = contact.contact_tokens(b, b.X, self.R)
        self.assertTrue((t[self.rows0, MASS] == -contact.MASS_RATIO_CLIP).all())
        self.assertTrue((t[self.rows1, MASS] == contact.MASS_RATIO_CLIP).all())

    def test_partner_velocity_in_the_cell_frame(self):
        b = self.b
        t = contact.contact_tokens(b, b.X, self.R)
        Rt = self.R[b.pairs.cell].transpose(-1, -2)
        # rigid partners: the face mean is the body's velocity; rows of body 0 see body 1 and the reverse
        expected = torch.einsum("qab,qb->qa", Rt, V_BODY[b.pairs.partner_body])
        self.assertLess((t[:, VEL] - expected).abs().max().item(), 1e-12)
        self.assertTrue(torch.allclose(t[:, VEL], partner_velocity(b, self.R)))
        # a deforming partner: the mean over the four corners of the partner face
        b.V = b.V + 0.05 * torch.randn(b.N, 3, dtype=DT)
        t = contact.contact_tokens(b, b.X, self.R)
        self.assertLess((t[:, VEL] - partner_velocity(b, self.R)).abs().max().item(), 1e-12)
        # the world-frame velocity with the identity frame
        eye = torch.eye(3, dtype=DT).expand(b.C, 3, 3)
        t = contact.contact_tokens(b, b.X, eye)
        self.assertTrue(torch.allclose(t[:, VEL], b.V[b.sample_corners[b.pairs.partner_face]].mean(1)))

    def test_old_channels_unchanged_in_their_order(self):
        b = self.b
        t = contact.contact_tokens(b, b.X, self.R)
        b.V = torch.zeros_like(b.V)
        t0 = contact.contact_tokens(b, b.X, self.R)
        self.assertTrue(torch.equal(t[:, :OLD], t0[:, :OLD]))  # the velocity enters the new channels only
        self.assertTrue((t0[:, VEL] == 0).all())
        self.assertFalse((t[:, VEL] == 0).all())
        # the v5 layout: positions, point, normal (0-8), gap, approach, r_p / r, log1p kappa, beta, mu_f, one-hot, self
        eye = torch.eye(3, dtype=DT).expand(b.C, 3, 3)
        t = contact.contact_tokens(b, b.X, eye)
        centre = b.X[b.cells[b.pairs.cell]].mean(1)
        xs, p, n, gap, _, delta = contact._geometry(b, b.X, b.pairs)
        self.assertTrue(torch.allclose(t[:, 0:3], xs - centre))
        self.assertTrue(torch.allclose(t[:, 3:6], p - centre))
        self.assertTrue(torch.allclose(t[:, 6:9], n))
        self.assertTrue(torch.allclose(t[:, 9], gap / contact.R_SAMPLE))
        self.assertTrue(torch.allclose(t[:, 10], -(n * delta).sum(-1) / contact.R_SAMPLE))
        self.assertTrue((t[:, 11] == 1.0).all())
        m, o = b.material, b.pairs.obj
        self.assertTrue(torch.allclose(t[:, 12], torch.log1p(m.kappa[o])))
        self.assertTrue(torch.allclose(t[:, 13], m.beta[o]))
        self.assertTrue(torch.allclose(t[:, 14], m.mu_f[o]))
        self.assertTrue((t[:, 15:18].argmax(1) == contact.KIND_BODY).all())
        self.assertTrue((t[:, 15:18].sum(1) == 1.0).all())
        self.assertTrue((t[:, 18] == 0).all())

    def test_capacity_layout_matches_compaction(self):
        b = self.b
        compact = b.pairs
        t1 = contact.contact_tokens(b, b.X, self.R)
        b.pairs = contact.detect(b, b.X, torch.zeros_like(b.V), capacity=True)
        self.assertFalse(b.pairs.valid.all())  # padded rows present
        t2 = contact.contact_tokens(b, b.X, self.R)
        self.assertEqual(t2.shape, (b.pairs.count, 23))
        self.assertTrue(torch.isfinite(t2).all())
        self.assertTrue(torch.equal(t2[b.pairs.valid], t1))
        self.assertTrue((t2[~b.pairs.valid][:, NEW] == 0).all())
        b.pairs = compact


class TestNonBodyPartners(unittest.TestCase):
    def test_plane_rows_are_zero(self):
        b = box_pile(plane_d=-0.3)  # the big box's bottom samples see the plane as well
        p = b.pairs
        plane, body = p.kind == 0, p.kind == contact.KIND_BODY
        self.assertGreater(int(plane.sum()), 0)
        self.assertGreater(int(body.sum()), 0)
        t = contact.contact_tokens(b, b.X, proper_rotation(b.C))
        self.assertTrue((t[plane][:, NEW] == 0).all())
        self.assertFalse((t[body][:, VEL] == 0).any(0).all())
        self.assertTrue((t[body, MASS] != 0).all())

    def test_disc_rows_are_zero(self):
        torch.manual_seed(2)
        grid = Grid.build((2, 2, 3))
        scene = make_scene(points=[(1.0, 2.8, 1.5)], normals=[DOWN], radii=[1.5])
        b = make_batch(grid, scene)
        p = b.pairs
        self.assertGreater(int((p.kind == contact.KIND_STATIC).sum()), 0)
        self.assertGreater(int((p.kind == 0).sum()), 0)
        self.assertFalse((p.kind == contact.KIND_BODY).any())
        t = contact.contact_tokens(b, b.x, proper_rotation(b.C))
        self.assertEqual(t.shape, (p.count, 23))
        self.assertTrue((t[:, NEW] == 0).all())
        self.assertTrue(torch.equal(t[:, 15:18].argmax(1), p.kind))

    def test_static_face_rows_are_zero(self):
        face = quad((1.5, 0.0, 1.5), normal=(0.3, 1.0, -0.2), sides=(8.0, 8.0), angle=0.4)
        b = boxes_with_faces([face], offsets=((0.0, 0.6, 0.0),), plane_d=-0.3, noise=0.02)
        b.pairs = contact.detect(b, b.X, b.V)
        rows = static_rows(b.pairs)
        self.assertGreater(int(rows.sum()), 0)
        self.assertTrue((b.pairs.partner_body[rows] == contact.PARTNER_STATIC).all())
        b.V = b.V + 0.3  # a moving body: still nothing in the partner channels of its static pairs
        t = contact.contact_tokens(b, b.X, torch.eye(3, dtype=DT).expand(b.C, 3, 3))
        self.assertEqual(t.shape, (b.pairs.count, 23))
        self.assertTrue(torch.isfinite(t).all())
        self.assertTrue((t[:, NEW] == 0).all())
        self.assertTrue((t[rows, 11] == contact.RADIUS_CHANNEL_CAP).all())


class TestScenePile(unittest.TestCase):
    """A v5 scene with bodies resting on pinned bodies (CPU, float32, `scenes_v5.sample_scene` through
    `runner.scene_batch`): the first seed with body pairs."""

    @classmethod
    def setUpClass(cls):
        cfg = scene_cfg(pinned_body_fraction=0.5, resting_body_fraction=1.0)
        grids, aug = GridCache("cpu"), Augmenter("cpu")
        for seed in range(16):
            b = scene_batch(sample_scene(MASTER, seed, cfg), grids, aug, "cpu")
            b.pairs = contact.detect(b, b.X, b.V)
            if (b.pairs.partner_body >= 0).any():
                cls.b = b
                return
        raise unittest.SkipTest("no scene with body pairs in 16 seeds")

    def test_tokens_of_a_scene(self):
        b = self.b
        p = b.pairs
        R = b.R_ref[b.cell_obj]  # the body frames: a valid frozen frame for the tokens
        t = contact.contact_tokens(b, b.X, R)
        self.assertEqual(t.shape, (p.count, 23))
        self.assertTrue(torch.isfinite(t).all())
        is_body = p.partner_body >= 0
        self.assertTrue((t[~is_body][:, NEW] == 0).all())
        self.assertTrue(torch.allclose(t[:, MASS], log_mass_ratio(b), atol=1e-6))
        self.assertTrue(torch.allclose(t[:, VEL], partner_velocity(b, R), atol=1e-6))
        self.assertTrue((t[:, MASS].abs() <= contact.MASS_RATIO_CLIP).all())
        self.assertTrue(torch.equal(t[:, 15:18].argmax(1), p.kind))


def random_features(C, O, Q, seed=0):
    """Random Features on a ring graph with Q tokens (as in test_network), with the sender block of the "pair" edge
    module (SMALL_CFG's default; the a02 module ignores it)."""
    torch.manual_seed(seed)
    cell_obj = torch.arange(C) % O
    dst = torch.arange(C).repeat_interleave(3)
    src = (dst + torch.tensor([0, 1, -1]).repeat(C)) % C
    edges = torch.stack([src, dst])
    offsets = torch.arange(0, 3 * C + 1, 3)
    token_offsets = torch.zeros(C + 1, dtype=torch.long)
    token_offsets[1:] = torch.bincount(torch.randint(0, C, (Q,)), minlength=C).cumsum(0)
    f = Features(
        node=torch.randn(C, NODE_WIDTH),
        edge_attr=torch.randn(3 * C, EDGE_WIDTH),
        cond=torch.randn(O, 7),
        tokens=torch.randn(Q, TOKEN_WIDTH),
        token_offsets=token_offsets,
        edge_sender=torch.randn(3 * C, SENDER_WIDTH),
    )
    return f, edges, offsets, cell_obj


def perturbed_net(seed=0) -> Net:
    torch.manual_seed(seed)
    net = Net.from_config(CAPPED_CFG)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return net


class TestHidden(unittest.TestCase):
    def test_hidden_is_the_embedding_before_the_heads(self):
        net = perturbed_net()
        f, edges, offsets, cell_obj = random_features(12, 2, 9)
        out = net(f, edges, offsets, cell_obj)
        self.assertEqual(out.hidden.shape, (12, SMALL_CFG.hidden_dim))
        y = net.output_norm(out.hidden)
        raw = net.correction_head(y)
        corr = raw / torch.sqrt(1.0 + (raw * raw).sum(-1, keepdim=True))
        self.assertTrue(torch.allclose(unpack(corr), out.corr))
        self.assertTrue(torch.allclose(net.step_cap.float() * torch.sigmoid(net.step_head(y)).squeeze(-1), out.step))
        self.assertTrue(out.hidden.requires_grad)

    def test_default_is_none(self):
        self.assertIsNone(NetOutput(corr=torch.zeros(1, 7, 3), step=torch.zeros(1)).hidden)


class TestAdaptStateDict(unittest.TestCase):
    def old_state(self, net: Net) -> dict:
        """The network's state as a pre-v7 checkpoint saved it: 19 token columns."""
        state = {k: v.clone() for k, v in net.state_dict().items()}
        state[TOKEN_ENCODER_WEIGHT] = state[TOKEN_ENCODER_WEIGHT][:, :OLD].clone()
        return state

    def test_pads_the_token_encoder_with_zeros(self):
        net_a = perturbed_net()
        old = self.old_state(net_a)
        net_b = Net.from_config(CAPPED_CFG)
        state, missing = adapt_state_dict(old, net_b)
        self.assertEqual(missing, [])
        self.assertEqual(state[TOKEN_ENCODER_WEIGHT].shape, (SMALL_CFG.contact_hidden_dim, 23))
        self.assertTrue(torch.equal(state[TOKEN_ENCODER_WEIGHT][:, :OLD], old[TOKEN_ENCODER_WEIGHT]))
        self.assertTrue((state[TOKEN_ENCODER_WEIGHT][:, OLD:] == 0).all())
        self.assertEqual(old[TOKEN_ENCODER_WEIGHT].shape[1], OLD)  # the input was not modified
        net_b.load_state_dict(state)  # strict
        # the outputs on the old channels are those of the saved network, whatever the new channels hold
        f, edges, offsets, cell_obj = random_features(10, 2, 7)
        out_new = net_b(f, edges, offsets, cell_obj)
        f.tokens = f.tokens.clone()
        f.tokens[:, OLD:] = 0.0
        out_zero = net_b(f, edges, offsets, cell_obj)
        self.assertTrue(torch.allclose(out_new.corr, out_zero.corr, atol=1e-6))
        self.assertTrue(torch.allclose(out_new.step, out_zero.step, atol=1e-6))
        with torch.no_grad():
            net_a.contact_encoder.token_encoder[0].weight[:, OLD:] = 0.0  # net_a's own weights on the new channels
        out_a = net_a(f, edges, offsets, cell_obj)
        self.assertTrue(torch.allclose(out_new.corr, out_a.corr, atol=1e-6))
        self.assertTrue(torch.allclose(out_new.step, out_a.step, atol=1e-6))

    def test_missing_keys_keep_the_fresh_init(self):
        net_a = perturbed_net()
        old = self.old_state(net_a)
        dropped = [*sorted(k for k in old if k.startswith("contact_encoder.ffn.")), "step_head.bias"]
        for k in dropped:
            del old[k]
        net_b = Net.from_config(CAPPED_CFG)
        with torch.no_grad():
            net_b.step_head.bias.fill_(0.25)
        fresh = {k: v.clone() for k, v in net_b.state_dict().items()}
        state, missing = adapt_state_dict(old, net_b)
        self.assertEqual(missing, sorted(dropped))
        net_b.load_state_dict(state)
        for k in dropped:
            self.assertTrue(torch.equal(net_b.state_dict()[k], fresh[k]), k)
        self.assertEqual(net_b.step_head.bias.item(), 0.25)
        self.assertTrue(torch.equal(net_b.layers[0].qkv.weight, net_a.layers[0].qkv.weight))

    def test_more_saved_channels_than_the_model_raises(self):
        net = Net.from_config(CAPPED_CFG)
        state = {k: v.clone() for k, v in net.state_dict().items()}
        state[TOKEN_ENCODER_WEIGHT] = torch.zeros(SMALL_CFG.contact_hidden_dim, 24)
        with self.assertRaises(ValueError):
            adapt_state_dict(state, net)

    def test_identity_on_a_current_checkpoint(self):
        net = perturbed_net()
        state, missing = adapt_state_dict(net.state_dict(), net)
        self.assertEqual(missing, [])
        self.assertEqual(set(state), set(net.state_dict()))
        for k, v in net.state_dict().items():
            self.assertTrue(torch.equal(state[k], v), k)

    def test_load_network_adapts(self):
        net_a = perturbed_net()
        ck = {"network_state": self.old_state(net_a), "config": CAPPED_CFG.to_dict()}
        net, _ = load_network(ck)
        w = net.contact_encoder.token_encoder[0].weight
        self.assertEqual(w.shape, (SMALL_CFG.contact_hidden_dim, 23))
        self.assertTrue(torch.equal(w[:, :OLD], ck["network_state"][TOKEN_ENCODER_WEIGHT]))
        self.assertTrue((w[:, OLD:] == 0).all())
        del ck["network_state"]["step_head.bias"]
        with self.assertWarns(UserWarning):
            net, _ = load_network(ck)
        self.assertEqual(net.step_head.bias.item(), 0.0)  # the fresh zero init of the head


if __name__ == "__main__":
    unittest.main()
