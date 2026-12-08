"""Verify axial slice support and zero-gate initialization in the deployed model."""
import unittest

import torch

from band.model import BAND2D
from band.model3d import BAND, initialize_from_2d
from band.train3d import predict_core


class TestAxialSupport(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        opts = dict(num_feat=8, num_group=1, num_block=1)
        self.spatial = BAND2D(**opts)
        self.model = BAND(**opts)
        initialize_from_2d(self.model, self.spatial.state_dict())
        self.volume = torch.rand(1, 1, 5, 16, 16)

    @torch.no_grad()
    def test_zero_gates_reproduce_spatial_center(self):
        expected = self.spatial(self.volume[:, :, 2])
        torch.testing.assert_close(self.model(self.volume[:, :, 1:4]), expected)

    def test_active_gates_use_only_the_center_and_its_two_neighbors(self):
        with torch.no_grad():
            self.model.z_input.gate.fill_(0.5)
            self.model.z_body.gate.fill_(0.5)
        x = self.volume.requires_grad_()
        center = predict_core(self.model, x)[:, :, 1]
        center.sum().backward()
        sensitivity = x.grad.abs().sum(dim=(0, 1, 3, 4))
        self.assertEqual(sensitivity.gt(0).tolist(), [False, True, True, True, False])
        torch.testing.assert_close(center, self.model(x[:, :, 1:4]))
