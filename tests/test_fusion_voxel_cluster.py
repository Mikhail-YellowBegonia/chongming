"""Unit tests for the three-step VoxelClusterAssociationModule."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from chongming.bus.center_process import default_online_clock_mapping
from chongming.composition.center import declare_center, reference_policy
from chongming.contracts import model as m
from chongming.modules.fusion_voxel_cluster import VoxelClusterAssociationModule
from chongming.reference import create_voxel_cluster_algorithm
from tests.test_fusion_geometry import CleanFusionTests


class VoxelClusterAssociationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = CleanFusionTests()
        self.fixture.setUp()
        self.search = m.VoxelSearchSpec(
            world_frame_id=self.fixture.search.world_frame_id,
            min_enu_m=(-5.0, -5.0, 0.0),
            max_enu_m=(5.0, 5.0, 5.0),
            step_enu_m=(0.5, 0.5, 0.5),
            forward_range_m=None,
        )
        self.policy = reference_policy(
            search=self.search,
            clock_domain_id=self.fixture.template.event.capture_time.clock_domain_id,
            window_width_ns=40_000_000,
        )
        self.voxels = replace(self.fixture.voxels, policy=self.policy.candidates)
        self.associator = VoxelClusterAssociationModule(
            policy=self.policy.association,
            motion_policy=self.policy.geometry,
            weights=self.fixture.weights,
        )
        self.geometry = replace(self.fixture.geometry, policy=self.policy.geometry)

    def test_single_station_split_blob_selects_best_four_station_group(self) -> None:
        target: m.Vec3 = (0.3, 0.6, 1.4)
        rays = (
            self.fixture.ray("s1", (-3.0, -3.0, 2.0), target=target, sequence=1),
            self.fixture.ray("s2", (3.0, -3.0, 2.0), target=target, sequence=1),
            # Split blob from s2 slightly offset by 12 cm from the true target.
            self.fixture.ray("s2", (3.0, -3.0, 2.0), target=(0.42, 0.6, 1.4), sequence=2),
            self.fixture.ray("s3", (3.0, 3.0, 2.0), target=target, sequence=1),
            self.fixture.ray("s4", (-3.0, 3.0, 2.0), target=target, sequence=1),
        )
        window = self.fixture.window(rays)
        candidates = self.voxels.propose(window, ())
        assoc = self.associator.associate(window, candidates, ())
        self.assertEqual(len(assoc.selected_groups), 1)
        self.assertEqual(len(assoc.selected_groups[0].supporting_station_ids), 4)
        s2_ids = [
            eid for eid in assoc.selected_groups[0].supporting_ray_event_ids if eid[0] == "s2"
        ]
        self.assertEqual(len(s2_ids), 1)
        self.assertEqual(s2_ids[0][2], 1)

        refined = self.geometry.refine(window, assoc, ())
        self.assertEqual(len(refined.results), 1)
        pos = refined.results[0].measurement.position_enu_m
        assert pos is not None
        self.assertLess(float(np.linalg.norm(np.asarray(pos) - np.asarray(target))), 1e-3)

    def test_two_separated_targets_produce_two_disjoint_measurements(self) -> None:
        t1: m.Vec3 = (-1.8, -1.2, 1.5)
        t2: m.Vec3 = (1.7, 1.4, 2.3)
        origins: list[m.Vec3] = [
            (-4.0, -4.0, 2.5),
            (4.0, -4.0, 2.5),
            (4.0, 4.0, 2.5),
            (-4.0, 4.0, 2.5),
        ]
        rays = tuple(
            self.fixture.ray(f"s{i}", origins[i - 1], target=target, sequence=seq)
            for i in range(1, 5)
            for seq, target in ((1, t1), (2, t2))
        )
        window = self.fixture.window(rays)
        candidates = self.voxels.propose(window, ())
        assoc = self.associator.associate(window, candidates, ())
        self.assertEqual(len(assoc.selected_groups), 2)
        refined = self.geometry.refine(window, assoc, ())
        positions = [
            np.asarray(r.measurement.position_enu_m)
            for r in refined.results
            if r.measurement.position_enu_m is not None
        ]
        self.assertEqual(len(positions), 2)
        for target in (t1, t2):
            best = min(float(np.linalg.norm(p - np.asarray(target))) for p in positions)
            self.assertLess(best, 1e-3)

    def test_post_merge_suppresses_grid_boundary_split_duplicates(self) -> None:
        p1: m.Vec3 = (-0.05, 0.25, 1.25)
        p2: m.Vec3 = (0.05, 0.25, 1.25)
        rays = (
            self.fixture.ray("s1", (-3.0, -3.0, 2.0), target=p1, sequence=1),
            self.fixture.ray("s2", (3.0, -3.0, 2.0), target=p1, sequence=1),
            self.fixture.ray("s3", (3.0, 3.0, 2.0), target=p2, sequence=1),
            self.fixture.ray("s4", (-3.0, 3.0, 2.0), target=p2, sequence=1),
        )
        window = self.fixture.window(rays)
        candidates = self.voxels.propose(window, ())

        merged = replace(self.associator, merge_distance_m=0.35).associate(window, candidates, ())
        unmerged = replace(self.associator, merge_distance_m=0.0).associate(window, candidates, ())
        self.assertEqual(len(merged.selected_groups), 1)
        self.assertGreaterEqual(len(unmerged.selected_groups), 1)

    def test_factory_and_mutually_exclusive_modes(self) -> None:
        algo = create_voxel_cluster_algorithm()
        self.assertTrue(algo.voxel_cluster)
        self.assertFalse(algo.postintersection)
        clock_mapping = default_online_clock_mapping(self.policy)
        assembly, _ = declare_center(
            center_session_id=m.SessionId("c"),
            policy=self.policy,
            clock_mapping=clock_mapping,
            voxel_cluster=True,
        )
        self.assertIsInstance(assembly.association, VoxelClusterAssociationModule)
        with self.assertRaises(ValueError):
            declare_center(
                center_session_id=m.SessionId("c"),
                policy=self.policy,
                clock_mapping=clock_mapping,
                postintersection=True,
                voxel_cluster=True,
            )


if __name__ == "__main__":
    unittest.main()
