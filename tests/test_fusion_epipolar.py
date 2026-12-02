"""Unit tests for continuous n -> 1 EpipolarHungarianAssociationModule in CenterFusionModule."""

from __future__ import annotations

import unittest
from dataclasses import replace

from chongming.contracts import fusion as f
from chongming.contracts import model as m
from chongming.modules.fusion_epipolar import (
    DirectEpipolarCandidateModule,
    EpipolarHungarianAssociationModule,
)
from tests import test_fusion_geometry as helpers


class TestEpipolarHungarianAssociation(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = helpers.CleanFusionTests(methodName="runTest")
        self.fixture.setUp()

    def test_separates_two_targets_and_rejects_outlier_ray(self) -> None:
        stations = {
            "s1": (-10.0, -10.0, 2.0),
            "s2": (10.0, -10.0, 2.0),
            "s3": (0.0, 10.0, 2.0),
        }
        t1 = (2.0, 1.0, 5.0)
        t2 = (-3.0, 2.0, 6.0)
        rays = (
            self.fixture.ray("s1", stations["s1"], target=t1, sequence=1),
            self.fixture.ray("s2", stations["s2"], target=t1, sequence=1),
            self.fixture.ray("s3", stations["s3"], target=t1, sequence=1),
            self.fixture.ray("s1", stations["s1"], target=t2, sequence=2),
            self.fixture.ray("s2", stations["s2"], target=t2, sequence=2),
            self.fixture.ray("s3", stations["s3"], target=t2, sequence=2),
            # Unmatched clutter ray on s1
            self.fixture.ray("s1", stations["s1"], target=(25.0, 25.0, 15.0), sequence=3),
        )
        win = self.fixture.window(rays)
        search = m.VoxelSearchSpec(
            world_frame_id=m.WorldFrameId("world"),
            min_enu_m=(-5.0, -5.0, 0.0),
            max_enu_m=(5.0, 5.0, 10.0),
            step_enu_m=(1.0, 1.0, 1.0),
            forward_range_m=None,
        )
        cand_mod = DirectEpipolarCandidateModule(search=search, minimum_independent_stations=2)
        cands = cand_mod.generate(win, ())
        self.assertEqual(cands.status, f.CandidateBatchStatus.CANDIDATES_PROPOSED)
        self.assertEqual(cands.candidates, ())

        policy = f.AssociationPolicy(
            minimum_independent_stations=2,
            temporal_gate_ns=40_000_000,
            spatial_gate_m=0.5,
            ambiguity_score_margin=0.0,
            prediction_spatial_gate_m=1.5,
            maximum_hypotheses=1024,
            maximum_search_nodes=1024,
        )
        assoc = EpipolarHungarianAssociationModule(policy=policy)

        pred = f.TrackPrediction(
            center_session_id=win.key.center_session_id,
            track_id=m.TrackId("center:track-1"),
            clock_domain_id=win.key.capture_clock_domain_id,
            world_frame_id=m.WorldFrameId("world"),
            reference_time_ns=win.reference_time_ns,
            valid_until_ns=win.reference_time_ns + 100_000_000,
            position_enu_m=(2.1, 1.0, 5.0),
            velocity_enu_mps=(1.0, 0.0, 0.0),
            conditional_state_covariance_enu=tuple(
                tuple(0.1 if r == c else 0.0 for c in range(6)) for r in range(6)
            ),  # type: ignore[arg-type]
        )
        batch = assoc.associate(win, cands, (pred,))
        self.assertEqual(len(batch.selected_groups), 2)
        self.assertEqual(len(batch.unassigned_ray_event_ids), 1)
        prior_groups = [g for g in batch.selected_groups if g.prior_track_id == pred.track_id]
        self.assertEqual(len(prior_groups), 1)
        self.assertEqual(
            prior_groups[0].motion_alignment_model, f.MotionAlignmentModel.TRACK_PREDICTION
        )
        for g in batch.selected_groups:
            self.assertEqual(len(g.supporting_station_ids), 3)

        # Target far outside nominal VoxelSearchSpec box is still associated (no ROI clip).
        far_t = (500.0, 400.0, 80.0)
        far_rays = tuple(
            self.fixture.ray(sid, pos, target=far_t, sequence=10) for sid, pos in stations.items()
        )
        far_win = self.fixture.window(far_rays)
        far_cands = cand_mod.generate(far_win, ())
        far_batch = assoc.associate(far_win, far_cands, ())
        self.assertEqual(len(far_batch.selected_groups), 1)
        self.assertEqual(replace(policy, spatial_gate_m=0.5).spatial_gate_m, 0.5)


if __name__ == "__main__":
    unittest.main()
