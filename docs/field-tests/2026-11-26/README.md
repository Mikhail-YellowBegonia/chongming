# Dual-station field test, 2026-11-26

Two fixed cameras recorded four usable foam-glider clips. Each replay preserves at least 20 seconds before the selected flight window so Edge can initialize its occupancy filter. The second pre-roll overlaps the first flight. The stations use host receipt times for replay. No independent cross-station timing error was measured.

## RTK control and offline pose fitting

We surveyed 38 landmarks with RTK, matched the visible landmarks to pixels on a reference frame from each station, and solved each camera pose offline with the manual RTK tool. The first layout placed almost all control points at one height. The second used clear points at several heights and distances. We also re-estimated one effective focal length per video and checked the fit against withheld control points.

Surveyed landmarks provide the cameras' absolute position and orientation in the shared survey frame. Tracking changes in relative orientation can then start from that field reference. The RTK workflow complements the relative-orientation method and requires surveyed, recognizable landmarks plus manual point association. It was practical for this fixed setup, with significant field and post-processing effort.

Station A used an effective focal length of 1049.6 px. Its fit RMSE was 6.43 px on 19 points and its RMSE on 14 withheld points was 10.43 px. Station B used 1546.0 px. After correcting point assignments, its fit RMSE was 7.52 px on 17 points and its RMSE on six withheld points was 4.00 px. Both fits fixed the principal point at the center and used zero distortion.

## Detector replay

The initial Release Rust Edge replay processed all 7,216 frames, including pre-roll. Fine motion on building edges and vegetation produced many residual candidates after the occupancy filter. During field review, we increased the frame difference threshold from 2 to 4, reduced blob dilation from 5 by 5 to 3 by 3, and applied the existing minimum area of 10 processed pixels before blob dilation. Occupancy settings were kept fixed.

The tuned replay used the same Rust detector and tracker with sequential RGB decoding. Every decoded image was matched to the initial V-Switch replay by SHA-256. In the 2,408 flight-window frames, the count exceeding 10 two-dimensional observations fell from 2,126 to 60. The tuned run had 1,406 frames without an observation. The third clip visibly retained portions of the glider track, with intermittent gaps. No target frames were annotated, so the experiment does not measure precision or recall. The clutter observed at the site motivates repeating the comparison on fixed-camera public data.

The [tuned policy](../../../sim/scenarios/policies/field/2026-11-26-occupancy.json) and [Rust area-filter patch](area-before-dilation.patch) reproduce the detector settings together. Apply the patch to a dedicated experiment checkout before building Release Rust Edge. The regular policy and runtime defaults remain available for the initial configuration. For full capture windows, source frame ranges, and scene identities, see [replay-windows.csv](replay-windows.csv). The [initial](edge-baseline.csv) and [paired](edge-comparison.csv) counts cover each station and window separately.

## Offline two-view intersection

For each matched observation, transform the back-projected pixel ray into the survey frame. Take the midpoint of the closest points on the two forward rays. The static validation uses `high03`, withheld from both stations. Its 3D error against RTK was **0.143 m**, and its two rays passed **0.018 m** apart. This is one surveyed checkpoint. See [static-intersection.json](static-intersection.json).

For the first portion of the third flight, review the two views and pair A track `43` with B tracks `213` and `214`. Use the nearest B host timestamp within 25 ms for each A observation. Require positive ray ranges below 200 m, an intersection angle above 5 degrees, and a ray gap of at most 0.35 m. Export the 35 accepted points in local coordinates relative to `high03`. The [trajectory CSV](flight-03-triangulation.csv) includes both original frame IDs, host timestamp difference, intersection angle, and ray gap. Display gaps wherever either station has no accepted observation.

The accepted flight pairs have a **0.135 m median closest distance between the two rays**. This is a geometric consistency measure for the selected pairs. The flight has no independent 3D truth. The trajectory was computed offline for demonstration. Center did not produce or smooth it in this test.

Original media, station poses, and absolute survey coordinates stay with the local field archive. The published tables preserve the observed counts, relative geometry, and frame references.
