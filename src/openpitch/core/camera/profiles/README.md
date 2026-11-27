# Shipped camera profiles

Camera profiles that OpenPitch finds by the recording's camera model and mode
([docs/decisions/0022](../../../../../docs/decisions/0022-shared-camera-profiles.md)).

Only shared profiles go here, written by `openpitch camera share`. They carry no serial
number, no board clip and no date. Each one must have:
- an RMS under 1 px;
- at least 36 of the 48 coverage cells covered;
- a note if it was made with stabilization on.

`tests/test_camera_share.py` checks every file here. How to record a board clip that
meets this is in docs/guide/camera.md.
