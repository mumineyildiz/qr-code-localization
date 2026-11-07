# Historical recordings

`raw/2242/` contains seven original MP4 files selected from the uploaded 2242 archive. `manifests/2242_assets.json` maps normalized paths to source archive paths, byte sizes and SHA-256 hashes.

- `qr_floor_video10.mp4`, `qr_floor_video11.mp4`: candidate floor-camera sequences.
- `qr_reader_single.mp4`, `qr_reader_multiple.mp4`: desktop QR reader demonstrations; evaluate separately from raw camera footage.
- `robot_demo_01.mp4` through `robot_demo_03.mp4`: external views of the mobile prototype; contextual evidence, not onboard decoder input.

These classifications come from sampled frames, not a completed frame-level annotation. Identify overlapping trials and exact payloads before benchmarking. Do not assume that video frame rate equals hardware camera acquisition rate or permits recovery of robot speed.
