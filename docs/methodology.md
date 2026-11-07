# Methodology and implementation status

## Historical implementation
The archived main script uses OpenCV camera capture, Pyzbar payload decoding, Lucas–Kanade optical flow and exploratory Harris/threshold/perspective operations. AiPhile provides drawing helpers. See `code_review.md` for defects that prevent interpreting it as a reliable complete pipeline.

## Proposed method — not yet implemented
1. Detect candidate QR regions on clean camera frames.
2. Attempt direct payload decoding.
3. Track candidate corners between consecutive frames with forward/backward and geometric consistency checks.
4. On failure, attempt ROI rectification and a bounded set of preprocessing variants.
5. Validate decoded content against independent ground truth during evaluation.
6. Invalidate tracked identity after loss, inconsistent geometry or ambiguous reassociation.
7. Log actual decode events separately from track predictions and cached payloads.

## Application interface
A verified QR identifier may confirm a topological hospital waypoint. Route planning, motor control, obstacle avoidance, voice interaction and wheelchair validation are outside the decoding benchmark. Legacy script has no complete implementation of these interfaces.
