# Historical source review

`src/legacy/qr_kod_asil_okuma.py` is the original uploaded main script. Its filename has been normalized; file bytes are unchanged. `Aiphile.py` is the original helper, retaining its author header.

Known issues in the main script:
- Lines 59–60: camera-read success is not checked before color conversion.
- Lines 60, 92 and 105: previous gray image is overwritten with the current frame, so optical flow receives the same frame pair.
- Lines 92–95: optical-flow status/error/None outputs are not validated; tracking loss and stale identity are not handled.
- Line 47: return inside decoder loop yields only the first decoded object and makes later timing code ineffective.
- Line 79: assumes exactly four polygon points.
- Lines 135–149: first four Harris responses sorted by coordinate sum are not QR corners; row/column ordering is inconsistent with x/y geometry.
- Line 145: accesses four corners even after reporting fewer than four.
- Adaptive threshold and perspective-warp results are calculated but not used for subsequent QR decoding.
- Repeated decode calls include annotated rather than only clean frames.
- Image-saving directories and write success are not checked.

The stored timing measures mixed loop operations, not isolated decoder runtime. Cached tracking is not successful re-decoding. Syntax parsing succeeds; hardware execution and dependency compatibility have not been validated in this update. Do not use legacy output as benchmark ground truth.
