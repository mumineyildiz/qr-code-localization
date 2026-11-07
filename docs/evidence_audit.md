# Evidence audit

## Timing discrepancies
QR-HYS report page 8: Figure 14 visibly contains 0.018 s while prose says 0.18 s. Figure 15 contains 1.267 s. The reported total 1.28 s is approximately consistent with 0.018 + 1.267 = 1.285 s, not 0.18 + 1.26. Figure captions and prose disagree about which operation is generation versus decoding. Profiling scope and repetition count are not established. Do not use these as mean decoder latency.

The report's 2.5 m/s reading claim lacks an independently verified speed protocol, trial count and success fraction in the inspected materials. Treat it as a historical reported claim, not a validated result.

## Video evidence
Seven selected mp4 files preserve original bytes. A byte hash identifies exact copies only; transcoded copies and overlapping trials still require manual grouping. Multiple containers of video11 were excluded as apparent duplicate presentations, without asserting equal byte hashes.

Floor-camera videos can support offline decoder analysis if visible marker identities and passage bounds can be annotated. Desktop recordings have a different image-generation process and must be analysed separately. External robot views demonstrate a prototype but cannot substitute for onboard frames.

No user trial, clinical benefit, full-size wheelchair route reliability, or localization ground-truth error is established.
