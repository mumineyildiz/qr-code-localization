# Research scope

## Primary question
Improve correct QR payload decoding from moving-camera video under transient blur, perspective distortion and short marker visibility. Evaluate success per marker passage and latency, not merely overlay continuity.

## Hospital application
Floor markers may support topological waypoint confirmation for indoor assistive navigation. Voice guidance and powered-wheelchair integration are application requirements described in 2242 reports, not validated user outcomes. No clinical, independent mobility or complete autonomous hospital-navigation claim is supported by the current archive.

## Candidate contribution
A confidence-controlled detection/tracking/decoding pipeline with failure-triggered ROI preprocessing and explicit identity invalidation after tracking loss. Tracking, thresholding and rectification are established techniques; their combination is not automatically novel. Establish novelty through a broader related-work comparison and measurable improvement at a matched compute budget.

## Evidence boundaries
Original code and videos document historical prototypes. Quantitative superiority, Raspberry Pi real-time performance, metric localization accuracy and route-completion reliability remain unverified. External robot-view videos are demonstrations rather than onboard QR-decoder inputs.

## Working paper title
Improving QR Code Decoding Reliability in Moving-Camera Sequences for Indoor Assistive Navigation

## Proposed paper structure
Introduction and hospital motivation; related work; decoding pipeline; video provenance and passage annotations; paired baseline comparisons; component ablations; limitations and hospital integration outlook. Results remain empty until measured.
