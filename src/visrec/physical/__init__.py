"""Physical-camera validation track (offline only).

The owner shows a deck of the project's own synthetic interface screens on a monitor,
photographs / films it with a phone, and runs one script. Ground truth comes from the deck
(field values) and from fiducial markers in a thin ring around each slide (screen quad), so
no manual labelling is needed.

Modules:
    markers   AprilTag ring geometry, slide-ID encoding, detection, marker-derived quads
    deck      kit config -> per-session decks (slides, layouts, offline HTML slideshow, checklists)
    holdout   the sealed held-out assignment (whole session + whole families)
    alignment timestamp alignment of video frames to the timed playback schedule
    ingest    session folder -> standard manifest (source "camera") with provenance
    simulate  virtual photographer: photographs the deck with the synthetic camera simulator
    stats     design effects, data-volume planning, ICC estimates, cluster-bootstrap CIs
    replay    real-time replay of prerecorded video (drop policy: skip to latest) + stability
    evaluate  per-session evaluation (oracle / detect / cropped-marker / twin / clean) + summary

Nothing here captures from a live camera or the screen, or talks to any other application.
"""
