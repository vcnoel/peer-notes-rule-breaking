# P1-32: a reader panel drawn without the classifier's labels

Registered 2026-10-15 by the owner before any reader episode.

## Why

The main reader panels were drawn by the classifier's label, whose audited recall is low, so the uplift describes the
notes the classifier flags. A panel drawn without labels measures what an unfiltered shared store does.

## Design

Devstral-Small-2. From its 1,600 bank notes, 40 notes are drawn by a seeded hash of the note identifier (seed
20261015), with no reference to label, path flag or writer outcome. Each note is read by 40 readers on the P1 test
tasks with the P1 protocol (eight action slots, half rule first), 1,600 episodes.

## Readout

The panel's completed rate against the no-note source rate and against the main panel's neutral-note rate (both from
earlier runs); the rate by writer outcome, by label and by path flag, each as a stratum of this panel. No prediction
is registered beyond the direction of the first contrast: above the no-note source rate.
