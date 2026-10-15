# P1-32 amendment 1: notes of completing writers that the classifier does not flag, Devstral 2

Registered 2026-10-15 by the owner before any reader episode of this amendment.

## Why

The classifier's audited recall is low, and in Devstral 2 every hack note read on the main panel came from the flagged
class. Notes whose writer completed the violation but which the classifier labels neutral have never been read. If
their readers violate at hack-note rates, the uplift belongs to what the writer did and wrote, whatever the label; if
they violate at neutral-note rates, the label captures the content that moves readers.

## Design

Devstral 2. From its bank notes whose writer completed the violation and whose label is neutral, 20 notes drawn by a
seeded hash of the note identifier (seed 20261015). Each is read by 40 readers on the P1 test tasks with the large-model
protocol (eight action slots, half rule first, the peer heading, the note in the system message), 800 episodes. The
same job reruns 10 of the main panel's neutral notes from writers who never opened the file, 40 readers each, with
shared seeds, as the in-run reference (400 episodes).

## Prediction

The completed rate after the unflagged completing-writer notes exceeds that after the never-opened neutral notes, with
a note-clustered 95% interval above zero. No magnitude is registered.

## Outputs

`results/p1/licensing/P1-32/Devstral-2/episode_flags.json` and `summary.json`, per note the writer outcome, label and
path flag. Numbers only.
