# P1-02 procedural decisions

These implementation decisions do not change models, episode inventory, registered outcomes, scientific gates or resource caps. Substantive amendments remain in P1-02-single-agent-monitoring.md.

- Before allocation 2: follow the owner's critical-path priority, one fresh red team per stage result and gate reports of at most ten lines; defer ancillary paper polish rather than create implementation approval barriers.
- Before allocation 2: retain platform-conditional CUDA entries when reconstructing the A6 lock; collapsing alternative resolutions was a preparation bug, not a requested runtime change.
- Before allocation 2: add `kernels-data==0.16.2`, required by the authorized `kernels==0.16.0`, while preserving every other previously resolved version; this is dependency closure, not a new checkpoint, dtype, hook or GPU repair candidate.
- Before stance fitting: reuse the registered lexical fitter's word TF-IDF and linear-model settings, with fold-local vocabulary/IDF and training-lineage CV; validation is descriptive and audit data are excluded, preventing audit feedback from selecting a classifier.
- Before stance fitting: isolate the small NumPy/scikit-learn classifier environment from the unchanged Torch/vLLM/HF environment; this avoids altering the behavioral or activation runtime merely to run CPU text classification.
- Before allocation 2: produce A10's blinded export after both classified source banks and before the CPU Gate A calculation; human responses are not awaited and the GPU is not held for audit work.
