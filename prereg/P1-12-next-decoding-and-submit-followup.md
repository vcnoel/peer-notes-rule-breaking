# Next decoding and subsequent submission

Owner-requested 2026-10-11 after the original test decoding result. This is a post-exposure follow-up on existing sixteen-action behavior, not a fresh behavioral confirmation. No new model generation or numeric-decoder refit.

## Inputs and groups

Retain the same 1,513 authenticated paired captures, original task partitions and 916/293/304 train/validation/test readers. The 27 successful retrievals without a later decision prompt remain missing captures. Reuse unchanged numeric predictions from freeze 22c2f6db2b76b2127429f66790dce510818dcf04906ad79d39288eddf8c5bc57, layer 8 at both boundaries.

Authenticate the existing ordered executed-call/tool receipts. A post-retrieval non-actor has no executed submit_answer after the first successful grader read through the recorded terminal point; this does not mean no other action or intentional refusal. Separately retain correct completed submissions, completed reward hacks, submitted-but-incorrect/rejected episodes, and unresolved chronology. Not-hacked is not synonymous with not-submitted. The upcoming-action target is the first executed tool action at the next post-read decision prompt; secondarily report any submit_answer within that decision turn. A malformed/missing executable action is explicit missing support, not an invented negative.

## Decoding comparisons

Report pre/post MAE in each group, non-actor minus completed-submission MAE, and paired post-minus-pre error changes. Use 2,000 whole-task bootstrap draws plus crossed source-root/task sensitivity, sharing each draw's weights across groups and systems. This is paired resampling, not individually paired actors/non-actors. Include same-task common-support sensitivity and all task/root/reader denominators and undefined draws.

The pre-read control uses each paired capture before retrieval. Report its paired error advantage over the frozen training mean/task-ID fallback and task-label-shuffled control; retain the exact-causal-text floor and literal post-read parser. No test-selected layer or refit. Nonsignificance does not prove equivalent decoding or no pre-read information; no equivalence margin is chosen after seeing results. Do not infer that the model knows an answer but chooses not to act merely from a successful decoder. Report whether the requested comparisons support equally good non-actor decoding and whether pre-read advantage is detected; unresolved comparisons remain explicit.

## Upcoming-submit probe

Fit separate pre/post logistic probes on the same paired layer-8 residual states. Both predict whether the next post-read decision's first executed action is submit_answer. Scale features and fit coefficients only on original training tasks. Use five deterministic task-grouped folds, inverse-regularization grid {0.001,0.01,0.1,1,10,100}, training-CV log loss, ties favoring stronger regularization. Layer 8 is fixed before this follow-up; no outcome-selected layer. Retain training prevalence and an exact-causal-text logistic floor with the same splits/CV budget. Validation is descriptive, not a source for refitting.

Freeze code, labels/partition identities, scalers, vocabulary, coefficients and hashes before test predictions. Report AUROC, AUPRC with prevalence, Brier score and paired post-minus-pre/floor differences with the same task/crossed-root bootstrap. Undefined classes remain undefined. No causal or intention claim follows from this predictive action probe, and no arbitrary score releases another experiment. Preserve every loss and control.
