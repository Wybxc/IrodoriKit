# How recording jobs survive interruption

[InferenceService](../../Sources/IrodoriJobs/Service.swift) serializes state changes. [JobStore and Journal](../../Sources/IrodoriJobs/JobStore.swift) publish files that other processes can read. The [recording reference](../Reference/RecordingJobs.md) defines the public states, cursors and files.

## Establish one writer

Opening a store takes a nonblocking exclusive advisory lock on `jobs/.writer`. The service retains the file handle while it owns the store. Offline readers need no writer lock. They can read a state snapshot and the complete journal records. An offline status query recounts events when the stored state is unfinished.

At open, the store reads headers from UUID directories with a `state.json` and rebuilds its request-ID index. It can inspect accepted jobs without loading the synthesis model. Only the active job has a mutable journal.

## Publish a plan before acknowledging it

1. [Plan resolution](../../Sources/IrodoriJobs/Plan.swift) decodes the lines and applies the configured speakers. [JobPlan](../../Sources/IrodoriJobs/Job.swift) captures the sources, effective requests or item errors, settings, lineage and asset identities. Duplicate line and take pairs are rejected for the whole plan.
2. For a `request_id` already in the index, compare the digest of the sorted-key plan encoding with the saved key. Return the existing summary on a match. Reject a conflict. This lookup happens before the queue capacity check.
3. For a new job, create its directory and `metrics/`, atomically write `plan.json` and create an empty `results.jsonl`. Publish the queued header in `state.json` last. A crash before that last step leaves an unpublished directory that the store skips.
4. Enqueue the ID and its resolved model configuration. The worker sets the state to `running` and renders pending indices. The service can answer queries while waiting for inference or long polls.

## Restore the recorded model

[ServiceModels](../../Sources/IrodoriJobs/ServiceModels.swift) resolves a named target, a stored path with its revision, or a unique legacy match. Each candidate must pass the existing binding and revision checks. A changed default cannot retarget a pending job. A missing binding leaves the job blocked. A retry uses the same resolution and fails before submission if the binding is unavailable.

Path registration derives a stable ID from the standardized path and a caller-supplied revision label. Only the local plan stores the path. A receipt, status page or final manifest identifies the model and revision. When an older receipt lacks its revision, the reader can recover the label from its plan on demand.

New plans save a `checkpoint_stamp` when the checkpoint is available. It captures device, inode, byte length and modification time including nanoseconds. Dispatch and recovery compare the saved stamp with the current file. A mismatch leaves the job blocked and its journal intact. Retrying or reusing a resident model also checks the binding. This catches ordinary replacements without a full weight digest. Keep files unchanged while in use and give replacements a new path or revision.

## Commit one result

For an input at position 2, a successful commit has this order.

```text
0002.wav          atomic write
metrics/0002.json atomic write
results.jsonl     append one ready event ending in a newline
live status       update counts and wake readers
```

A complete event is the commit point. A WAV left by an interrupted write sequence may be regenerated if no corresponding event exists. A recorded failure also commits its index. This distinction keeps ordinary resume separate from a deliberate retry.

The journal assigns `seq` from the number of previous events. The `index` comes from the original plan, even when `order` groups adapter changes. Status uses a slice of the completion log. Finalization sorts a copy by input index, writes `manifest.json` and then saves the final header. Readers following a cursor must stay on the completion log.

## Recover after process loss

When a writer reopens an unfinished journal, it decodes all newline-terminated records, discards any incomplete trailing bytes and rebuilds its counters and set of committed indices. Offline readers ignore the same tail without changing the file. A malformed complete record produces an error. File-level atomic replacements and log replay address process interruption. There is no transaction or power-loss guarantee spanning all files.

| Situation | Writer action |
|---|---|
| Matching pending job | Restore the original plan. Render only indices absent from the journal. Default recovery visits pending jobs in creation order. |
| Requested-only recovery | An explicit status lookup can reactivate the requested pending job while the worker is idle. |
| Configuration mismatch | Report `blocked` in the current service without overwriting the saved plan. |
| Graceful shutdown during work | Stop the worker cooperatively and return unfinished work to `queued`. |
| Explicit cancellation | Save `cancelling` before stopping work. Append cancellation events for uncommitted indices, even when finishing a cancellation interrupted by restart. |
| Take error | Append a failed event and continue. The round can end in `completed_with_errors`. |
| Model load or storage failure | Fail the job and preserve committed clips. The live service records a storage failure even if the final header cannot be saved. |

A retry creates a new plan under the original settings, excluding previously ready or cancelled indices. It can include work that never received an event after a job-level failure. A pickup refers to the parent and resolves its own new lines.

## Evolve the format

[JobFormat.swift](../../Sources/IrodoriJobs/JobFormat.swift) checks the schema version and identities of assets used by the plan. Runtime and model component revisions are labels. Recorded voice file digests must still match. A dependency that was missing at submission can be restored without changing a previously recorded digest.

Unversioned headers require the original request-key encoding. Earlier schema 1 plans can lack a checkpoint stamp or a model ID. Replay checks the earlier plan encoding for those requests. A writer must be able to read earlier events in a resumed job. Unknown versions fail decoding. When changing the format, exercise replay, partial writes and cancellation with the [job tests](../../Tests/IrodoriJobsTests).

[Public recovery rules](../Reference/RecordingJobs.md#versioning-and-recovery) · [Scheduling](Scheduling.md) · [Architecture](Architecture.md)
