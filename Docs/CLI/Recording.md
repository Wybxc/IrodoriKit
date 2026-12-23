# Record a two-person dialogue

A host introduces a segment about AI. A guest replies. Record two versions of the introduction, then make a pickup and choose the final pair of clips. This walkthrough uses the [default installation](GettingStarted.md) and an empty working directory. You can complete it without a server, a repository checkout or any private recordings.

## Save the cast

Save this as `speakers.json`. It matches the [example cast](../../Examples/speakers.json). Both roles use text directions.

```json
{
  "host": {"version": "1", "voice": "落ち着いた大人の声。", "style": "自然に", "seed": 7},
  "guest": {"version": "1", "style": "楽しそうに", "seed": 11}
}
```

## Write the round

Save the following as `round.jsonl`, with one object per line. It matches the [example script](../../Examples/round.jsonl). Line 001 has candidates A and B. They share the original text but differ in phrasing and timing.

```jsonl
{"line_id":"001","take_id":"A","speaker":"host","text":"次はAIの話です。","reading":"次はエーアイの話です。","seed":41}
{"line_id":"002","take_id":"A","speaker":"guest","text":"どんな話ですか？","seconds":1.8}
{"line_id":"001","take_id":"B","speaker":"host","text":"次はAIの話です。","reading":"次は、エーアイの話です。","style":"少し早口で","seconds":2.1,"seed":43}
```

## Record and listen

Run these blocks in the same terminal. This saves a compact summary to `first.json`. macOS `plutil` extracts the job ID and output directory from that JSON.

```sh
irodori run --speakers speakers.json --input round.jsonl --output recordings \
  --request-id opening-01 --analyze true --format json > first.json
JOB="$(plutil -extract job_id raw -o - first.json)"
ROUND="$(plutil -extract directory raw -o - first.json)"
plutil -p first.json
```

Expect `state` to be `completed` and `ready` to be 3. Open `"$ROUND/manifest.json"` for the list of takes. Listen to the host's A and B recordings by opening `0000.wav` and `0002.wav` in that directory. The guest's reply is `0001.wav`. Use the paths in the manifest when automating edits.

To see completions live, omit `--format json` and the output redirection. If you lose the first response, the unchanged command with the same request ID retrieves the same job. Even with missing weights, `submit` can return the original receipt. A follow command can still report `blocked`. Use a new key for a new recording. See [replay rules](../Reference/RecordingJobs.md#submit-once-and-reconnect).

## Record a pickup

Keep the guest's reply. Ask the host to pause after “次は” and use a new take C for line 001. The original round stays available.

```sh
printf '%s\n' '{"line_id":"001","take_id":"C","speaker":"host","text":"次はAIの話です。","reading":"次は、エーアイの話です。","style":"ゆっくりと。","seed":44}' |
  irodori run --input - --speakers speakers.json --output recordings \
    --parent-job-id "$JOB" --request-id opening-pickup-01 --format json > pickup.json
PICKUP="$(plutil -extract job_id raw -o - pickup.json)"
```

## Choose the final clips

Select the pickup for the opening and the original guest for the reply. The shell substitutes the two job IDs below. Keep the order you want in the edit.

```sh
cat > picks.json <<JSON
[
  {"job_id":"$PICKUP","line_id":"001","take_id":"C"},
  {"job_id":"$JOB","line_id":"002","take_id":"A"}
]
JSON
irodori picks --input picks.json --output recordings > selected.json
plutil -p selected.json
```

Give your editor the two WAV paths in `selected.json`. Each selection includes a metadata path and exact timing. All three host takes are still available. To try B, change just the first pick to the original job ID and take B.

## Continue an interrupted recording

Use these commands only if a local recording stopped early. Use its job ID, output root and original model and cast settings. If you lost `JOB`, find the round directory under `recordings/jobs/`.

```sh
irodori status --job-id "$JOB" --output recordings
irodori resume --job-id "$JOB" --speakers speakers.json --output recordings
```

If the round finished with failed entries, fix the dependency and use a **technical retry** instead. Substitute the failed job's ID for `JOB`. Successful takes remain in the original round.

```sh
irodori run --retry-of "$JOB" --speakers speakers.json --output recordings \
  --request-id opening-retry-01
```

For a changed script, use a pickup as above. For a live shared queue, [connect to the service](../MCP/SharedService.md) that owns the output directory.

[Job states and recovery](../Reference/RecordingJobs.md) · [Speaker defaults](../Reference/Voices.md#speaker-defaults) · [Command reference](Reference.md)
