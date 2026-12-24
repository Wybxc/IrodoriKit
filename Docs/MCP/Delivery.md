# Direct speech and vocal sounds

For neutral speech, start with the script. For dialogue or a wordless reaction, follow the guide for the target checkpoint. With a [multi-model server](Reference.md#inventory-fields), read `assets.profile.family` and `delivery` from `irodori_info` with a `model_id` or from `irodori_register_model`. Use the same `model_id` when rendering. A model revision label or the server's own version cannot tell you which cues to write.

## Irodori-TTS v4

On main, follow this section for `delivery.profile` equal to `irodori-v4`, including v4.1 Small RF, MF, PDD4 and PDD2. For neutral narration start with plain text. Use one Japanese `caption` for an overall voice or performance. With a reference recording, describe delivery without contradicting the speaker. Omit `voice` and `style`, including in speaker defaults.

For a local reaction or change of delivery, insert an emoji at the intended position. When supplying `reading`, include the entire spoken line and its emoji there. Avoid v5 tags. For example, pass these arguments to `irodori_speak` after substituting your registered model ID.

```json
{"model_id":"v41","text":"ここだけの話だよ。","reading":"👂ここだけの話だよ。","caption":"落ち着いた低めの声。","seed":42}
```

For a wordless pickup, keep a script label in `text` and put only the cue in `reading`. Try a few seeds, listen for stray syllables and adjust the length if needed. An emoji requests a performance and does not guarantee an isolated sound or exact silence.

```json
{"model_id":"v41","text":"ため息","reading":"😮‍💨","seconds":1.5,"seed":7}
```

| Intent | Cues from the [upstream v4 palette](https://github.com/Aratako/Irodori-TTS/blob/v4/irodori_tts/gradio_emoji_palette.py) |
|---|---|
| Pace and space | ⏸️ pause · ⏩ rush · 🐢 slow · 📖 narration |
| Voice and distance | 👂 whisper · 📞 phone · 📢 echo · 🤐 muffled · 🫶 gentle |
| Breathing | 😮‍💨 sigh · 🌬️ breathless · 😮 gasp · 🥱 yawn · 🥵 groan |
| Mouth and nose | 🥤 swallow · 🤧 cough or sniffle · 👃 sniff · 👅 mouth sounds · 💋 lip smack · 😒 tongue click |
| Reactions | 🤭 giggle · 😱 scream · 😲 surprise · 😭 crying · 👌 acknowledgement · 🎵 humming |
| Mood | 😏 teasing · 🥺 trembling · 😪 sleepy · 😴 sleep talk · 😰 flustered · 😆 joy · 😠 anger · 😖 pain · 😟 worry |
| Attitude | 🫣 shy · 🙄 exasperated · 😊 cheerful · 😎 confident · 🙏 pleading · 🥴 tipsy · 😌 relieved · 🤔 questioning · 💪 strong · 💥 emphatic |

## Irodori-TTS v5

Use this guide for **Irodori-TTS v5 Small**. Each JSON block contains the arguments for the named MCP tool. You can use the same line in `irodori_speak`, in `irodori_batch.items` or in a recording submitted with `irodori_submit`.

Check `assets.profile.capabilities.voice` before using a voice description from an example or speaker preset. For MeanFlow, leave out `voice`. Use a reference or adapter for identity and keep `style` for delivery. Audition cues again after a model switch.

### Direct a spoken line

#### When should I add direction?

Use the script and the scene to decide. The same words can mean delight, disbelief or hesitation. Give the model the part of the performance that would be hard to infer from the words alone.

| Situation | First move |
|---|---|
| A pronunciation check, a factual announcement or a neutral read | Start with the plain line. Keep any pronunciation corrections in `reading`. |
| The user specifies a mood, or the scene clearly calls for a reaction | Start the spoken line with one delivery cue. Add `style` if the mood or rhythm should carry across the line. |
| The speaker changes attitude mid-line | Put a new cue at the turn. Leave the earlier words alone. |
| One word needs emphasis or only the ending sounds rushed | Wrap just the affected words in a paired tag. |
| A breath, pause or laugh belongs at a specific moment | Put an event at that point. For a separate clip, see [non-speech vocal sounds](#generate-non-speech-vocal-sounds). |
| The direction is ambiguous and would change the meaning | Keep a neutral take or offer two clearly labeled alternatives. |

For example, the user asks for someone who has just caught their breath to reassure a friend. Try `irodori_speak`.

```json
{
  "text": "間に合った。もう大丈夫だよ。",
  "reading": "[soft inhalation][relieved]間に合った。[brief pause]<soft>もう大丈夫だよ。</soft>",
  "style": "ほっとした様子で話し始め、最後は相手を安心させるように優しく言う。",
  "seed": 53
}
```

Keep the script in `text`. A supplied `reading` replaces **the entire spoken line**. Include every word, any pronunciation corrections and all inline cues there. If you omit `reading`, put cues directly in `text`. Here the first cue requests a breath, the second sets the mood, and only the reassurance should sound softer.

#### Which controls can I use?

**Whole line.** Write the `style` caption in Japanese or English. Describe something audible, such as a quick start, a hesitation or a falling pitch at the end. One sentence is usually enough. The server adds the caption prefix. Keep `speaker`, `adapter` and the chosen reference or voice description stable when directing the same character. A line’s `style` overrides the [speaker’s default style](../Reference/Voices.md#speaker-defaults).

**Local delivery.** Write short lowercase English descriptions in ASCII square brackets immediately before the words they affect. These are suggestions drawn from an open vocabulary. Combine related qualities with a comma.

| Intent | Try this spoken form |
|---|---|
| Reassure someone | `[gentle, reassuring]ここで待ってるからね。` |
| Hesitate, then decide | `[shy, hesitant]あのね、[determined]やっぱり行くよ。` |
| Ask with delight | `[pleased, surprised]私も行っていいの？` |
| Interrupt in a hurry | `[urgent, flustered]ちょっと待って！` |
| Tease someone | `[dry, teasing]ずいぶん早いね。` |
| Give measured narration | `[calm, measured narration]やがて夜が明けました。` |

**An event.** Place the sound where it should occur. In `[sharp inhale][surprised]本当に？`, the first cue asks for a sound, and the second describes how to say the question. See [non-speech vocal sounds](#generate-non-speech-vocal-sounds) for the difference between laughing and speaking with a smile.

**A specific span.** v5 Small has seven named pairs. Close the tag where the effect should end. The square brackets can go inside a pair. [Upstream v5 controls](https://github.com/Aratako/Irodori-TTS/blob/main/docs/inference.md#tags)

| Intent | Spoken form |
|---|---|
| Lower the voice while keeping it voiced | `<soft>もう寝たかな。</soft>` |
| Ask for a breathy whisper | `<whisper>もう寝たかな。</whisper>` |
| Give the ending more room | `では、<slow>また明日。</slow>` |
| Rush the reply | `<fast>待って、今行く！</fast>` |
| Highlight a word or short phrase | `<emphasis>私が</emphasis>行きます。` |
| Try a stronger accent on one word | `今度は<stress>絶対</stress>に行く。` |
| Project the voice | `<forceful>こっちだよ！</forceful>` |

For ordinary emphasis, try `<emphasis>` first. `<stress>` is less reliable. For a secret, try `<whisper>[hushed, breathy]ここだけの話だよ。</whisper>`. Listen for audible breath. A quiet take can still sound fully voiced.

#### Compare two performances

Use `irodori_submit` for saved takes. Ask for delight in A and hesitation in B. For a recurring character, include the same registered `speaker` in both items. Use a new request ID for each new recording round.

```json
{
  "request_id": "invitation-round-01",
  "items": [
    {
      "line_id": "invitation",
      "take_id": "A",
      "text": "私も一緒に行っていいの？",
      "reading": "[pleased, surprised]私も一緒に行っていいの？",
      "style": "嬉しさが声ににじみ、弾むように聞き返す。",
      "seed": 41
    },
    {
      "line_id": "invitation",
      "take_id": "B",
      "text": "私も一緒に行っていいの？",
      "reading": "[shy, hesitant]私も[brief pause]一緒に行っていいの？",
      "style": "遠慮がちに切り出し、最後は小さな声で尋ねる。",
      "seed": 41
    }
  ]
}
```

Save `job_id` and [collect the takes](Workflows.md#watch-for-finished-clips) with `irodori_status`. Listen for the intended delivery and any drift in the voice. A changed performance gets a new take. [Technical retries](Workflows.md#choose-between-recovery-and-a-new-performance) reuse the original settings.

#### Fix a rushed ending

When the first part sounds right, giving the entire clip more time can simply lengthen an earlier pause. Try slowing just the closing phrase. Send this pair to `irodori_batch` and listen for the pace of “待ち合わせしよう” and the pause before it.

```json
{
  "items": [
    {
      "id": "plain",
      "text": "明日の朝、駅前の小さなカフェで待ち合わせしよう。",
      "voice": "明るく澄んだ中音域の女性の声。",
      "seed": 41,
      "seconds": 3.88
    },
    {
      "id": "slower-ending",
      "text": "明日の朝、駅前の小さなカフェで待ち合わせしよう。",
      "reading": "明日の朝、駅前の小さなカフェで<slow>待ち合わせしよう</slow>。",
      "voice": "明るく澄んだ中音域の女性の声。",
      "seed": 41,
      "seconds": 3.88
    }
  ]
}
```

Here the voice description, seed and total time stay fixed to isolate one edit. The voice can still vary. For a first take, normally omit `seconds` so the duration predictor can respond to the cues. Check whether a speaker preset already supplies a duration. If the ending is still crowded, shorten a pause or split at a natural break. Tags cannot guarantee exact timing.

### Generate non-speech vocal sounds

Decide whether the sound belongs in the spoken take or needs its own WAV. These examples target sounds a speaker can make.

#### Make a separate clip

For a quick sigh, call `irodori_speak` with just an event.

```json
{
  "text": "[breathy sigh]"
}
```

In a script, keep a nonempty label in `text` and put **only the event** in `reading`. Write a short `style` direction if you want to shape the sound. Try this `irodori_speak` call.

```json
{
  "text": "（ため息）",
  "reading": "[breathy sigh]",
  "style": "肩の力を抜いてゆっくりと息を吐く。",
  "seconds": 1.4,
  "seed": 42
}
```

The model receives `[breathy sigh]` as the entire spoken input. The written cue `（ため息）` stays in the script. Leave out spoken syllables such as `はぁ` when you want only the sound. Use the same registered speaker as the surrounding lines when the reaction belongs to a character.

| Sound | Entire `reading` | Optional `style` | Example clip length |
|---|---|---|---|
| Short inhale | `[sharp inhale]` | `驚いて一度だけ短く息を吸う。` | 0.84 s |
| Quiet giggle | `[soft breathy giggle]` | `息を漏らしながら、小さくくすっと笑う。` | 1.2 s |
| Sigh | `[breathy sigh]` | `肩の力を抜いてゆっくりと息を吐く。` | 1.4 s |
| Suppressed laugh | `[breathy chuckle]` | `口元を緩めて静かに笑う。` | 1.2 s |
| Open laugh | `[laughing]` | `思わず声を上げて明るく笑い出す。` | 1.84 s |
| Startled gasp | `[sharp gasp]` | `驚いてはっと息をのむ。` | 0.84 s |

These durations are starting points for auditions. `seconds` sets the whole clip length, including any quiet lead-in or tail. You can also start with automatic timing. Try a few candidates before placing a short sound in an edit.

#### Put a sound inside a line

Place a bracketed event where you want to hear it. A delivery cue can follow immediately to shape the next words.

| Desired take | Complete spoken form |
|---|---|
| A breath, followed by relieved speech | `[soft inhalation][relieved]間に合った。` |
| A brief pause at a decision | `今日は[brief pause]やめておこう。` |
| A laugh, then speech | `[soft breathy giggle]そうなんだ。` |
| Words spoken with a smile | `[smiling, playful]そうなんだ。` |
| Written laughter as part of the line | `[amused]ふふっ、そうなんだ。` |

Combining a separate laugh with `ふふっ` can produce two laughs. Keep both only if you want both. For a precise silent gap, adjust the edit between clips. Event cues give the model flexibility.

#### Check a short reaction

Try two versions of a breath with `irodori_batch`. Change just the seed first.

```json
{
  "items": [
    {
      "id": "inhale-a",
      "text": "（息をのむ）",
      "reading": "[sharp inhale]",
      "style": "驚いて一度だけ短く息を吸う。",
      "seconds": 0.84,
      "seed": 41
    },
    {
      "id": "inhale-b",
      "text": "（息をのむ）",
      "reading": "[sharp inhale]",
      "style": "驚いて一度だけ短く息を吸う。",
      "seconds": 0.84,
      "seed": 42
    }
  ]
}
```

- **One click or silence.** Try a different seed, then a common alternative such as `[soft inhalation]`. Check the requested duration, including any preset default.
- **A giggle sounds like a breath.** Try `[laughing]` with a little more room if you want a distinct, voiced laugh. Listen for an intact ending.
- **A cut-off tail.** Allow a little more time. If a laugh breaks into two bursts separated by a long silence, try less time.
- **Unwanted words.** Check that the entire `reading` contains only the event. Keep directing notes in `style`.
- **A weak or unclear effect.** Try a more specific cue or another take. Listen for the intended sound and any stray syllables. If you cannot listen, report the requested effect and the WAV path for review.

[Upstream examples](https://github.com/Aratako/Irodori-TTS/blob/main/docs/tag_examples.md) · [Speech request reference](../Reference/SpeechRequests.md) · [MCP workflows](Workflows.md)
