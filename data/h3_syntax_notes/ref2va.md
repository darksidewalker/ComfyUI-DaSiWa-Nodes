# H3 syntax notes — full reference, REF2VA (DaSiWa)

<!-- DaSiWa-authored; no MiniMax documentation text (see core.md). -->

Write all six sections in English. Only the words inside `<d>` (speech, lyrics) and writing visible in the picture keep their own language. Shot markers, camera words, voices and the two audio fields follow the core notes.

`detailed_description` is a full script, as concrete and explicit as the Detail level allows — never a synopsis, never just an inventory of which reference does what: every shot establishes its framing, how the subjects look and where they are, the place and its light, what moves or changes, the camera, the sound at that moment, and the point where a reference takes effect.

## The six sections, in order

1. `subject_definitions` — what each tracked piece of reference content is.
2. `summary` — the task type, the target clip and how the references feed it.
3. `retention_analysis` — how much of each reference is kept, and where.
4. `detailed_description` — the clip, shot by shot, with the labels in place.
5. `overall_soundscape` — ambience and the sounds of actions.
6. `non_diegetic_music` — the score only the audience hears.

## Four kinds of label

A label means the same thing in every section — definitions, summary, retention, shots and sound.

- `<Subject N>` — something visible the clip really uses: a person, an animal or an object; a place; a costume, prop, interface or effect; a style; a movement, expression or pose. It is the content, not the file. One subject may draw on several files — `<Subject 2> is the dancer whose face comes from <Picture 1> and whose spin comes from <Video 1>.` — and one file may give several subjects.
- `<Picture N>` — a picture used as an actual frame of the clip (opening, key, closing or edited keyframe), or as an anchor for composition or a storyboard; say which shots it plans and what it fixes: `<Picture 3> is the storyboard for the middle of the clip, fixing the low camera height and the two figures left of centre.` A picture that only shows what a character, place, costume or style looks like gets no line of its own — cite it inside that subject's definition.
- `<Video N>` — a clip in a whole-clip role: the source being edited, the clip being continued, or the source of camera work, cutting and rhythm. A person, object, place, action or effect lifted out of a clip is still a `<Subject N>`; the video label names only the file or its structure.
- `<Audio N>` — a sound file, or a clip's own soundtrack when that track is switched on. It is copied in whole or in part, or it lends a music style, a voice's timbre and delivery, its words or lyrics, a sound texture, a beat, or continuity. When it is a target speaker's voice, give that speaker's clip-wide ID — `<Audio 1> lends its voice to <Subject 2> (S2).` — or a short voice description with the ID when the speaker is not a subject. One file with several jobs gets one sentence naming them all.

Video and audio labels are counted separately, so one file can be `<Video 1>` and `<Audio 2>`; the numbers never pair up by themselves. A clip that merely contains sound does not become an `<Audio N>`. Name the shared file only when the source would otherwise be unclear: `<Audio 2> is the soundtrack of <Video 1>, kept in the target.`

Give every tracked item one line in `subject_definitions`: what the label stands for, its role, and the features to follow. A picture or clip that only says where another item came from is cited inside that item's line.

## summary

One short English paragraph. It opens with the task type in square brackets, built from these values, joined with ` + `, none repeated:

- `keyframe completion` — a picture is a real frame of the clip (first, key, last or edited keyframe, or another fixed frame).
- `reference generation` — references guide a character, place, style, motion, camera or storyboard; none is a frame of the clip, and no clip is edited or carried on.
- `video editing` — a clip that already exists is changed directly. Editing a still picture, or filling in between still keyframes, is not this.
- `video continuation` — the clip picks up from, extends or transitions out of an existing clip.
- `audio reuse` — the same sound signal is carried over, in whole or in part.
- `audio reference` — no signal is copied; only a style, timbre, words, texture, beat or continuity is borrowed.

Having a clip or a sound file does not by itself add a task type. A clip that only lends camera work, cutting or rhythm is `reference generation`; `video editing` and `video continuation` need that clip itself to be changed or carried on. An edited clip whose own sound stays audible adds `audio reuse`; a continued clip whose new sound only follows the old track's character adds `audio reference`. Picking up from a clip and ending on a supplied picture is `[video continuation + keyframe completion]`.

The summary names the main subjects, the run of shots and what each reference does, using only labels already defined. For an edit, the words straight after the prefix are `The target video is an edited version of <Video 1>.`

## retention_analysis

One line per label, inside the role `subject_definitions` gave it.

Visual labels (`<Subject N>`, `<Picture N>`, `<Video N>`) take one marker, written exactly:

- `fully_preserved` — the defined role is kept whole.
- `partially_preserved` — still used, with some defined features changed or only partly kept.
- `attribute_transfer` — the features are carried over onto a different, recognisable subject.
- `weak_reference` — only a loose likeness of style, kind, layout or mood.

Audio labels take one marker, written exactly:

- `fully_copy` — the whole source track is the clip's whole final soundtrack.
- `partially_copy` — part of the track, or some of its layers, is copied; or sounds are added, cut or swapped after copying.
- `reference` — nothing is copied; timbre, rhythm, style, words or texture are borrowed.
- `weak_reference` — only a loose likeness of kind or mood.

Line shapes:

```text
<Subject 2> (appears in [Shot 1], [Shot 2]): partially_preserved - ...
<Picture 2> ([Shot 1] first frame): fully_preserved - ...
<Video 1> (camera and cutting rhythm): weak_reference - ...
<Audio 1>: reference - ...
```

New actions, places or events in the target are not a loss of fidelity; judge only what the role promised.

## detailed_description

The main body, in the target's playback order, shot by shot as in the core notes, with two differences from the base modes: the overall look is set out up front, in a sentence or two of English placed **ahead of** `[Shot 1]`, and the labels appear where their content first shows and wherever their role applies. Reference sounds are cited in the shot or stretch where they play, saying whether the signal is copied or only borrowed from.

```text
The target video is a hand-drawn 2D look with grainy paper texture and muted autumn colours.
[Shot 1] The shot opens on <Picture 1> ...
[Shot 2] At 00:05.500, the shot changes to ...
```

- For a generation task aim at roughly 350–500 English words. Dense dialogue gets the room the whole spoken timeline needs; an edit scales with the source clip. A single shot is no reason to write less — spread the detail over the shots by how much happens in each.
- At a subject's first clear appearance, describe its referenced features, its place in the frame and what it is doing within what the shot shows; after that, the label alone carries it.
- Frame anchors read naturally: `the shot opens on <Picture 1>`, `the shot reaches <Picture 2> as its keyframe`, `the shot comes to rest on <Picture 3>`.
- Cite `<Video N>` where the source clip's state, structure or continuation applies, and `<Audio N>` in the shot or stretch where its sound relationship is active.
- Times inside a reference are that reference's own; times in the target are the target's. Never mix them.
- Speaker IDs follow the order in which voices are first heard in the target clip and stay the same in every section.
