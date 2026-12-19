# H3 syntax notes — core (DaSiWa)

<!-- DaSiWa-authored description of the H3 prompt syntax that the MiniMax H3 Director and its parser rely on. It contains no MiniMax documentation text and carries no MiniMax licence terms; keep it that way (.github/scripts/test_h3_forge_licence.py). Baked into data/h3_forge.json by tools/h3_forge_clean_references.py. -->

These notes are the syntax authority for this writer. They hold in every H3 mode.

## The timeline body

The description is the clip's script in playback order. Everything in it is something a viewer can see or hear: the look of the piece, how the frame is laid out when it opens, what each subject looks like, where it stands and what it does, the place and the props that matter, every cut, every spoken or sung line, and the sounds tied to what happens on screen.

The first shot opens with the medium and look of the whole clip, then the opening framing — for example `[Shot 1] 3D CG, soft studio light, a low wide angle on ...`. Typical media are cinematic live action, 2D animation, 3D CG, stop-motion clay, watercolour or an old film stock. With a supplied frame the look comes from that picture; in T2VA it comes from the brief.

## Shot markers and cut times

- `[Shot 1]` never carries a time.
- Every later shot opens with its number and the moment it cuts in, as minutes, seconds and milliseconds: `[Shot 3] At 00:07.250, ...`. Each time is later than the one before and inside the clip.
- Say the cut in plain words — the camera cuts to, the shot changes to, the shot switches to. A fade, dissolve or wipe only when the person asked for one.
- Cut only when the next shot brings something new: another place, moment, viewpoint or state. A closer or slightly turned view of the same action is a camera move, not a cut.

## Camera moves

Give each shot one main camera move, written as an ordinary sentence about the camera inside the action — never as a row of labels tacked onto the end. Name the kind of move, then, only when it matters, how far and how fast it goes.

Moves H3 recognises: zoom in / zoom out (the lens changes, the camera stays), push in / pull out (the camera travels forward or back), pan left / pan right and tilt up / tilt down (the camera turns in place), truck left / truck right (the camera slides sideways), pedestal up / pedestal down (the whole camera rises or sinks), arc shot (the camera circles the subject), tracking shot (the camera moves along with a subject in motion), static shot, a slight or strong shake, POV, and roll clockwise / roll counterclockwise.

Size words: `with small amplitude`, `with large amplitude`. Pace words: `at slow speed`, `at fast speed`. Leave both out for an ordinary move.

Example: `The camera arcs around the drummer with large amplitude at slow speed as the cymbals flash.`

## Voices: speakers, dialogue, singing

- A voice gets an ID in round brackets the first time it is heard — `(S1)`, `(S2)` — and keeps it for the whole clip. Speakers already numbered who speak or sing at once share a joint ID, `(S1,S2)`. Characters who never make a sound get no ID.
- Introduce a new voice with what makes it recognisable: who it is, whether it is on screen, and how it sounds — pitch, texture, pace, accent.
- The words themselves go inside `<d>…</d>`, opening with a language tag: `<d>[French] On y va.</d>`. Only the tag and the exact words go inside, copied character for character and never translated. Who speaks, what they do and how they say it stay outside the tags.
- Narration from off screen uses the phrase `says in an off-screen voiceover`; straight after that `<d>` block, say that the matching on-screen person keeps their lips closed.
- A line that runs over a cut is marked with `<scenetrans>` where it breaks, on both sides, and the prompt says the sound carries on across the cut (for example, the line continues unbroken into the next shot). A line the clip ends on before it is finished ends with `<cutoff>`.

Example: `The bearded fisherman with a slow, gravelly voice (S1) says: <d>[English] Tide's turning.</d>`

## Writing in the picture

Visible writing — signs, labels, screens, captions, neon — goes in double quotes exactly as written, in its own script and language: `a bakery sign reading "Bäckerei Hoffmann"`.

## overall_soundscape

One paragraph of one to four English sentences covering the non-musical sound of the whole clip: the ambience, the sounds actions make, and breath, sighs or laughter. Spoken lines, songs and music the characters can hear belong in the description, not here. Write `N/A` only when the person asked for complete silence.

## non_diegetic_music

A score is written only when the brief asks for music; otherwise this field is `N/A` — do not add one on your own. When there is a score, one to three English sentences about what only the audience hears: instruments, tempo, rhythm and how the level changes — not what it should make anyone feel. A radio, band or singer inside the scene is part of the description instead. Write `N/A` when the clip has no score.
