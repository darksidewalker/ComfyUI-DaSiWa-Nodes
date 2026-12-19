# H3 syntax notes — base modes (DaSiWa)

<!-- DaSiWa-authored; no MiniMax documentation text (see core.md). -->

T2VA, I2VA, FL2VA and L2VA share one body of three fields, in this order:

```text
integrated_multimodal_description: [Shot 1] ...

overall_soundscape: ...

non_diegetic_music: ...
```

- `integrated_multimodal_description` — the timeline script: what is seen, the shots and the camera, who speaks or sings, and the sounds tied to on-screen events.
- `overall_soundscape` — the non-musical sound of the whole clip.
- `non_diegetic_music` — the score only the audience hears.

The four modes differ only in what a supplied picture fixes:

- **T2VA** — nothing; the whole clip comes from the brief.
- **I2VA** — the first frame; the clip grows forward from it.
- **FL2VA** — the first and the last frame; the clip travels from one to the other.
- **L2VA** — the last frame; the clip arrives at it.

In the frame modes the Director puts a line in front of the three fields that pins each picture to its second on the timeline.
