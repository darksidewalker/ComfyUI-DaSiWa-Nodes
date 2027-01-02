# Mimics

A Mimic holds one movement: a short clip of plain grey figures and an instruction. Your characters copy the movement, not the person, the clothes or the room. Nothing is trained.

The file `models/refmods/<name>_mimic_<type>_refmod.safetensors` (type `clay`, `body`, `all` or `custom`) is an ordinary RefMod with the concept *motion*. Choose it in the **REFMOD** overlay of the [MiniMaxH3 Director](minimax_h3_director.md) (mode REF2VA); it gets the role *Motion* by itself. DEAS makes and uses Mimics in **Dark Wizards → Mimic**.

## Make one

Example workflow: [`examples/Mimic.json`](../examples/Mimic.json).

1. **Load Video → Video Slice → Get Video Components.** Two to five seconds with one clear movement, at 24 fps and not much larger than 960 pixels. At most 15 seconds are kept.
2. Figures, one of three ways:
   - **Clay (people who touch):** *SAM3 Video Track* with the text `person`, and *MoGe Inference → Render MoGe Geometry* (`normal_opengl`), both into **Mimic • Clay Figures**. Only what the camera saw is shaded, each person in another grey. **detail** emphasises faces, hands and folds, which tell the model front from back; for a smooth figure with less of the look set *soften* 6 and *detail* 0.
   - **3D body (one person, or nobody touches):** *SAM3 Video Track → Run SAM3D Body Prediction → Smooth → Render 3D Body Pose* with a white background. Keep the tracker also for one person, or the body jumps when a second one appears.
   - **Everything but the background (nobody has to be recognised):** *Load Background Removal Model* (BiRefNet) into **Mimic • Remove Background**, its mask into **mask** of **Mimic • Clay Figures** instead of the tracker. People, balls and held things stay in one grey; with *Render MoGe Geometry* (`depth`) in **depth**, nearer things are paler. Save it as type `all`, people 1.
3. **Mimic • Save** with the MiniMax H3 video VAE, a name, one sentence about the movement and the number of people.

All other nodes belong to ComfyUI (0.47 or newer). Models: `sam3.1_multiplex_fp16.safetensors` (checkpoints), `moge_2_vitl_normal_fp16.safetensors` (geometry_estimation) for clay, `sam_3d_body_dinov3_bf16.safetensors` (detection) for bodies, `birefnet.safetensors` (background_removal) for everything but the background.

## Mark who or what to follow

Without marks SAM looks for people by itself. With other people in the picture, for people who overlap, or to follow an object, use **Mimic • Mark People & Objects** between the SAM model and *SAM3 Video Track*: connect its mask to `initial_mask` and leave the tracker's conditioning empty. Exactly what you mark is followed, in this order, up to four.

A mark is a list of dots on the first frame, in fractions of the picture: `{"kind": "person", "points": [[0.3, 0.5, 1]]}`. The last number is 1 when the dot lies on it and 0 when that place does not belong to it. With the text prompt `person:16` in **person**, one dot selects the whole person; `"kind": "object"` uses only the dots. **preview** shows what was understood.

The order sets the greys. Clay: light grey, dark grey, medium grey, palest grey. 3D body: darkest, medium, light, palest. Write the names in the same order into **who** of **Mimic • Save**; the instruction then says *the dark grey figure is the ball*. Objects need clay.

**Mimic • Remove Background** needs no marks. What it gets wrong is corrected with the same dots: `"kind": "remove"` leaves a thing out (a sign, a table), `"kind": "keep"` adds one. Both are followed through the clip by SAM 3.1, so they must be visible on the first frame. What stands out can change from moment to moment; look at the whole clip. **complete_people** repairs the usual fault: a head, arm or leg that drops out while something bright or fast covers it. SAM 3.1 follows the people, those who mostly stand out anyway are completed, others stay out, and flashes of up to three frames disappear. Connect SAM 3.1 and the text prompt `person:16`. A flash of four frames or more stays.

## Full or Light

Measured on one dance of two people (5.2 s, 1152×640, two seeds). *Follows* is how much of the bodies lies where they were filmed, 1 = all; text alone reaches 0.31, the original video 0.59.

| Size | Encoded | Tokens | Follows |
|---|---|---|---|
| Full | 640×352 | 8,140 | 0.77 |
| Light | 448×256 | 4,144 | 0.69 |

The strength made no visible difference between 0.6 and 1.0.

## Length

A Mimic longer than the new video is cut to its length: the video shows the start of the movement at its real speed. Make the video as long as the Mimic to get all of it. Before 0.6.3 the whole movement was squeezed into the shorter video.

## Prompt

Say who does what by the greys: *`<Subject 1>` performs the movement of the dark grey figure*. State that only the movement is taken from `<Video N>`; Prompt Forge writes this for the role *Motion*.

## Use with other models

**Mimic • Load** returns the figures (640 pixels, 24 fps), the instruction, the frame rate and the number of people. The clip belongs to no model. Not tested with other video models yet.

## File

| Part | Content |
|---|---|
| `ref_0` | MiniMax H3 video latent, half precision |
| `mimic_clip` | the figures as MP4 bytes (`uint8`); the Director shows them to the text encoder |
| header `refmod_meta` | RefMod bundle v5, `concept_type: motion` |
| header `mimic` | JSON: version, movement, instruction, people, their names, type, size, frames, clip size |

## Limits

- 3D bodies are for people. Clay also takes objects you mark; water, smoke and other shapeless things do not work well. Clay keeps the outline of hair and clothes.
- Hidden limbs are left out (clay) or guessed (3D body).
- Use only videos you may use.
