"""Mimics on the CPU: figures, file, readers. The VAE is a stand-in; no model weights."""
import importlib
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'ComfyUI'))
import comfy.cli_args
comfy.cli_args.args.cpu = True
package = types.ModuleType('dasiwa_mimic_test_nodes')
package.__path__ = [str(ROOT / 'nodes')]
sys.modules[package.__name__] = package


def mod(name='nodes_mimic'):
    return importlib.import_module(f'{package.__name__}.{name}')


def flat_normals(n=5, h=352, w=640):
    return torch.tensor([.5, .5, 1.]).expand(n, h, w, 3)     # every surface looks at the camera


def two_people(n=5, h=88, w=160, gap=2):
    masks = torch.zeros(n, 2, h, w)
    masks[:, 0, 20:, 40:80] = 1
    masks[:, 1, 20:, 80 + gap:120] = 1
    return masks


def test_sizes_and_lengths_stay_on_the_h3_grid():
    m = mod()
    assert m.fit_size(1920, 1080, 640) == (640, 352) and m.fit_size(1920, 1080, 448) == (448, 256)
    assert m.fit_size(1080, 1920, 640) == (352, 640) and m.fit_size(320, 192, 640) == (320, 192)
    assert [m.h3_length(n) for n in (5, 21, 22, 125, 362, 900)] == [5, 5, 22, 124, 362, 362]
    with pytest.raises(ValueError, match='at least 5'):
        m.h3_length(4)


def test_people_get_clearly_different_greys_and_the_gap_between_them_is_closed():
    m = mod()
    out = m.clay_figures(flat_normals(), two_people(), soften=0)
    assert out.shape == (5, 352, 640, 3) and out.min() >= 0 and out.max() <= 1
    left, right, room = out[0, 200, 200, 0], out[0, 200, 440, 0], out[0, 200, 600, 0]
    assert left - right > .15 and room - left > .15, (left, right, room)
    # 2 mask cells = 8 pixels between the two: no background may shine through where they touch.
    assert out[0, 200, 300:360, 0].max() < room - .1
    # The outline does not grow.
    assert torch.allclose(out[0, 200, 100, 0], room, atol=1e-3)
    assert torch.equal(out[..., 0], out[..., 2])


def test_detail_shows_a_hollow_and_smooth_hides_it():
    m = mod()
    normals = flat_normals(2).clone()
    # A hollow like an eye: the surface falls in from the left and rises to the right.
    normals[:, 150:200, 190:200] = torch.tensor([.9, .5, .8])
    normals[:, 150:200, 200:210] = torch.tensor([.1, .5, .8])
    flat = m.clay_figures(flat_normals(2), two_people(2))[0, 175, 200, 0]
    fine, smooth = (m.clay_figures(normals, two_people(2), soften=s, detail=d)[0, 175, 200, 0] for s, d in ((1, .55), (6, 0)))
    assert flat - fine > .08 and abs(flat - smooth) < (flat - fine) / 2
    # A plain surface looks the same with and without detail.
    assert torch.allclose(m.clay_figures(flat_normals(2), two_people(2))[0, 175, 230:300], m.clay_figures(flat_normals(2), two_people(2), detail=0)[0, 175, 230:300])


def test_nobody_found_is_said_instead_of_an_empty_clip():
    with pytest.raises(ValueError, match='Nobody was found'):
        mod().clay_figures(flat_normals(), torch.zeros(5, 2, 88, 160))
    with pytest.raises(ValueError, match='same frames'):
        mod().clay_figures(flat_normals(4), two_people(5))


@pytest.fixture
def saved(tmp_path, monkeypatch):
    m, export, fmt = mod(), mod('refmod_export'), mod('helper_refmod_format')
    for x in (m, export, fmt):
        monkeypatch.setattr(x, 'refmods_roots', lambda: [str(tmp_path)])
    seen = []

    def capture(kwargs):
        seen.append(kwargs)
        n, h, w, _ = kwargs['ref_videos']['ref_video_1'].shape
        return [{'latent': torch.randn(1, 24, (n - 5) // 17 * 5 + 2, h // 16, w // 16)}]
    monkeypatch.setattr(export, 'dasiwa_capture', capture)
    monkeypatch.setattr(mod('nodes_minimax_h3_director_guide'), '_h3_vae_kind', lambda vae: vae)
    return m, tmp_path, seen


def test_a_mimic_is_a_refmod_and_gives_its_clip_back(saved):
    m, root, seen = saved
    figures = m.clay_figures(flat_normals(25), two_people(25))
    result = m.DaSiWaMimicSave().save(figures, 'video', 'Hand clap_mimic_clay_refmod.safetensors', 'They clap  hands.', 'Light', 2, 'clay', 'the woman\nthe  man')
    name = result['result'][0]
    assert name == 'Hand clap_mimic_clay_refmod' and result['ui']['dasiwa_refmod_export'][0]['members'] == 1
    assert [p.name for p in root.iterdir()] == ['Hand clap_mimic_clay_refmod.safetensors']
    # 25 frames -> 22 on the grid; Light encodes 448, the stored clip keeps 640.
    assert seen[0]['length'] == 22 and seen[0]['ref_videos']['ref_video_1'].shape == (22, 256, 448, 3)
    [(latent, member)] = mod('helper_refmod_format').load_refmods(name)
    assert latent.dtype == torch.float16 and latent.shape == (1, 24, 7, 16, 28) and member['kind'] == 'video'
    entry = mod('refmod_library').library_entries()[0]
    assert entry['concept'] == 'motion' and entry['kinds'] == ['video'] and 'They clap hands.' in entry['description']
    assert m.list_mimics() == [name]
    clip, text, fps, people = m.DaSiWaMimicLoad().load(name)
    assert clip.shape == (22, 352, 640, 3) and fps == 24 and people == 2
    assert (clip - figures[:22]).abs().mean() < .02
    assert text == entry['description'] and text.endswith('The light grey figure is the woman, the dark grey figure is the man.')
    with safe_open(root / 'Hand clap_mimic_clay_refmod.safetensors', framework='pt') as f:
        assert set(f.keys()) == {'ref_0', 'mimic_clip'}
        assert json.loads(f.metadata()['mimic'])['encoded'][0]['model'] == 'minimax-h3'


def test_a_mimic_is_never_overwritten_and_needs_the_right_vae(saved):
    m, root, _ = saved
    figures = m.clay_figures(flat_normals(), two_people())
    m.save_mimic(figures, 'video', 'step', '', 'Full')
    with pytest.raises(ValueError, match='already exists'):
        m.save_mimic(figures, 'video', 'step_mimic_custom_refmod', '', 'Light')
    # Another type is another file; an unknown one is refused.
    assert m.save_mimic(figures, 'video', 'step', '', 'Full', 2, 'body')[0] == 'step_mimic_body_refmod'
    with pytest.raises(ValueError, match='clay, body, all or custom'):
        m.save_mimic(figures, 'video', 'x', '', 'Full', 1, 'wood')
    with pytest.raises(ValueError, match='video VAE'):
        m.save_mimic(figures, 'audio', 'other', '', 'Full')
    with pytest.raises(ValueError):
        m.save_mimic(figures, 'video', '../escape', '', 'Full')
    assert len(list(root.iterdir())) == 2


def test_an_ordinary_refmod_is_no_mimic(saved):
    m, _, _ = saved
    mod('refmod_export').dasiwa_save_bundle([(torch.zeros(1, 24, 1, 2, 2), {'kind': 'image'})], [], name='hero')
    assert m.list_mimics() == []
    with pytest.raises(ValueError, match='not a Mimic'):
        m.load_mimic('hero')


def test_instruction_names_the_movement_and_excludes_the_look():
    m = mod()
    one = m.instruction('front-walkover', 'She lands on one foot.')
    assert one.startswith('Motion reference, front walkover: She lands on one foot. Copy only') and 'The grey figure is' in one
    assert m.instruction('wave', '').startswith('Motion reference, wave. Copy only')
    assert 'placeholder for a dancer:' in m.instruction('x', '', 1, ['a dancer'], 'clay')
    named = m.instruction('x', '', 3, ['', 'a dog', 'a ball'], 'clay')
    assert named.endswith('The dark grey figure is a dog, the medium grey figure is a ball.')
    # Own renders have no known greys.
    assert 'figure is a dog' not in m.instruction('x', '', 2, ['a dog'], 'custom')


def test_file_names_say_mimic_and_type_once():
    m = mod()
    for given in ('walk', 'walk.safetensors', 'walk.mimic', 'walk_mimic_body_refmod', 'walk_mimic_clay_refmod.safetensors'):
        assert m.file_stem(given, 'clay') == 'walk_mimic_clay_refmod', given
    assert m.file_stem('', 'body').startswith('motion-')


def test_dots_select_people_objects_and_never_the_same_pixel_twice(monkeypatch):
    m, asked = mod(), []
    left, right, ball = (torch.zeros(100, 200) for _ in range(3))
    left[20:90, 20:90] = 1
    right[10:95, 80:180] = 1
    ball[40:60, 40:60] = 1

    class Detect:
        @staticmethod
        def execute(model, image, conditioning=None, positive_coords=None, negative_coords=None, **rest):
            asked.append((conditioning, positive_coords and json.loads(positive_coords), negative_coords and json.loads(negative_coords)))
            mask = torch.stack([left, right]) if conditioning else ball[None] if model == 'sees' else torch.zeros(1, 100, 200)
            return types.SimpleNamespace(args=(mask, []))
    fake = types.ModuleType('comfy_extras.nodes_sam3')
    fake.SAM3_Detect = Detect
    monkeypatch.setitem(sys.modules, 'comfy_extras.nodes_sam3', fake)
    marks = json.dumps([{'kind': 'person', 'points': [[.8, .5, 1]]}, {'kind': 'person', 'points': [[.15, .5, 1]]}, {'kind': 'object', 'points': [[.25, .5, 1], [.3, .1, 0]]}])
    node, images = m.DaSiWaMimicMarks(), torch.full((7, 100, 200, 3), .5)
    masks, count, preview = node.mark('sees', images, marks, 'person')
    assert count == 3 and masks.shape == (3, 100, 200) and masks.sum(0).max() == 1
    # In the order of the marks: the right person, the left one without the ball in front, the ball.
    assert masks[0, 50, 150] == 1 and masks[1, 50, 30] == 1 and masks[1, 50, 50] == 0 and torch.equal(masks[2], ball)
    # The object is asked with its own dots, and the dots of the others do not belong to it.
    assert asked[1][1] == [{'x': 50, 'y': 50}] and asked[1][2] == [{'x': 60, 'y': 10}, {'x': 160, 'y': 50}, {'x': 30, 'y': 50}]
    # Every mark has its colour in the preview, the rest of the picture stays.
    assert preview.shape == (1, 100, 200, 3) and torch.allclose(preview[0, 2, 2], torch.full((3,), .5))
    assert preview[0, 50, 150, 2] > preview[0, 50, 150, 0] and preview[0, 50, 50, 1] > preview[0, 50, 50, 0]
    # A dot where nobody was found, or a "not this" dot on the person, leaves it to the dots themselves.
    assert m.pick_person([left], [(.9, .9, True)]) is None and m.pick_person([left], [(.3, .5, True), (.2, .5, False)]) is None
    with pytest.raises(ValueError, match='mark 1'):
        node.mark('blind', images, json.dumps([{'kind': 'object', 'points': [[.5, .5, 1]]}]))
    for bad in ('', '[]', '[{"points": []}]', '[{"points": [[0.5, 0.5, 0]]}]', '[{"points": [[2, 0, 1]]}]', '[{"kind": "x", "points": [[0, 0, 1]]}]', json.dumps([{'points': [[0, 0, 1]]}] * 5)):
        with pytest.raises(ValueError):
            m.read_marks(bad)


def test_everything_but_the_background_needs_no_people_and_nearer_things_are_paler(monkeypatch):
    m = mod()
    left, right, sign = (torch.zeros(100, 200) for _ in range(3))
    left[20:90, 20:80] = 1
    right[20:90, 80:140] = 1
    sign[5:30, 160:190] = 1
    sizes = []

    class Cutter:
        def encode_image(self, images):
            sizes.append(len(images))
            return (left + right + sign).expand(len(images), 100, 200)

    class Detect:
        @staticmethod
        def execute(model, image, conditioning=None, **rest):
            return types.SimpleNamespace(args=(sign[None] if not conditioning else left[None], []))

    class Track:
        @staticmethod
        def execute(images, model, initial_mask=None, max_objects=0):
            return types.SimpleNamespace(args=({'packed_masks': initial_mask.expand(len(images), -1, -1, -1)},))
    fake = types.ModuleType('comfy_extras.nodes_sam3')
    fake.SAM3_Detect, fake.SAM3_VideoTrack = Detect, Track
    monkeypatch.setitem(sys.modules, 'comfy_extras.nodes_sam3', fake)
    import comfy.ldm.sam3.tracker as tracker
    monkeypatch.setattr(tracker, 'unpack_masks', lambda packed: packed)
    node, images = m.DaSiWaMimicForeground(), torch.full((5, 100, 200, 3), .5)
    mask, preview = node.cut(Cutter(), images, '[]')
    assert mask.shape == (5, 100, 200) and sizes == [4, 1] and mask[4, 10, 170] == 1 and preview.shape == (1, 100, 200, 3)
    # What was marked as background is gone in every frame, together with its rim.
    marks = json.dumps([{'kind': 'remove', 'points': [[.85, .15, 1]]}])
    without, _ = node.cut(Cutter(), images, marks, 'sam', 'person')
    assert without[:, :35, 155:].max() == 0 and without[3, 50, 50] == 1
    with pytest.raises(ValueError, match='SAM'):
        node.cut(Cutter(), images, marks)
    depth = torch.zeros(5, 100, 200, 3)
    depth[:, :, :80] = .9
    depth[:, :, 80:] = .4
    clay = m.DaSiWaMimicClay()
    figures, people = clay.render(flat_normals(5, 100, 200), 0, mask=without, depth=depth)
    h, w = figures.shape[1:3]
    assert people == 1 and figures[2, h // 2, w // 4, 0] - figures[2, h // 2, w // 2, 0] > .15
    assert figures[2, h // 2, w - 5, 0] > figures[2, h // 2, w // 4, 0] + .05
    with pytest.raises(ValueError, match='stands out'):
        clay.render(flat_normals(5, 100, 200), 0, mask=torch.zeros(5, 100, 200))
    with pytest.raises(ValueError, match='Connect'):
        clay.render(flat_normals(5, 100, 200), 0)
    text = m.instruction('dance', 'They spin', 1, (), 'all')
    assert 'Everything grey is a placeholder' in text and 'figure' not in text and m.file_stem('dance', 'all') == 'dance_mimic_all_refmod'


def test_people_are_completed_passers_by_stay_out_and_flashes_go():
    m = mod()
    mask, people = torch.zeros(12, 90, 160), torch.zeros(12, 3, 45, 80)
    for n in range(12):
        mask[n, 20:80, 30 + n:50 + n] = 1                       # somebody walks through the picture
        people[n, 0, 10:40, 15 + n // 2:25 + n // 2] = 1
    mask[5:7, 20:60] = 0                                         # the upper body drops out for two frames
    people[:, 1, 5:20, 70:78] = 1                                # a passer-by who does not stand out
    mask[9, :50, 90:] = 1                                        # an explosion of one frame
    out = m.complete_people(mask, people)
    assert out[5, 25:55, 38:52].min() > .5 and out[:, 10:40, 140:156].max() == 0
    assert out[9, :50, 110:].max() < .5 and out[9, 25:75, 42:56].min() > .5
    # Nothing found, a still figure and a cut: nothing is lost.
    still = torch.zeros(12, 90, 160)
    still[:6, 20:70, 10:40] = 1
    still[6:, 20:70, 100:140] = 1
    assert torch.equal(m.complete_people(still, torch.zeros(12, 0, 1, 1)), still)
    assert m.complete_people(still[:2], torch.zeros(2, 0, 1, 1)).shape == (2, 90, 160)


def test_completing_people_needs_the_tracker_and_is_off_by_default(monkeypatch):
    m, asked = mod(), []

    class Cutter:
        def encode_image(self, images):
            return torch.ones(len(images), 90, 160)

    class Track:
        @staticmethod
        def execute(images, model, **rest):
            asked.append(rest)
            return types.SimpleNamespace(args=({'packed_masks': None},))
    fake = types.ModuleType('comfy_extras.nodes_sam3')
    fake.SAM3_VideoTrack = Track
    monkeypatch.setitem(sys.modules, 'comfy_extras.nodes_sam3', fake)
    node, images = m.DaSiWaMimicForeground(), torch.full((5, 90, 160, 3), .5)
    assert node.INPUT_TYPES()['optional']['complete_people'][1]['default'] is False
    node.cut(Cutter(), images, '[]', 'sam', 'person')
    assert not asked
    mask, _ = node.cut(Cutter(), images, '[]', 'sam', 'person', True)
    assert mask.min() == 1 and asked[0]['conditioning'] == 'person' and asked[0]['detection_threshold'] == .8
    with pytest.raises(ValueError, match='person:16'):
        node.cut(Cutter(), images, '[]', 'sam', None, True)
