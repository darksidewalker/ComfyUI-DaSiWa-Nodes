"""The contested Director id exists only inside a DEAS environment (issue #115)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('dasiwa_deas_compat', ROOT / 'nodes/deas_compat.py')
compat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compat)


class Director:
    FUNCTION = 'build_guide'


def pack(tmp_path):
    path = tmp_path / 'env' / 'ComfyUI' / 'custom_nodes' / 'ComfyUI-DaSiWa-Nodes'
    path.mkdir(parents=True)
    return path


def test_standalone_comfyui_never_gets_the_old_id(tmp_path):
    path = pack(tmp_path)
    assert compat.legacy_nodes(str(path), Director) == {}
    (path.parent / 'deas-plan.json').write_text('{}')
    assert compat.legacy_nodes(str(path), Director) == {}


def test_deas_gets_the_same_node_hidden_from_search(tmp_path):
    path = pack(tmp_path)
    (tmp_path / 'env' / 'deas-plan.json').write_text('{}')
    nodes = compat.legacy_nodes(str(path), Director)
    assert list(nodes) == ['MiniMaxH3Director']
    assert issubclass(nodes['MiniMaxH3Director'], Director) and nodes['MiniMaxH3Director'].DEPRECATED
    assert not hasattr(Director, 'DEPRECATED')


def test_a_linked_pack_counts_for_the_comfyui_that_loads_it(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    link = tmp_path / 'env' / 'ComfyUI' / 'custom_nodes' / 'pack'
    link.parent.mkdir(parents=True)
    link.symlink_to(source, target_is_directory=True)
    (tmp_path / 'env' / 'deas-plan.json').write_text('{}')
    assert compat.in_deas_environment(str(link))


def test_the_pack_registers_it_after_its_own_nodes():
    text = (ROOT / '__init__.py').read_text(encoding='utf-8')
    assert 'NODE_CLASS_MAPPINGS.update(legacy_nodes(os.path.dirname(__file__), MiniMaxH3Director))' in text
