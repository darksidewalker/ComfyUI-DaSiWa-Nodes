"""Issue #115: the contested id is gone, and the headless script migrates saved graphs."""
import ast
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).with_name('fixtures') / 'h3_director_id_migration.json'
spec = importlib.util.spec_from_file_location('migrate_h3_director_id', ROOT / 'tools/migrate_h3_director_id.py')
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


@pytest.mark.parametrize('name', ['__init__.py', 'nodes/nodes_minimax_h3_director.py'])
def test_only_the_new_id_is_registered(name):
    keys = [key.value for node in ast.walk(ast.parse((ROOT / name).read_text(encoding='utf-8')))
            if isinstance(node, ast.Dict) for key in node.keys if isinstance(key, ast.Constant)]
    assert keys.count(tool.NEW_ID) == 2
    assert tool.OLD_ID not in keys


def test_migrates_our_nodes_only_and_once():
    data = json.loads(FIXTURE.read_text())
    before = json.loads(FIXTURE.read_text())
    assert tool.migrate(data) == (3, 2)
    workflow, api = data['workflow'], data['api']
    assert [n['type'] for n in workflow['nodes']] == [tool.NEW_ID, tool.OLD_ID, 'MiniMaxH3DirectorGuide']
    assert workflow['nodes'][0]['properties']['Node name for S&R'] == tool.NEW_ID
    assert workflow['nodes'][0]['widgets_values'] == before['workflow']['nodes'][0]['widgets_values']
    assert workflow['definitions']['subgraphs'][0]['nodes'][0]['type'] == tool.NEW_ID
    assert api['1'] == {**before['api']['1'], 'class_type': tool.NEW_ID}
    assert workflow['nodes'][1] == before['workflow']['nodes'][1] and api['2'] == before['api']['2']
    assert tool.migrate(data) == (0, 2)


def test_reports_first_then_writes_with_a_backup(tmp_path, capsys):
    (tmp_path / 'sub').mkdir()
    file = tmp_path / 'sub' / 'api.json'
    original = json.dumps(json.loads(FIXTURE.read_text())['api'])
    file.write_text(original)
    (tmp_path / 'other.json').write_text('{"nodes": []}')
    assert tool.main([str(tmp_path)]) == 1
    assert file.read_text() == original
    assert tool.main(['--write', str(tmp_path)]) == 0
    assert json.loads(file.read_text())['1']['class_type'] == tool.NEW_ID
    assert '\n' not in file.read_text()
    assert file.with_name('api.json.bak').read_text() == original
    assert tool.main([str(tmp_path)]) == 0
    assert 'left alone' in capsys.readouterr().out


def test_never_overwrites_a_backup_and_reports_broken_files(tmp_path):
    file = tmp_path / 'api.json'
    file.write_text(json.dumps(json.loads(FIXTURE.read_text())['api']))
    before = file.read_text()
    file.with_name('api.json.bak').write_text('older')
    assert tool.main(['--write', str(file)]) == 2
    assert file.read_text() == before
    assert file.with_name('api.json.bak').read_text() == 'older'
    broken = tmp_path / 'broken.json'
    broken.write_text('{"MiniMaxH3Director"')
    assert tool.main([str(broken)]) == 2
