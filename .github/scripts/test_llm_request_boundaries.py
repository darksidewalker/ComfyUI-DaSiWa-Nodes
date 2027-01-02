"""What an HTTP request or a workflow may choose for the LLM features.

Not the server address (SSRF), not a redirect target, and no model path outside
the LLM folders (arbitrary file read, path traversal)."""
import http.server
import importlib
import json
import re
import sys
import threading
import types
from pathlib import Path
from urllib import error as urlerror

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = '_dasiwa_boundary_nodes'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / 'nodes')]
sys.modules[PACKAGE] = package
llm = importlib.import_module(f'{PACKAGE}.llm_backends')
runtime = importlib.import_module(f'{PACKAGE}.llm_runtime')
ATTACK = {'ollama_url': 'http://169.254.169.254', 'openai_url': 'http://192.0.2.1', 'openai_api_key': 'x', 'unload_after': 'never'}


def server(path):
    return types.SimpleNamespace(user_manager=types.SimpleNamespace(
        get_request_user_filepath=lambda request, file, create_dir: path and str(path)))


def test_a_request_cannot_choose_the_server(tmp_path):
    saved = tmp_path / 'comfy.settings.json'
    saved.write_text(json.dumps({'DaSiWa.H3Forge.OllamaURL': 'http://gpu.lan:11434'}))
    settings = llm.request_settings(server(saved), None, {'settings': ATTACK})
    assert settings == {'ollama_url': 'http://gpu.lan:11434', 'openai_url': '', 'openai_api_key': '', 'unload_after': 'never'}
    for missing in (None, tmp_path / 'none.json'):
        found = llm.backends(llm.request_settings(server(missing), None, {'settings': ATTACK}))
        assert set(found) == {'local', 'ollama'} and found['ollama'].base == llm.DEFAULT_OLLAMA
    assert llm.request_settings(server(None), None, {'settings': 'text'}) == {'unload_after': None}


def test_an_unknown_user_is_refused():
    def unknown(*_args, **_kwargs):
        raise KeyError('Unknown user')
    with pytest.raises(llm.ForgeError) as refused:
        llm.request_settings(types.SimpleNamespace(user_manager=types.SimpleNamespace(get_request_user_filepath=unknown)), None, {})
    assert refused.value.code == 'bad_user'


def test_deas_passes_its_own_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, 'in_deas_environment', lambda pack: Path(pack) == ROOT)
    bridge = {'openai_url': 'http://127.0.0.1:5123/v1', 'openai_api_key': 'bridge'}
    assert llm.request_settings(server(None), None, {'settings': bridge}) == bridge
    saved = tmp_path / 'comfy.settings.json'
    saved.write_text(json.dumps({'DaSiWa.H3Forge.OpenAIURL': 'http://gpu.lan:8080'}))
    # DEAS's Local provider sends {}: a server saved in ComfyUI must not join its models.
    assert set(llm.backends(llm.request_settings(server(saved), None, {'settings': {}}))) == {'local', 'ollama'}
    # The pack's own dialog inside DEAS's ComfyUI sends no address and uses the saved one.
    assert llm.request_settings(server(saved), None, {'settings': {'unload_after': 'local'}})['openai_url'] == 'http://gpu.lan:8080'


def test_every_route_takes_the_resolved_settings():
    forge = (ROOT / 'nodes/h3_forge.py').read_text(encoding='utf-8')
    routes = forge[forge.index('def register_routes():'):]
    assert routes.count('request_settings(server, request, body)') == 5
    assert 'body.get("settings")' not in routes
    for worker in re.findall(r'to_thread\((find_people|read_cast|generate|write), body', routes):
        before = routes[:routes.index(f'to_thread({worker}, body')]
        assert before.rstrip().endswith('body["settings"] = request_settings(server, request, body)\n            result = await asyncio.')
    continuity = (ROOT / 'nodes/h3_continuity/routes.py').read_text(encoding='utf-8')
    assert 'request_settings(server, request, body)' in continuity and 'body.get("settings"' not in continuity


def test_a_redirect_is_not_followed():
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            self.send_response(302 if self.path == '/v1/models' else 200)
            self.send_header('Location', '/landed')
            self.send_header('Content-Length', '0')
            self.end_headers()

        def log_message(self, *_args):
            pass

    httpd = http.server.HTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with pytest.raises(urlerror.HTTPError) as refused:
            llm.OpenAICompatible(f'http://127.0.0.1:{httpd.server_port}', 'secret').models()
        assert refused.value.code == 302 and seen == ['/v1/models']
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture
def folders(monkeypatch, tmp_path):
    for name in ('llm/own', 'shared/other', 'outside/secret'):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / 'config.json').write_text('{}')
    monkeypatch.setattr(runtime, '_folder_paths_for_llm', lambda: [str(tmp_path / 'llm'), str(tmp_path / 'shared')])
    monkeypatch.setattr(runtime.folder_paths, 'get_full_path', lambda *_args: None, raising=False)
    return tmp_path


def test_models_inside_the_configured_folders_open(folders):
    own, other = str(folders / 'llm/own'), str(folders / 'shared/other')
    assert runtime._resolve_model_path('own', '') == own
    assert runtime._resolve_model_path('None', 'other') == other
    assert runtime._resolve_model_path('None', other) == other
    (folders / 'llm/linked').symlink_to(folders / 'outside/secret', target_is_directory=True)
    assert runtime._resolve_model_path('linked', '') == str(folders / 'llm/linked')


@pytest.mark.parametrize('name', ['../outside/secret', 'own/../../outside/secret', '{root}/outside/secret'])
def test_paths_outside_them_do_not(folders, name):
    name = name.format(root=folders)
    with pytest.raises(FileNotFoundError, match='extra_model_paths'):
        runtime._resolve_model_path('None', name)
    with pytest.raises(FileNotFoundError):
        runtime._resolve_model_path(name, '')
