"""Tiny test-only shims for offline environments missing Flask/sounddevice.

These shims are never imported by the production app. They support the unit-test
surface used by test_core.py; they do not simulate a web server or audio device.
"""
import io
import json
import sys
import types


class _Request:
    json_data = None

    def get_json(self, force=False, silent=False):
        return self.json_data or {}


request = _Request()


class _Response:
    def __init__(self, data=b"", status_code=200, mimetype="application/json"):
        if isinstance(data, str):
            data = data.encode("utf-8")
        self.data = data
        self.status_code = status_code
        self.mimetype = mimetype

    def get_json(self):
        return json.loads(self.data.decode("utf-8"))

    def get_data(self, as_text=False):
        return self.data.decode("utf-8") if as_text else self.data


class _Flask:
    def __init__(self, name):
        self.name = name
        self.routes = {}

    def route(self, path, methods=None):
        def decorator(fn):
            self.routes[path] = fn
            return fn
        return decorator

    def test_client(self):
        app = self

        class Client:
            def _call(self, method, path, json_data=None):
                fn = app.routes.get(path)
                if fn is None:
                    return _Response(b"Not found", 404, "text/plain")
                request.json_data = json_data
                result = fn()
                status = 200
                if isinstance(result, tuple):
                    result, status = result
                if isinstance(result, _Response):
                    result.status_code = status
                    return result
                return _Response(json.dumps(result, default=str), status)

            def get(self, path):
                return self._call("GET", path)

            def post(self, path, json=None):
                return self._call("POST", path, json)

        return Client()

    def run(self, *args, **kwargs):
        raise RuntimeError("The test shim does not run a production web server.")


def _jsonify(value):
    return _Response(json.dumps(value, ensure_ascii=False, default=str))


def _send_file(file_obj, mimetype=None, as_attachment=False, download_name=None):
    if hasattr(file_obj, "read"):
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        data = file_obj.read()
    else:
        with open(file_obj, "rb") as handle:
            data = handle.read()
    return _Response(data, 200, mimetype or "application/octet-stream")


def install_flask_stub():
    module = types.ModuleType("flask")
    module.Flask = _Flask
    module.Response = _Response
    module.jsonify = _jsonify
    module.render_template = lambda name: f"template:{name}"
    module.request = request
    module.send_file = _send_file
    sys.modules["flask"] = module


def install_sounddevice_stub():
    module = types.ModuleType("sounddevice")

    def query_devices(*args, **kwargs):
        raise RuntimeError("sounddevice is not installed in this test environment")

    class InputStream:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Audio hardware is not available in the test environment")

    module.query_devices = query_devices
    module.InputStream = InputStream
    sys.modules["sounddevice"] = module
