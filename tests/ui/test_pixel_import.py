"""Exercise the real Streamlit import form without an external image request."""

import json
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image


def test_import_updates_both_images_and_preserves_them_on_failure():
    testing = pytest.importorskip("streamlit.testing.v1")
    root = Path(__file__).resolve().parents[2]
    app = testing.AppTest.from_file(str(root / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.radio[0].set_value("PixelDojo / PixelRouter").run()

    def submit(job):
        app.text_area[0].set_value(json.dumps(job))
        next(b for b in app.button if b.label == "Import image").click().run()
        assert not app.exception

    with patch("core.pixel_result.HTTPSConnection") as connect:
        response = connect.return_value.getresponse.return_value
        response.status = 200
        for color, result in (
            ("red", {"output": {"images": ["https://cdn.pixeldojo.ai/a.png"]}}),
            ("blue", {"output": "/media/b.png", "sandbox": True}),
            ("green", {"output": "https://im.runware.ai/image/c.png", "sandbox": False}),
        ):
            data = BytesIO()
            picture = Image.new("RGB", (64, 64), color)
            picture.save(data, "PNG")
            response.read.return_value = data.getvalue()
            submit({"status": "completed", "type": "image", **result})
            assert not app.error
            for key in ("original_image", "processed_image"):
                assert app.session_state[key].tobytes() == picture.tobytes()

        app.slider(key="brightness_slider").set_value(-50).run()
        assert not app.exception
        edited = app.session_state["processed_image"].tobytes()
        assert edited != picture.tobytes()

        submit({"status": "pending"})
        assert app.error
        assert connect.call_count == 3
        assert app.session_state["original_image"].tobytes() == picture.tobytes()
        assert app.session_state["processed_image"].tobytes() == edited
