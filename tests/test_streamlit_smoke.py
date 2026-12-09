"""The application should start with the current artifact state."""

import pytest

from config import ROOT


def test_streamlit_startup():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception
    assert not app.error
