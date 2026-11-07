"""Smoke tests for the installed research package."""


def test_package_import():
    """The editable package exposes its version."""
    import cisreg

    assert cisreg.__version__ == "0.1.0"
