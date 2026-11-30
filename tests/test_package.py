import c4zero


def test_package_imports_with_a_version():
    assert c4zero.__version__ == "0.1.0.dev0"
