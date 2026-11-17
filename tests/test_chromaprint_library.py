"""Chromaprint is loaded from the shared library for this operating system."""

from mscope.dsp.chromaprint_stream import library_candidates, library_names


def test_windows_searches_for_a_dll_beside_fpcalc_and_on_path():
    found = library_candidates(
        "win32",
        environ_path="/opt/bin",
        fpcalc="/opt/chromaprint/fpcalc.exe",
        found="libchromaprint.1.dylib",
        executable="/usr/bin/python",
    )
    assert library_names("win32") == ("chromaprint.dll", "libchromaprint.dll")
    assert found
    assert all(item.lower().endswith(".dll") for item in found)
    assert "/opt/chromaprint/chromaprint.dll" in found
    assert "/opt/bin/libchromaprint.dll" in found
    assert not any("dylib" in item or item.endswith(".so") for item in found)


def test_linux_and_macos_keep_their_own_library_names():
    linux = library_candidates("linux", "", None, "/lib/libchromaprint.so.1", "/usr/bin/python")
    assert linux[0] == "/lib/libchromaprint.so.1"
    assert "/usr/lib/libchromaprint.so.1" in linux
    assert "libchromaprint.so.1" in linux
    assert all("dylib" not in item and not item.endswith(".dll") for item in linux)
    macos = library_candidates("darwin", "", None, None, "/usr/bin/python")
    assert macos == ["libchromaprint.dylib", "libchromaprint.1.dylib"]
