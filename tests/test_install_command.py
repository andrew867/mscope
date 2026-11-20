"""The Windows installer places one mscope command on the user PATH."""

from __future__ import annotations

from mscope.install_command import command_script, merge_user_path, path_has_dir, write_launcher


def test_path_merge_appends_once_and_keeps_existing_entries():
    existing = r"%USERPROFILE%\bin;C:\Tools"
    added = merge_user_path(existing, r"C:\Users\ada\.local\bin")
    assert added == r"%USERPROFILE%\bin;C:\Tools;C:\Users\ada\.local\bin"
    assert merge_user_path(added, r"C:\Users\ada\.local\bin") == added
    again = merge_user_path(added + ";", r"C:\Users\Ada\.local\bin\\")
    assert again == added + ";"
    assert path_has_dir(again, r"C:\Users\ada\.local\bin")
    assert path_has_dir('  "C:\\Users\\ada\\.local\\bin"  ', r"C:\Users\ada\.local\bin")
    assert merge_user_path(None, r"C:\Users\ada\.local\bin") == r"C:\Users\ada\.local\bin"
    assert merge_user_path(" ; ", r"C:\Users\ada\.local\bin") == r"C:\Users\ada\.local\bin"


def test_launcher_calls_this_interpreter_with_utf8(tmp_path):
    dest = tmp_path / "mscope.cmd"
    exe = tmp_path / "project" / ".venv" / "Scripts" / "python.exe"
    write_launcher(dest, exe)
    raw = dest.read_bytes()
    assert raw == command_script(str(exe)).replace("\n", "\r\n").encode("utf-8")
    assert b"-X utf8 -m mscope %*" in raw
    assert b"PYTHONUTF8=1" in raw
    assert raw.endswith(b"exit /b %ERRORLEVEL%\r\n")


def test_launcher_escapes_percent_signs_in_the_interpreter_path():
    script = command_script(r"C:\Users\100%done\.venv\Scripts\python.exe")
    assert r"C:\Users\100%%done\.venv\Scripts\python.exe" in script
    assert script.endswith("-m mscope %*\nexit /b %ERRORLEVEL%\n")
