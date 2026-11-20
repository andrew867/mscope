"""Put ``mscope`` on the Windows user PATH.

``install.sh`` writes ``~/.local/bin/mscope``. ``install.cmd`` runs this after
the virtualenv exists so a new terminal can run ``mscope`` from any directory.
The launcher calls this checkout's interpreter. It does not put the virtualenv's
``Scripts`` folder on PATH, because that would replace ``python`` and ``pip``.
"""

from __future__ import annotations

import sys
from pathlib import Path


def command_script(python_exe: str) -> str:
    """Batch launcher. Percent signs in the interpreter path are escaped for cmd."""
    exe = python_exe.replace("%", "%%")
    return (
        "@echo off\n"
        "setlocal\n"
        'set "PYTHONUTF8=1"\n'
        'set "PYTHONIOENCODING=utf-8"\n'
        f'"{exe}" -X utf8 -m mscope %*\n'
        "exit /b %ERRORLEVEL%\n"
    )


def _norm_dir(value: str) -> str:
    text = value.strip().strip('"').replace("/", "\\")
    while text.endswith("\\"):
        text = text[:-1]
    return text.casefold()


def path_has_dir(existing: str | None, directory: str) -> bool:
    if not existing:
        return False
    target = _norm_dir(directory)
    return any(_norm_dir(piece) == target for piece in existing.split(";") if piece.strip())


def merge_user_path(existing: str | None, directory: str) -> str:
    """Append ``directory`` when it is not already a PATH entry. Other entries stay."""
    directory = directory.rstrip("\\/")
    if path_has_dir(existing, directory):
        return existing or directory
    if not existing or not existing.strip().strip(";"):
        return directory
    return existing.rstrip(";") + ";" + directory


def write_launcher(dest: Path, python_exe: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    encoding = "mbcs" if sys.platform == "win32" else "utf-8"
    dest.write_text(command_script(str(python_exe)), encoding=encoding, newline="\r\n")


def user_bin_dir() -> Path:
    return Path.home() / ".local" / "bin"


def _broadcast_environment_change() -> None:
    import ctypes

    hwnd_broadcast = 0xFFFF
    wm_settingchange = 0x001A
    smto_abortifhung = 0x0002
    try:
        ctypes.windll.user32.SendMessageTimeoutW(
            hwnd_broadcast,
            wm_settingchange,
            0,
            "Environment",
            smto_abortifhung,
            5000,
            None,
        )
    except Exception:
        return


def add_directory_to_user_path(directory: str) -> bool:
    """Record ``directory`` on the user PATH. Return True when the value changed.

    The registry value is edited in place, including when it is ``REG_EXPAND_SZ``,
    so entries such as ``%USERPROFILE%\\bin`` are not expanded and saved back.
    """
    import winreg

    directory = directory.rstrip("\\/")
    with winreg.CreateKeyEx(
        winreg.HKEY_CURRENT_USER,
        "Environment",
        0,
        winreg.KEY_READ | winreg.KEY_WRITE,
    ) as key:
        try:
            current, reg_type = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            current, reg_type = "", winreg.REG_EXPAND_SZ
        if not isinstance(current, str):
            current = ""
        updated = merge_user_path(current, directory)
        if updated == current:
            return False
        winreg.SetValueEx(key, "Path", 0, reg_type, updated)
    _broadcast_environment_change()
    return True


def install_user_command(python_exe: Path | None = None, bin_dir: Path | None = None) -> Path:
    """Write the launcher and make sure its folder is on the user PATH."""
    if sys.platform != "win32":
        raise RuntimeError("The Windows command installer only runs on Windows. Use ./install.sh.")
    exe = (python_exe or Path(sys.executable)).resolve()
    folder = bin_dir or user_bin_dir()
    dest = folder / "mscope.cmd"
    write_launcher(dest, exe)
    changed = add_directory_to_user_path(str(folder))
    print(f"Command: {dest}")
    if changed:
        print(f"Added {folder} to the user PATH.")
    else:
        print(f"{folder} is already on the user PATH.")
    print("Open a new PowerShell or Command Prompt window, then run: mscope version")
    return dest


def main() -> int:
    try:
        install_user_command()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
