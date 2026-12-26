from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files


project_root = Path(SPEC).resolve().parent.parent

datas = collect_data_files("matplotlib", include_py_files=False)

a = Analysis(
    [str(project_root / "examples" / "run_party_a_batch_estimation.py")],
    pathex=[str(project_root)],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={
        "matplotlib": {
            "backends": ["Agg"],
        },
    },
    runtime_hooks=[
        str(project_root / "packaging" / "party_a_runtime_hook.py"),
    ],
    excludes=[
        "PyQt5",
        "PyQt6",
        "PySide6",
        "pyqtgraph",
        "pytest",
        "shiboken6",
        "tkinter",
        "torch",
        "torchvision",
        "torchaudio",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PartyAOrbitalEstimator",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="PartyAOrbitalEstimator",
)
