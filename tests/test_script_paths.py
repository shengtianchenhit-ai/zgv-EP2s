from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = sorted((ROOT / "code").glob("run*.py"))
FORBIDDEN = ('"out/', "'out/", '"figdata/', "'figdata/", "/mnt/user-data")


def test_supported_scripts_have_no_obsolete_paths():
    offenders = {
        script.relative_to(ROOT).as_posix(): [
            token for token in FORBIDDEN if token in script.read_text(encoding="utf-8")
        ]
        for script in SUPPORTED
    }
    assert not (offenders := {script: tokens for script, tokens in offenders.items() if tokens})


def test_supported_scripts_are_syntactically_valid():
    for script in SUPPORTED:
        source = script.read_text(encoding="utf-8")
        compile(source, str(script), "exec")
