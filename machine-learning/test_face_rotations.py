from pytest import MonkeyPatch

from immich_ml.config import Settings


class TestFaceRotationSettings:
    def test_defaults_to_disabled(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.delenv("MACHINE_LEARNING_FACE_ROTATIONS", raising=False)

        assert Settings().face_rotations is False

    def test_reads_enabled_environment_value(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("MACHINE_LEARNING_FACE_ROTATIONS", "true")

        assert Settings().face_rotations is True

    def test_reads_disabled_environment_override(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("MACHINE_LEARNING_FACE_ROTATIONS", "false")

        assert Settings().face_rotations is False
