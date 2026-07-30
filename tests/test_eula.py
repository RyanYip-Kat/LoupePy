"""
Tests for loupepy.eula — EULA acceptance management.

Corresponds to loupeR tests (setup-related behaviour).
"""

import os

import pytest

from loupepy.eula import (
    AUTO_ACCEPT_ENV_VAR,
    auto_accepted_eula,
    eula_create,
    eula_data_dir,
    eula_have_agreed,
    eula_lock_file,
    eula_reset,
)


class TestEULAState:
    def test_data_dir_exists(self):
        path = eula_data_dir()
        assert isinstance(path, str)

    def test_lock_file_path(self):
        path = eula_lock_file()
        assert path.endswith("eula_agreement")

    def test_create_and_reset(self, monkeypatch, tmp_path):
        """Full create → agree → reset cycle."""
        monkeypatch.setattr("loupepy.eula.get_user_data_dir", lambda: str(tmp_path))

        # Start clean
        assert eula_have_agreed() is False

        # Create agreement
        eula_create()
        assert eula_have_agreed() is True

        # Reset
        eula_reset()
        assert eula_have_agreed() is False

    def test_reset_when_not_agreed_no_error(self, monkeypatch, tmp_path):
        """Resetting when no agreement exists should not crash."""
        monkeypatch.setattr("loupepy.eula.get_user_data_dir", lambda: str(tmp_path))
        if eula_have_agreed():
            eula_reset()
        eula_reset()  # should not raise


class TestAutoAccept:
    def test_truthy_values(self, monkeypatch):
        for val in ("t", "true", "T", "TRUE", "y", "yes", "Y", "YES", "1"):
            monkeypatch.setenv(AUTO_ACCEPT_ENV_VAR, val)
            assert auto_accepted_eula() is True

    def test_falsy_values(self, monkeypatch):
        for val in ("f", "false", "F", "FALSE", "n", "no", "N", "NO", "0", ""):
            monkeypatch.setenv(AUTO_ACCEPT_ENV_VAR, val)
            assert auto_accepted_eula() is False

    def test_default_is_false(self, monkeypatch):
        monkeypatch.delenv(AUTO_ACCEPT_ENV_VAR, raising=False)
        assert auto_accepted_eula() is False


class TestEULAInteractive:
    """Test the interactive EULA prompt using monkeypatch for input."""

    def test_accept_yes(self, monkeypatch, tmp_path):
        monkeypatch.setattr("loupepy.eula.get_user_data_dir", lambda: str(tmp_path))
        # Clean state
        if eula_have_agreed():
            eula_reset()

        monkeypatch.setattr("builtins.input", lambda _: "yes")
        from loupepy.eula import eula
        result = eula()
        assert result is True
        assert eula_have_agreed() is True

    def test_decline_no(self, monkeypatch, tmp_path):
        monkeypatch.setattr("loupepy.eula.get_user_data_dir", lambda: str(tmp_path))
        # Remove AUTO_ACCEPT_EULA for this test (set by autouse fixture)
        monkeypatch.delenv("AUTO_ACCEPT_EULA", raising=False)
        if eula_have_agreed():
            eula_reset()

        monkeypatch.setattr("builtins.input", lambda _: "no")
        from loupepy.eula import eula
        result = eula()
        assert result is False
        assert eula_have_agreed() is False

    def test_auto_accept_env(self, monkeypatch, tmp_path):
        monkeypatch.setattr("loupepy.eula.get_user_data_dir", lambda: str(tmp_path))
        if eula_have_agreed():
            eula_reset()

        monkeypatch.setenv(AUTO_ACCEPT_ENV_VAR, "true")
        from loupepy.eula import eula
        result = eula()
        assert result is True
        assert eula_have_agreed() is True

    def test_already_agreed_skips(self, monkeypatch, tmp_path):
        monkeypatch.setattr("loupepy.eula.get_user_data_dir", lambda: str(tmp_path))
        if not eula_have_agreed():
            eula_create()

        # Should not prompt — already agreed returns immediately
        from loupepy.eula import eula
        result = eula()
        assert result is True
        assert eula_have_agreed() is True
