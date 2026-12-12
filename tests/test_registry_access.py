import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from coldstart import register


@pytest.fixture
def registry_fixture(tmp_path, monkeypatch):
    experiment = SimpleNamespace(
        repo=tmp_path, output=tmp_path / "reports/coldstart_h12", validation_only=True,
        config={"wandb": {"entity": "source-team"}},
    )
    registry = SimpleNamespace(name="Model", artifact_types=("model",), full_name="org/Model", entity="org-id")
    org = SimpleNamespace(name="org", org_entity=SimpleNamespace(name="org-id"))
    api = SimpleNamespace(organization=Mock(return_value=org), registries=Mock(return_value=[registry]))
    sdk = SimpleNamespace(Api=Mock(return_value=api), init=Mock(side_effect=AssertionError("Registry mutation")))
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    return experiment, sdk, api, registry


def test_access_checks_registry_visibility_without_reading_or_writing_runs(registry_fixture, monkeypatch):
    experiment, sdk, api, registry = registry_fixture
    monkeypatch.setattr(register, "audit_runs", Mock(side_effect=AssertionError("Read-only access check")))
    assert register.check_access(experiment) == {
        "organization": "org", "registry": "org/Model", "read_access": True,
    }
    api.registries.assert_called_once_with(organization="org")
    sdk.init.assert_not_called()
    registry.entity = "wrong-org"
    with pytest.raises(PermissionError, match="organization"):
        register.check_access(experiment)


def test_verify_linked_uses_recorded_versions_without_saving_a_report(registry_fixture, monkeypatch):
    experiment, sdk, api, _ = registry_fixture
    records = {"sales": {"registry_version": "org/Model/sales:v0"},
               "lifecycle": {"registry_version": "org/Model/life:v0"}}
    read = Mock(return_value=records)
    verification = Mock(return_value={"passed": True})
    monkeypatch.setattr(register, "read_json", read)
    monkeypatch.setattr(register, "verify_downloads", verification)
    assert register.verify_linked(experiment)["passed"]
    read.assert_called_once_with(experiment.output / "registry_links.json")
    verification.assert_called_once_with(experiment, api, records, registered=True, save_report=False)
    sdk.init.assert_not_called()
