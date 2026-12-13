"""Link verified model versions as candidates only, preserving all existing aliases."""

import argparse

from .experiment import Experiment, read_json, write_json
from .registry import TASKS, _require_study, audit_runs, get_sources, verify_downloads
from .tracking import _local_tracking


def find_model_registry(api, organization):
    registries = list(api.registries(organization=organization))
    models = [r for r in registries if r.name.lower() in {"model", "models"} and "model" in r.artifact_types]
    if len(models) > 1:
        raise ValueError("Ambiguous Model registry. Confirm the team destination.")
    if models:
        return models[0]
    for name in ("model", "Model", "models", "Models"):
        try:
            registry = api.registry(name=name, organization=organization)
        except ValueError:
            continue
        if registry.organization == organization and "model" in registry.artifact_types:
            return registry
    raise PermissionError("No accessible Model registry for this organization. No links attempted.")


def _organization_registry(api):
    org = api.organization()
    registry = find_model_registry(api, org.name)
    if registry.entity != org.org_entity.name:
        raise PermissionError("The registry organization does not match the source team.")
    return org, registry


def check_access(experiment):
    """Verify visibility of the organization's Model registry without linking anything."""
    import wandb

    _require_study(experiment)
    api = wandb.Api(overrides={"entity": experiment.config["wandb"]["entity"]}, timeout=30)
    org, registry = _organization_registry(api)
    return {"organization": org.name, "registry": registry.full_name, "read_access": True}


def verify_linked(experiment):
    """Verify a recorded Registry link without creating a link or changing an alias."""
    import wandb

    _require_study(experiment)
    records = read_json(experiment.output / "registry_links.json")
    if set(records) != set(TASKS):
        raise ValueError("Expected recorded Registry links for both frozen candidates.")
    api = wandb.Api(overrides={"entity": experiment.config["wandb"]["entity"]}, timeout=30)
    return verify_downloads(experiment, api, records, registered=True, save_report=False)


def _existing(registry, record):
    """Never move another version's candidate or automatically maintained latest alias."""
    collections = [c for c in registry.collections(filter={"name": record["collection"]})
                   if c.name == record["collection"]]
    if len(collections) > 1:
        raise ValueError("The target collection is ambiguous.")
    if not collections:
        return None
    versions = list(collections[0].artifacts())
    for version in versions:
        if version.source_qualified_name == record["source"] and version.digest == record["digest"]:
            if "candidate" not in version.aliases:
                raise PermissionError("Already linked without candidate alias. Coordinate with the owner.")
            return version
    if versions:
        raise PermissionError("Existing collection would move an alias. No changes made.")
    return None


def register(experiment, *, link=False):
    import wandb

    _require_study(experiment)
    out = experiment.output
    cfg = experiment.config["wandb"]
    api = wandb.Api(overrides={"entity": cfg["entity"]}, timeout=30)
    org, registry = _organization_registry(api)
    audit = audit_runs(experiment, api)
    sources = get_sources(experiment, api, audit)
    smoke = read_json(out / "source_reload.json")
    if (not smoke["passed"] or smoke["origin"] != "source" or not smoke["fresh_process"]
            or any(smoke["versions"][t] != sources[t]["source"]
                   or smoke["artifact_digests"][t] != sources[t]["digest"] for t in TASKS)):
        raise PermissionError("Run the source download verification first.")
    pending = [task for task in TASKS if _existing(registry, sources[task]) is None]
    if not link:
        return {"registry": registry.full_name, "pending": pending}

    if pending:
        roles = {getattr(m.role, "value", m.role) for m in registry.members
                 if getattr(getattr(m, "user", None), "username", None) == api.viewer.username
                 or getattr(getattr(m, "team", None), "name", None) == cfg["entity"]}
        if roles and not roles.intersection({"admin", "member", "editor"}):
            raise PermissionError("A registry member with linking access is required.")
        settings = wandb.Settings(console="off", disable_git=True, disable_code=True, save_code=False,
                                  disable_job_creation=True, x_disable_meta=True, x_disable_stats=True,
                                  x_disable_machine_info=True)
        with _local_tracking(out) as local, wandb.init(
            name="register-coldstart-candidates-v01", job_type="registry", project=cfg["project"],
            entity=cfg["entity"], dir=str(local), mode="online", settings=settings, resume="never",
        ) as run:
            for task in pending:
                record = sources[task]
                if _existing(api.registry(registry.name, organization=org.name), record) is not None:
                    continue
                source = run.use_artifact(record["source"], type="model")
                if source.digest != record["digest"]:
                    raise ValueError("Source version changed.")
                run.link_artifact(artifact=source, target_path=f"{registry.full_name}/{record['collection']}",
                                  aliases=["candidate"])
    fresh = wandb.Api(overrides={"entity": cfg["entity"]}, timeout=30)
    registry = fresh.registry(registry.name, organization=org.name)
    for record in sources.values():
        linked = _existing(registry, record)
        if linked is None or not linked.is_link:
            raise ValueError("The server did not confirm the candidate link.")
        record.update(registry_version=linked.qualified_name, registry_url=linked.url,
                      registry_aliases=sorted(linked.aliases))
    write_json(out / "registry_links.json", sources)
    return verify_downloads(experiment, fresh, sources, registered=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check-access", action="store_true", help="Check Model registry visibility only.")
    action.add_argument("--link", action="store_true", help="Link after checking source smoke tests and aliases.")
    action.add_argument("--verify-linked", action="store_true", help="Reload explicit links from registry_links.json.")
    args = parser.parse_args()
    experiment = Experiment("configs/coldstart_h12.yaml")
    if args.check_access:
        result = check_access(experiment)
    elif args.verify_linked:
        result = verify_linked(experiment)
    else:
        result = register(experiment, link=args.link)
    print(result)
