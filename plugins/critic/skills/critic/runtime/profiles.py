"""Managed native profile bindings derived from the single Critic config."""
from .core import Config, require


def require_default_bindings(registry):
    """The base preset and versioned bindings must name the same aliases."""
    from .presets import DEFAULT_PRESET, PRESET_DIR, ROLE_SLOTS, load_preset
    preset = load_preset(DEFAULT_PRESET, directory=PRESET_DIR)
    bindings = registry.data()["bindings"]
    require(all(bindings.get("critic." + role) == preset.role(role)[0] for role in ROLE_SLOTS),
            "Critic default preset and registry bindings differ")


def require_default_alignment(registry, raw):
    from model_registry import require_critic_alignment
    from .core import materialize_models
    from .presets import DEFAULT_PRESET, PRESET_DIR, alignment, load_preset
    require_default_bindings(registry)
    preset = load_preset(DEFAULT_PRESET, directory=PRESET_DIR)
    require_critic_alignment(registry, materialize_models(raw, registry), alignment(preset, registry))


def codex_profiles(config: Config) -> dict[str, tuple[str, str, str]]:
    if config.settings is not None:
        # The reserve binding is the first native candidate in each frozen
        # queue, not the packet-only primary route. Share the execution rule.
        from .host_reserve import native_bindings, pin_options
        bindings = native_bindings(config)
        roles = ("general", "specialist", "strong", "frontier")
        require(all(role in bindings for role in roles),
                "managed Codex profile needs a native candidate for every role")
        return {"critic-" + role: (*pin_options(bindings[role])[0], "read-only") for role in roles}
    profile = config.host.data()["profiles"].get("codex")
    require(profile is not None, "managed Codex profile is not configured")
    routes = {route.id: route for route in config.routes}
    result = {}
    for role in ("general", "specialist", "strong", "frontier"):
        route = routes[profile["role_routes"][role][0]]
        require(route.runtime == "codex" and route.transport == "agent" and
                route.enabled and route.model is not None and route.billing == "subscription",
                "Codex Critic profile needs an enabled native subscription route")
        result["critic-" + role] = (route.model, profile["role_effort"][role], "read-only")
    return result


def managed_support(config: Config, execution: str = "host-native") -> tuple[tuple[str, str, str], ...]:
    """The `(execution, model, effort)` bindings the shipped Codex ladder asks a host for, per-risk efforts included.

    A managed profile file pins one effort per role (the role's own), but a plan asks for the effort of its risk
    (`risk_effort`: the Frontier at medium at R3 and high at R4), so a host that supports only the profile files
    would block a balanced R4 plan. This is the full set the shipped binding must support."""
    profile = config.host.data()["profiles"]["codex"]
    routes = {route.id: route for route in config.routes}
    rows = set()
    for role in ("general", "specialist", "strong", "frontier"):
        route = routes[profile["role_routes"][role][0]]
        if route.model is None:
            continue
        efforts = {profile["role_effort"][role], route.effort}
        efforts.update(overrides[role] for overrides in profile["risk_effort"].values() if role in overrides)
        rows.update((execution, route.model, effort) for effort in efforts if effort)
    return tuple(sorted(rows))
