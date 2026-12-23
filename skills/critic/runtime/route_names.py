"""Historical route names are input aliases. Model and runtime IDs are separate."""


def canonical_route(name: str) -> str:
    if name == "codex/gpt-sol-max":
        return "codex/sol-legacy-medium"
    if name.startswith("codex/gpt-"):
        suffix = name.removeprefix("codex/gpt-")
        if suffix in {"luna", "terra", "sol", "astra"}:
            return "codex/" + suffix
    if name.startswith("claude-code/"):
        suffix = name.removeprefix("claude-code/")
        if suffix.split("-", 1)[0] in {"haiku", "sonnet", "opus", "fable"}:
            return "claude/" + suffix
    return name



def observed_routes(names, routes) -> list[str]:
    """Prefer a caller's exact configured ID before interpreting a historical alias."""
    known = {route.id for route in routes}
    return [name if name in known else canonical_route(name) for name in names]
