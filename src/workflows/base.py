"""Base utilities for workflow definitions."""

from pathlib import Path

DEFINITIONS_DIR = Path(__file__).parent / "definitions"


def list_available_workflows() -> list[str]:
    """Return names of all available YAML workflow definitions."""
    return [p.stem for p in DEFINITIONS_DIR.glob("*.yaml")]


def get_workflow_path(name: str) -> Path:
    """Get the full path to a workflow YAML file by name."""
    path = DEFINITIONS_DIR / f"{name}.yaml"
    if not path.exists():
        available = list_available_workflows()
        raise FileNotFoundError(
            f"Workflow '{name}' not found. Available: {', '.join(available)}"
        )
    return path
