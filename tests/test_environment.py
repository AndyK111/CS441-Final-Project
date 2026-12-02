from importlib import import_module


def test_project_and_simulation_dependencies_are_importable() -> None:
    for module_name in ("cl1_sim", "brian2", "cleo", "cl"):
        assert import_module(module_name).__name__ == module_name
