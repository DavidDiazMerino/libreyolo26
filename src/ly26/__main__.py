"""Train a model from a config file.

    python -m ly26 configs/det/m.yaml init_ckpt=LibreYOLO26m-obj365.pt batch=16

Any setting of the config can be changed with key=value. For several GPUs, start it with torchrun:

    torchrun --nproc_per_node=4 -m ly26 configs/det/m.yaml init_ckpt=LibreYOLO26m-obj365.pt
"""
import sys

from ly26.config import config_to_cli_args, load_config, read_config


def flag(change: str) -> list[str]:
    key, value = change.split("=", 1)
    name = key.strip().replace("_", "-")
    return {"true": [f"--{name}"], "false": [f"--no-{name}"]}.get(value.lower(), [f"--{name}", value])


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    path, *changes = sys.argv[1:]
    if read_config(path).get("task") == "cls":
        from ly26.tasks.train_cls import main as train

        train(["--config", path, *(part for change in changes for part in flag(change))])
    else:
        from ly26.core import main as train

        sys.argv = ["ly26", *config_to_cli_args(load_config(path, changes))]
        train()


if __name__ == "__main__":
    main()
