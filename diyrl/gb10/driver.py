"""Use the upstream single-Spark training loop with DIYRL's actor class."""

from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from .actor import SparkActor


def main():
    path = Path(__file__).resolve().parents[2] / "upstream/slime/train.py"
    spec = spec_from_file_location("_diyrl_slime_train", path)
    driver = module_from_spec(spec)
    spec.loader.exec_module(driver)
    # This binding is private to the isolated entry module.
    driver.create_training_models = partial(driver.create_training_models, actor_cls=SparkActor)
    from diyrl.long_context.online import configure

    args = driver.parse_args()
    configure(args)
    driver.train(args)


if __name__ == "__main__":
    main()
