"""Classical pixel classifiers (course chapter 7), chosen by name in configs/classifier/*.yaml."""

from __future__ import annotations

from omegaconf import OmegaConf

from hc18.utils.registry import Registry

CLASSIFIERS = Registry("classifier")


def _params(cfg) -> dict:
    return OmegaConf.to_container(cfg.params, resolve=True) if cfg.get("params") else {}


@CLASSIFIERS.register("lightgbm")
def lightgbm(cfg, seed: int, n_jobs: int):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(random_state=seed, n_jobs=n_jobs, **_params(cfg))


@CLASSIFIERS.register("random_forest")
def random_forest(cfg, seed: int, n_jobs: int):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **_params(cfg))


@CLASSIFIERS.register("extra_trees")
def extra_trees(cfg, seed: int, n_jobs: int):
    from sklearn.ensemble import ExtraTreesClassifier

    return ExtraTreesClassifier(random_state=seed, n_jobs=n_jobs, **_params(cfg))


def make_classifier(cfg, seed: int, n_jobs: int):
    return CLASSIFIERS.get(cfg.name)(cfg, seed, n_jobs)
