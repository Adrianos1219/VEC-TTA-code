__all__ = ["VECTTA"]


def __getattr__(name):
    if name == "VECTTA":
        from .method import VECTTA

        return VECTTA
    raise AttributeError(name)
