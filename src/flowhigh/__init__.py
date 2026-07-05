__all__ = ["FlowHighSR"]


def __getattr__(name):
    if name == "FlowHighSR":
        from .flowhighsr import FlowHighSR

        return FlowHighSR
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
