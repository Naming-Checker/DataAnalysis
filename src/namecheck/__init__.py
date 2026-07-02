from namecheck import _winenc

# Loading pyarrow BEFORE transformers/torch ever get imported:
# with transformers 4.57 / pyarrow 24 on Windows, importing transformers first
# makes the next parquet read die with an access violation
try:
    import pyarrow.parquet  # noqa: F401,E402
except ImportError:  # minimal installs without the index stack still work
    pass


def __getattr__(name):
    if name in ("NamingChecker", "Match", "CompareResult"):
        from namecheck import api

        return getattr(api, name)
    raise AttributeError(f"module 'namecheck' has no attribute {name!r}")
