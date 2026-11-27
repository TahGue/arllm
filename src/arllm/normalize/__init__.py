"""Normalizer: Unicode cleanup, tatweel, diacritic order, script modes (MEGA_PLAN P0.2)."""

from arllm.normalize.normalizer import ScriptMode, normalize, search_key, strip_tashkeel

__all__ = ["ScriptMode", "normalize", "search_key", "strip_tashkeel"]
