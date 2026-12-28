"""
Tests for function-name resolution in decompiled output.
Backlog #4 (Naming & Comments): the function header should carry a readable
workspace-resolved name, not a bare func_<va> fallback, and that name should be
cleaned of Vivisect module/plt_ prefixes consistently with call targets.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest
from dec_engine.dec_impl.output.pretty import clean_func_name


class TestCleanFuncName:
    @pytest.mark.parametrize("raw,expected", [
        # PLT stub: module prefix + plt_ tag stripped
        ("true.plt___cxa_finalize", "__cxa_finalize"),
        ("sh.plt_getuid", "getuid"),
        # plain module prefix stripped
        ("true.init_function", "init_function"),
        ("true.main", "main"),
        # no prefix / no tag
        ("main", "main"),
        ("_start", "_start"),
        # our own synthetic fallback preserved
        ("func_2002240", "func_2002240"),
        # multi-dot module prefix
        ("libc.so.plt_printf", "printf"),
        ("a.b.c.main", "main"),
    ])
    def test_clean(self, raw, expected):
        assert clean_func_name(raw) == expected

    def test_empty(self):
        assert clean_func_name("") == ""
