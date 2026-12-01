"""
Helpers for tests that need remote services
"""
import functools
import socket

import pytest


@functools.lru_cache(maxsize = None)
def bayestar_web_available(timeout = 10):
    """
    Check whether the Bayestar web query server can be reached
    """
    try:
        socket.create_connection(("argonaut.skymaps.info", 80), timeout = timeout).close()
    except OSError:
        return False
    return True


BAYESTAR_WEB_REASON = "Bayestar web query server (argonaut.skymaps.info) is not reachable"

requires_bayestar_web = pytest.mark.skipif(not bayestar_web_available(), 
    reason = BAYESTAR_WEB_REASON)
