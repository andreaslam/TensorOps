"""Which devices the tests can use here."""

import pytest
from tensorops.tensorops_core import devices

needs_metal = pytest.mark.skipif("metal" not in devices(), reason="needs a Metal GPU")
DEVICES = ["cpu", pytest.param("metal", marks=needs_metal)]
