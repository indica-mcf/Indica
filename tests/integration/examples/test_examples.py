import pytest

import indica.examples as examples
from indica.examples import __all__


@pytest.mark.network
def test_all_examples():
    for function_name in __all__:
        _ = getattr(examples, function_name)()
