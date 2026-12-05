import pytest
import torch


@pytest.fixture(autouse=True)
def _cpu_threads():
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
