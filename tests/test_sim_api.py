"""Contract tests: malformed chunks must not cause partial movement."""
from types import SimpleNamespace
import numpy as np
import pytest
from vision_arm import Action, LiberoSim
from vision_arm.sim import validate_action


class RecordingSim:
    execute = LiberoSim.execute
    repeat = LiberoSim.repeat

    def __init__(self, done_at=None):
        self.actions = []
        self.done_at = done_at

    def step(self, action):
        self.actions.append(action)
        return SimpleNamespace(done=len(self.actions) == self.done_at)


@pytest.mark.parametrize('bad', [np.zeros(6), np.zeros((1, 7)), [0]*6+[np.nan], [0]*6+[np.inf], [1.01]*7])
def test_invalid_action(bad):
    with pytest.raises(ValueError):
        validate_action(bad)


def test_bad_chunk_does_not_move():
    sim = RecordingSim()
    chunk = np.zeros((2, 7))
    chunk[1, 0] = np.nan
    with pytest.raises(ValueError):
        sim.execute(chunk, max_steps=1)
    assert not sim.actions


def test_prefix_and_done():
    sim = RecordingSim(done_at=2)
    assert len(sim.execute(np.zeros((4, 7)))) == 2
    sim = RecordingSim()
    assert len(sim.execute(np.zeros((4, 7)), max_steps=1)) == 1
    assert len(sim.actions) == 1


def test_repeat_and_invalid_limits():
    sim = RecordingSim()
    sim.repeat(Action.open_gripper(), steps=3)
    np.testing.assert_array_equal(sim.actions, [[0]*6+[-1]]*3)
    for count in [0, -1, 1.5, True]:
        with pytest.raises(ValueError):
            sim.repeat(Action.idle(), steps=count)
