"""Scheduling contracts: exclusive assignment, GPU gating and graceful drain."""
from scripts.collect_dynamic_dataset_parallel import dispatch
import threading,time


def test_parallel_unique_and_one_worker_per_gpu():
    lock=threading.Lock();running=set();seen=[];published=[];peak=[0]
    def execute(gpu,row):
        with lock:
            assert gpu not in running
            running.add(gpu);seen.append(row);peak[0]=max(peak[0],len(running))
        time.sleep(.01)
        with lock:running.remove(gpu)
        return row
    main=threading.get_ident()
    def complete(gpu,row):
        assert threading.get_ident()==main
        published.append(row)
    dispatch(list(range(20)),[0,1,2,3],execute,complete,lambda:False,lambda gpu:True,lambda *args:None)
    assert sorted(seen)==list(range(20))==sorted(published)
    assert peak[0]==4 and not running


def test_stop_drains_active_without_starting_pending():
    stopped=threading.Event();started=[];completed=[]
    def execute(gpu,row):
        time.sleep(.01);return row
    def complete(gpu,row):
        completed.append(row);stopped.set()
    dispatch(range(100),[0,1],execute,complete,stopped.is_set,lambda g:True,lambda g,r:started.append(r))
    assert sorted(started)==sorted(completed)==[0,1]


def test_low_memory_gpu_skipped():
    used=[]
    dispatch(range(5),[0,1],lambda g,r:r,lambda g,r:used.append(g),lambda:False,lambda g:g==1,lambda *args:None)
    assert used==[1]*5


def test_no_available_gpu_exits_without_assignment():
    import pytest
    with pytest.raises(RuntimeError,match='free memory'):
        dispatch(range(4),[0,1],lambda *args:None,lambda *args:None,lambda:False,lambda g:False,lambda *args:pytest.fail('assigned low-memory GPU'))
