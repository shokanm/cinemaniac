"""E-45–E-47: переносимость отбора, без весов, сети и настоящего API."""

import importlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from conftest import StubClient, payload


@pytest.fixture
def retrieval():
    return importlib.import_module('retrieval')


@pytest.fixture
def catalog(films):
    descriptions = ['family parents children home', 'astronauts space stars planet', 'court jury trial justice']
    return [{**films[0], 'id': f'portable-{i}', 'title': f'Example {i}', 'description': text}
            for i,text in enumerate(descriptions)]


@pytest.mark.parametrize('query,number', [('семья',0),('отбасы',0),('family',0),
                                        ('космос',1),('ғарыш',1),('space',1),
                                        ('суд',2),('сот',2),('court',2)])
def test_lexical_multilingual_terms_rank_content(retrieval,catalog,query,number):
    original=deepcopy(catalog)
    assert retrieval.lexical_ranked_ids(query,catalog,1)==[catalog[number]['id']]
    assert catalog==original and not Path('calls.jsonl').exists()


def test_lexical_uses_new_passed_text_and_stable_ties(retrieval,catalog):
    assert retrieval.lexical_ranked_ids('space',catalog,1)==['portable-1']
    changed=deepcopy(catalog)
    changed[0]['description'],changed[1]['description']=changed[1]['description'],changed[0]['description']
    assert retrieval.lexical_ranked_ids('space',changed,1)==['portable-0']
    tied=[{**catalog[0],'id':i} for i in range(40)]
    assert retrieval.lexical_ranked_ids('family',tied,100)==list(range(30))
    assert retrieval.lexical_ranked_ids('unseenword',tied,2)==[0,1]


@pytest.mark.parametrize('k',[-1,True,1.5,'3'])
def test_lexical_rejects_invalid_limit(retrieval,catalog,k):
    with pytest.raises(ValueError):
        retrieval.lexical_ranked_ids('family',catalog,k)


def test_lexical_handles_empty_inputs(retrieval,catalog):
    assert retrieval.lexical_ranked_ids('family',[],30)==[]
    assert retrieval.lexical_ranked_ids('family',catalog,0)==[]
    empty=[{**film,'title':'','description':''} for film in catalog]
    assert retrieval.lexical_ranked_ids('',empty,2)==['portable-0','portable-1']


def test_fallback_is_only_for_unavailable_resources(retrieval,catalog,monkeypatch):
    def missing(texts):
        raise retrieval.EncoderUnavailable('optional resource absent')
    monkeypatch.setattr(retrieval,'encode_texts',missing)
    assert retrieval.ranked_ids('отбасы',catalog,1)==['portable-0']
    def broken(texts):
        raise RuntimeError('prepared index damaged')
    monkeypatch.setattr(retrieval,'encode_texts',broken)
    with pytest.raises(RuntimeError,match='prepared index damaged'):
        retrieval.ranked_ids('отбасы',catalog,1)


def test_prepared_vector_backend_remains_preferred(retrieval,catalog,monkeypatch):
    seen=[]
    def encode(texts):
        seen.extend(texts)
        return [[1,0],[0,1],[0,1],[1,0]]
    monkeypatch.setattr(retrieval,'encode_texts',encode)
    assert retrieval.ranked_ids('семья',catalog,1)==['portable-2']
    assert seen[0]=='query: семья' and all(t.startswith('passage: ') for t in seen[1:])


def test_candidates_without_weights_still_apply_filters(kino,retrieval,catalog,monkeypatch,tmp_path):
    monkeypatch.setattr(retrieval,'MODEL_PATH',tmp_path/'absent-weights')
    retrieval._encoder.cache_clear()
    restricted=[{**catalog[0],'minutes':140},{**catalog[1],'languages':['английский']},catalog[2]]
    try:
        assert kino.candidates('на казахском до 90 минут',restricted)==['portable-2']
    finally:
        retrieval._encoder.cache_clear()
    assert not Path('calls.jsonl').exists()


def test_pick_big_without_weights_keeps_atomic_validation(kino,retrieval,catalog,monkeypatch,tmp_path,capsys):
    monkeypatch.setattr(retrieval,'MODEL_PATH',tmp_path/'absent-weights')
    retrieval._encoder.cache_clear()
    client=StubClient(payload('portable-0','alien'))
    try:
        assert kino.pick_big(client,'passed-model','отбасы',catalog)==('invalid',[])
    finally:
        retrieval._encoder.cache_clear()
    assert len(client.calls)==1
    output=capsys.readouterr().out
    assert all(film['title'] not in output for film in catalog)
    assert json.loads(Path('calls.jsonl').read_text())['rejected']==['alien']


def test_clean_copy_runs_with_only_base_dependencies(tmp_path,catalog):
    root=Path(__file__).resolve().parents[1]
    copy=tmp_path/'clean'
    copy.mkdir()
    for name in ('kino.py','retrieval.py','config.py','api_limits.py'):
        (copy/name).write_bytes((root/name).read_bytes())
    (copy/'input.json').write_text(json.dumps(catalog))
    script='''
import builtins,json,socket,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
def forbidden(*args,**kwargs):
    raise AssertionError('network or client used')
socket.socket.connect=forbidden
socket.create_connection=forbidden
import openai
openai.OpenAI=forbidden
original=builtins.__import__
def guarded(name,*args,**kwargs):
    if name.split('.')[0] in {'sentence_transformers','torch','transformers'}:
        raise ImportError('optional package absent')
    return original(name,*args,**kwargs)
builtins.__import__=guarded
import kino
films=json.loads(Path('input.json').read_text())
print(json.dumps(kino.candidates('ғарыш',films,1)))
'''
    done=subprocess.run([sys.executable,'-I','-c',script,str(copy)],cwd=copy,
                        text=True,capture_output=True,timeout=20)
    assert done.returncode==0,done.stderr
    assert json.loads(done.stdout)==['portable-1']
    assert not (copy/'calls.jsonl').exists()
