"""E-48–E-50: вымышленные журналы только в tmp_path pytest."""

import hashlib
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def merger():
    return importlib.import_module('journal_merge')


def record(number=1,**changes):
    return {'time':'2026-11-29T10:00:00+00:00','model':'recorded-model','request':'<каталог>["x"]</каталог><запрос>қазақша</запрос>',
            'outcome':'invalid','request_id':f'recorded-{number}','step':'choice','mode':'full_catalog',
            'rejected':['alien'],'usage':{'prompt_tokens':200000,'completion_tokens':20},**changes}


def encode(rows):
    return ''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def journals(tmp_path):
    destination,source=tmp_path/'calls.jsonl',tmp_path/'source.jsonl'
    prefix=b'{"model":"old-model","request":"old","outcome":"ok"}\n'
    destination.write_bytes(prefix)
    source.write_bytes(encode([record(1),record(2)]))
    return destination,source,prefix


def test_import_is_inactive(monkeypatch):
    def forbidden(*args,**kwargs):
        pytest.fail('Import accessed journal')
    with monkeypatch.context() as patch:
        patch.setattr(Path,'read_bytes',forbidden)
        patch.setattr(Path,'read_text',forbidden)
        module=importlib.import_module('journal_merge')
        importlib.reload(module)
    assert not Path('calls.jsonl').exists()


def test_append_preserves_old_prefix_source_and_all_record_fields(merger,journals):
    destination,source,prefix=journals
    original=source.read_bytes()
    report=merger.append_verified_journal(destination,source,expected_sha256=digest(original))
    assert destination.read_bytes()==prefix+original
    assert source.read_bytes()==original
    assert (report['source_rows'],report['appended'],report['skipped'])==(2,2,0)
    assert report['before_sha256']==digest(prefix)
    assert report['after_sha256']==digest(prefix+original)
    assert json.loads(destination.read_text().splitlines()[1])==record(1)


def test_repeated_append_is_idempotent_without_replacement(merger,journals,monkeypatch):
    destination,source,_=journals
    fingerprint=digest(source.read_bytes())
    merger.append_verified_journal(destination,source,expected_sha256=fingerprint)
    original=destination.read_bytes()
    def forbidden(*args,**kwargs):
        pytest.fail('Idempotent append replaced destination')
    monkeypatch.setattr(merger.os,'replace',forbidden)
    report=merger.append_verified_journal(destination,source,expected_sha256=fingerprint)
    assert destination.read_bytes()==original
    assert (report['appended'],report['skipped'])==(0,2)


def test_existing_duplicate_is_skipped_and_new_row_appended(merger,journals):
    destination,source,prefix=journals
    destination.write_bytes(prefix+encode([record(1)]))
    report=merger.append_verified_journal(destination,source,expected_sha256=digest(source.read_bytes()))
    assert report['appended']==report['skipped']==1
    assert destination.read_bytes()==prefix+source.read_bytes()


@pytest.mark.parametrize('kind',['hash','bad_json','missing_field','wrong_mode','wrong_step','duplicate_source','conflict','bad_destination'])
def test_invalid_whole_operation_changes_neither_file(merger,journals,kind):
    destination,source,prefix=journals
    if kind=='bad_json':
        source.write_bytes(encode([record()])+b'broken\n')
    elif kind=='missing_field':
        row=record();del row['request_id']
        source.write_bytes(encode([record(2),row]))
    elif kind=='wrong_mode':
        source.write_bytes(encode([record(mode='candidates')]))
    elif kind=='wrong_step':
        source.write_bytes(encode([record(step='filters')]))
    elif kind=='duplicate_source':
        source.write_bytes(encode([record(),record()]))
    elif kind=='conflict':
        destination.write_bytes(prefix+encode([record(outcome='no_match')]))
    elif kind=='bad_destination':
        destination.write_bytes(prefix+b'broken\n')
    before,original=destination.read_bytes(),source.read_bytes()
    expected='0'*64 if kind=='hash' else digest(original)
    with pytest.raises(ValueError):
        merger.append_verified_journal(destination,source,expected_sha256=expected)
    assert destination.read_bytes()==before and source.read_bytes()==original


def test_different_steps_of_same_request_do_not_conflict(merger,journals):
    destination,source,prefix=journals
    destination.write_bytes(prefix+encode([record(step='filters',mode='other')]))
    before=destination.read_bytes()
    report=merger.append_verified_journal(destination,source,expected_sha256=digest(source.read_bytes()))
    assert report['appended']==2 and destination.read_bytes()==before+source.read_bytes()


def test_atomic_replace_failure_preserves_both_files_and_cleans_temporary(merger,journals,monkeypatch):
    destination,source,prefix=journals
    old_files=set(destination.parent.iterdir())
    original=source.read_bytes()
    def failure(*args,**kwargs):
        raise OSError('unit replace failure')
    monkeypatch.setattr(merger.os,'replace',failure)
    with pytest.raises(OSError):
        merger.append_verified_journal(destination,source,expected_sha256=digest(original))
    assert destination.read_bytes()==prefix and source.read_bytes()==original
    assert set(destination.parent.iterdir())==old_files


def test_same_file_is_rejected(merger,journals):
    _,source,_=journals
    before=source.read_bytes()
    with pytest.raises(ValueError):
        merger.append_verified_journal(source,source,expected_sha256=digest(before))
    assert source.read_bytes()==before
