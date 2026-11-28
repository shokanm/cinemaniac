"""E-11/E-12: попадание в кандидаты не равно ответу, контекст до API."""

import importlib

import pytest


@pytest.fixture
def epic_check():
    return importlib.import_module("epic_check")


@pytest.mark.parametrize("ids,expect,hit", [
    (["test-2"], {"must": ["test-1", "test-2"]}, True),
    (["test-3"], {"must": ["test-1", "test-2"]}, False),
    ([], {"must": ["test-1"]}, False),
    (["test-1"], {"no_match": True}, None),
    (["test-1"], {"forbid": ["test-2"]}, None),
])
def test_retrieval_hit_has_its_own_denominator(epic_check, ids, expect, hit):
    assert epic_check.candidate_hit(ids, expect) is hit


def test_candidate_hit_does_not_hide_failed_final_choice(epic_check):
    from check import evaluate

    expect = {"must": ["test-1"], "forbid": ["test-2"]}
    assert epic_check.candidate_hit(["test-1", "test-2"], expect) is True
    assert evaluate("ok", ["test-2"], expect) is False


@pytest.mark.parametrize("input_tokens,output_tokens,window,allowed", [
    (90, 10, 100, True), (91, 10, 100, False), (100, 1, 100, False),
])
def test_context_reserves_output_before_any_cloud_call(epic_check, input_tokens, output_tokens, window, allowed):
    if allowed:
        assert epic_check.ensure_context(input_tokens, output_tokens, window) is None
    else:
        with pytest.raises(ValueError):
            epic_check.ensure_context(input_tokens, output_tokens, window)
