import json

from eval_search.scoredKeywordMatchEval import ScoredKeywordMatchEval


def test_offline_recall_uses_coarse_filter_and_returns_nodes(tmp_path):
    nodes = [{"text": "red planet Mars"}, {"text": "Mars mission"}]
    (tmp_path / "parsed_files.json").write_text(json.dumps(nodes))
    evaluator = ScoredKeywordMatchEval({}, tmp_path)
    hits = evaluator.find_gold_from_offline(
        ["mars"], query="Which body?", coarse_keywords=["planet"], return_results=True
    )
    assert [hit["node"]["text"] for hit in hits] == ["redplanetMars"]
    assert not evaluator.find_gold_from_offline(
        ["mission"], query="Mars", coarse_keywords=["planet"], return_results=True
    )


def test_offline_hit_is_not_triggered_by_a_query_character(tmp_path):
    (tmp_path / "parsed_files.json").write_text(json.dumps([{"text": "Mars mission"}]))
    records = [{
        "query": "Mars",
        "fine_keywords": ["mission"],
        "coarse_keywords": ["planet"],
        "recall_results": {"source_nodes": []},
    }]
    (tmp_path / "recall_results.json").write_text(json.dumps(records))
    ScoredKeywordMatchEval({}, tmp_path).process(tmp_path, tmp_path)
    report = json.loads((tmp_path / "eval_results_detail.json").read_text())
    assert report[0]["eval_results"]["hit_by"] == "no_hit"
