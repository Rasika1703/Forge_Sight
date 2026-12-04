"""RAG retrieval + tool-calling loop tests.

The Anthropic *transport* is replaced by ``ScriptedClient`` (no network/key in CI).
Everything downstream of it is real: the tool-use protocol handling, the Python tools,
and the tool_result payloads sent back. The tests assert on what the agent actually
did with the tool outputs, not on canned answers.
"""

import json
from types import SimpleNamespace as NS

import pytest

import audit_tools as at
import llm_auditor as la
from coco_utils import CocoBuilder


@pytest.fixture()
def env(tmp_path):
    b = CocoBuilder(["robot arm", "gripper", "robot base"], "rag test")
    for k in range(14):
        iid = b.add_image(f"img_{k}.jpg", 1000, 800)
        b.add_annotation(iid, 1, (10, 10, 400, 300))
        if k % 2 == 0:
            b.add_annotation(iid, 2, (50, 50, 60, 40))
        if k == 3:
            b.add_annotation(iid, 2, (5, 5, 4, 5))  # tiny gripper box
    p = tmp_path / "c.json"
    b.save(p)
    rows = [
        {"epoch": i + 1, "train_total": 5 - i * 0.5, "val_total": 5.2 - i * 0.4, "val_map50": 0.1 * i, "lr": 1e-3}
        for i in range(6)
    ]
    mp = tmp_path / "m.jsonl"
    mp.write_text("\n".join(json.dumps(r) for r in rows))
    ctx = at.AuditContext(p, mp)
    store = la.VectorStore(tmp_path / "store", la.HashingEmbedder())
    la.index_artifacts(p, mp, None, store)
    return ctx, store


def test_chunks_cover_all_sources(env):
    ctx, store = env
    chunks = la.build_chunks(ctx.coco, ctx.metrics)
    types = {c.metadata["type"] for c in chunks}
    assert types == {"summary", "category", "annotations", "metrics"}
    assert len({c.id for c in chunks}) == len(chunks)
    assert store.count() == len(chunks)
    assert sum(c.text.count("image ") for c in chunks if c.metadata["type"] == "annotations") >= 14


def test_hashing_embedder_deterministic_and_normalised():
    e = la.HashingEmbedder(256)
    a, b = e.embed(["gripper small box"])[0], e.embed(["gripper small box"])[0]
    assert a == b and abs(sum(x * x for x in a) - 1.0) < 1e-9


def test_retrieval_returns_relevant_chunk_types(env):
    _, store = env
    assert store.query("training loss per epoch val_mAP50", 3)[0].metadata["type"] == "metrics"
    assert store.query("category gripper annotations area", 3)[0].metadata["type"] in ("category", "annotations")
    assert store.query("image img_3.jpg bbox", 2)[0].id.startswith("images_")
    assert all(h.metadata["type"] == "metrics" for h in store.query("epoch", 5, chunk_type="metrics"))


def test_reindex_is_idempotent(env, tmp_path):
    ctx, store = env
    n = store.count()
    la.index_artifacts(ctx.coco_path, ctx.metrics_path, None, store)
    assert store.count() == n


def test_empty_store_raises(tmp_path):
    with pytest.raises(RuntimeError):
        la.VectorStore(tmp_path / "e", la.HashingEmbedder()).query("x")


# ---- scripted transport -------------------------------------------------------------------
class ScriptedClient:
    """Plays a fixed sequence of model turns; records every request it receives."""

    def __init__(self, turns):
        self.turns, self.requests = list(turns), []
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw, default=str)))
        return self.turns.pop(0)


def _tool_turn(*calls):
    return NS(
        stop_reason="tool_use",
        usage=NS(input_tokens=10, output_tokens=5),
        content=[NS(type="tool_use", id=f"tu_{i}", name=n, input=a) for i, (n, a) in enumerate(calls)],
    )


def _text_turn(t):
    return NS(stop_reason="end_turn", usage=NS(input_tokens=7, output_tokens=3), content=[NS(type="text", text=t)])


def test_agent_executes_real_tool_and_returns_output_to_model(env):
    ctx, store = env
    client = ScriptedClient([_tool_turn(("find_small_boxes", {"min_side_px": 8})), _text_turn("done")])
    res = la.AuditorAgent(client, store, ctx).ask("Any tiny boxes?")
    # the tool really ran on the dataset: exactly one box (4x5 px) is flagged
    assert [t.name for t in res.tool_calls] == ["find_small_boxes"]
    assert res.tool_calls[0].output["n_flagged"] == 1
    assert res.tool_calls[0].output["smallest_examples"][0]["bbox"] == [5, 5, 4, 5]
    # second request carried the assistant tool_use and the real tool_result back to the model
    msgs = client.requests[1]["messages"]
    assert msgs[1]["role"] == "assistant" and msgs[1]["content"][0]["type"] == "tool_use"
    result_block = msgs[2]["content"][0]
    assert result_block["type"] == "tool_result" and result_block["tool_use_id"] == "tu_0"
    assert json.loads(result_block["content"])["n_flagged"] == 1
    # tools + system + evidence were provided on the first request
    first = client.requests[0]
    assert {t["name"] for t in first["tools"]} == set(at.TOOLS) and "RETRIEVED EVIDENCE" in first["messages"][0][
        "content"
    ]
    assert res.answer == "done" and res.steps == 2 and res.usage == {"input_tokens": 17, "output_tokens": 8}


def test_two_distinct_tool_scenarios_and_parallel_calls(env):
    ctx, store = env
    c1 = ScriptedClient([_tool_turn(("analyze_class_imbalance", {})), _text_turn("a")])
    c2 = ScriptedClient(
        [
            _tool_turn(("analyze_training_metrics", {}), ("compute_bbox_area_stats", {"category": "gripper"})),
            _text_turn("b"),
        ]
    )
    r1 = la.AuditorAgent(c1, store, ctx).ask("imbalance?")
    r2 = la.AuditorAgent(c2, store, ctx).ask("training + areas?")
    assert r1.tool_calls[0].output["per_class"]["robot arm"]["count"] == 14
    assert r1.tool_calls[0].output["classes_with_zero_annotations"] == ["robot base"]
    assert [t.name for t in r2.tool_calls] == ["analyze_training_metrics", "compute_bbox_area_stats"]
    assert r2.tool_calls[0].output["best_val_loss"]["epoch"] == 6
    assert len(c2.requests[1]["messages"][2]["content"]) == 2  # both results returned in one user turn


def test_unknown_tool_and_errors_are_returned_as_error_results(env):
    ctx, store = env
    client = ScriptedClient([_tool_turn(("delete_everything", {})), _text_turn("ok")])
    res = la.AuditorAgent(client, store, ctx).ask("q")
    assert res.tool_calls[0].is_error
    assert client.requests[1]["messages"][2]["content"][0]["is_error"] is True


def test_step_limit_prevents_infinite_loop(env):
    ctx, store = env
    client = ScriptedClient([_tool_turn(("analyze_class_imbalance", {}))] * 3)
    res = la.AuditorAgent(client, store, ctx, max_steps=3).ask("q")
    assert "maximum" in res.answer and len(res.tool_calls) == 3


def test_render_separates_the_three_sections(env):
    ctx, store = env
    res = la.AuditorAgent(
        ScriptedClient([_tool_turn(("analyze_class_imbalance", {})), _text_turn("explanation text")]), store, ctx
    ).ask("q")
    out = res.render()
    i1, i2, i3 = (
        out.index("[1] RETRIEVED EVIDENCE"),
        out.index("[2] CALCULATED RESULTS"),
        out.index("[3] LLM EXPLANATION"),
    )
    assert i1 < i2 < i3 and "explanation text" in out[i3:] and "analyze_class_imbalance" in out[i2:i3]


def test_missing_api_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(la.AuditorConfigError, match="ANTHROPIC_API_KEY"):
        la.make_client()


def test_cli_report_needs_no_key(env, capsys, monkeypatch):
    ctx, _ = env
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert la.main(["--coco", str(ctx.coco_path), "--metrics", str(ctx.metrics_path), "report"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["find_small_boxes"]["n_flagged"] == 1 and "analyze_training_metrics" in out


def test_cli_ask_without_key_exits_2(env, tmp_path, monkeypatch, capsys):
    ctx, _ = env
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    rc = la.main(["--coco", str(ctx.coco_path), "--store", str(tmp_path / "s2"), "ask", "hi"])
    assert rc == 2 and "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_agent_with_real_anthropic_sdk_over_mock_http(env):
    """Real SDK (request serialisation + response parsing); only the HTTP transport is local."""
    import anthropic
    import httpx

    ctx, store = env
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        base = {
            "id": "msg_x",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "stop_sequence": None,
            "usage": {"input_tokens": 11, "output_tokens": 4},
        }
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={
                    **base,
                    "stop_reason": "tool_use",
                    "content": [
                        {"type": "text", "text": "Checking."},
                        {"type": "tool_use", "id": "toolu_1", "name": "analyze_class_imbalance", "input": {}},
                    ],
                },
            )
        return httpx.Response(
            200, json={**base, "stop_reason": "end_turn", "content": [{"type": "text", "text": "final"}]}
        )

    client = anthropic.Anthropic(api_key="test-key", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    res = la.AuditorAgent(client, store, ctx, model="some-model").ask("class balance?")
    assert [p for p, _ in seen] == ["/v1/messages", "/v1/messages"]
    assert seen[0][1]["tools"][0]["input_schema"]["type"] == "object" and seen[0][1]["system"].startswith(
        "You are a data-quality auditor"
    )
    tool_result = seen[1][1]["messages"][2]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "toolu_1"
    assert json.loads(tool_result["content"])["total_annotations"] == ctx.coco["annotations"].__len__()
    assert seen[1][1]["messages"][1]["content"][0] == {"type": "text", "text": "Checking."}
    assert (
        res.answer == "final"
        and res.tool_calls[0].name == "analyze_class_imbalance"
        and res.usage["input_tokens"] == 22
    )
