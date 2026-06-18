from __future__ import annotations

from typing import Literal

from langgraph.graph import StateGraph, END, START
from langgraph.graph.state import CompiledStateGraph

from api.models import PipelineState
from api import jobs as job_db
from api.models import JobStatus

from agents.research import run_research_agent
from agents.strategy import run_strategy_agent
from agents.prompt_gen import run_prompt_gen_agent
from agents.critic import run_critic_agent
from pipelines.image_gen import run_image_generation
from pipelines.video_gen import run_video_generation


def _make_node(fn, step_name: str, job_id_attr: str = "job_id"):
    async def node(state: dict) -> dict:
        pipeline_state = PipelineState(**state)
        jid = pipeline_state.job_id
        try:
            await job_db.update_job(jid, progress_step=step_name)
        except Exception:
            pass
        result_state = await fn(pipeline_state)
        return result_state.model_dump()

    node.__name__ = fn.__name__
    return node


async def _parallel_gen_node(state: dict) -> dict:
    pipeline_state = PipelineState(**state)
    jid = pipeline_state.job_id

    try:
        await job_db.update_job(jid, progress_step="generating_assets")
    except Exception:
        pass

    image_state = await run_image_generation(pipeline_state)
    pipeline_state.image_paths = image_state.image_paths
    if image_state.error and not pipeline_state.error:
        pipeline_state.error = image_state.error

    pipeline_state_with_images = PipelineState(**pipeline_state.model_dump())
    video_state = await run_video_generation(pipeline_state_with_images)
    pipeline_state.video_paths = video_state.video_paths
    if video_state.error and not pipeline_state.error:
        pipeline_state.error = video_state.error

    return pipeline_state.model_dump()

def _should_regenerate(state: dict) -> Literal["regenerate", "finish"]:
    ps = PipelineState(**state)

    if ps.error:
        return "finish"

    if ps.completed:
        return "finish"

    failed_assets = [s for s in ps.critic_scores if not s.passed]
    if failed_assets and ps.regeneration_count < 2:
        return "regenerate"

    return "finish"


def _build_graph() -> CompiledStateGraph:
    graph = StateGraph(dict)

    graph.add_node("research", _make_node(run_research_agent, "researching_product"))
    graph.add_node("strategy", _make_node(run_strategy_agent, "building_strategy"))
    graph.add_node("prompt_gen", _make_node(run_prompt_gen_agent, "generating_prompts"))
    graph.add_node("asset_gen", _parallel_gen_node)
    graph.add_node("critic", _make_node(run_critic_agent, "evaluating_assets"))

    graph.add_edge(START, "research")
    graph.add_edge("research", "strategy")
    graph.add_edge("strategy", "prompt_gen")
    graph.add_edge("prompt_gen", "asset_gen")
    graph.add_edge("asset_gen", "critic")

    graph.add_conditional_edges(
        "critic",
        _should_regenerate,
        {
            "regenerate": "prompt_gen",
            "finish": END,
        },
    )

    return graph.compile()

_graph: CompiledStateGraph | None = None

def _get_graph() -> CompiledStateGraph:
    global _graph
    if _graph is None:
        _graph = _build_graph()
    return _graph

async def run_pipeline(job_id: str, url: str) -> PipelineState:
    initial_state = PipelineState(job_id=job_id, url=url)
    graph = _get_graph()
    final_state_dict = await graph.ainvoke(initial_state.model_dump())
    return PipelineState(**final_state_dict)
