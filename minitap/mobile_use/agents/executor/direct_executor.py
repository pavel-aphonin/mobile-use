"""
Direct Executor: bypasses the LLM call by parsing Cortex's structured_decisions
JSON directly into tool calls. This eliminates one LLM invocation per step.

When enabled (via MOBILE_USE_DIRECT_EXECUTOR=true or by default), the executor
parses the JSON action list from cortex and constructs an AIMessage with
tool_calls, skipping the LLM entirely. Falls back to the original LLM-based
executor if parsing fails.
"""

import json
import uuid
from pathlib import Path

from jinja2 import Template
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_vertexai.chat_models import ChatVertexAI

from minitap.mobile_use.constants import EXECUTOR_MESSAGES_KEY
from minitap.mobile_use.context import MobileUseContext
from minitap.mobile_use.graph.state import State
from minitap.mobile_use.services.llm import get_llm, invoke_llm_with_timeout_message, with_fallback
from minitap.mobile_use.tools.index import (
    EXECUTOR_WRAPPERS_TOOLS,
    VIDEO_RECORDING_WRAPPERS,
    get_tools_from_wrappers,
)
from minitap.mobile_use.utils.decorators import wrap_with_callbacks
from minitap.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

# Maps cortex action names to tool function names
ACTION_TO_TOOL = {
    "tap": "tap",
    "long_press": "long_press_on",
    "long_press_on": "long_press_on",
    "swipe": "swipe",
    "input_text": "focus_and_input_text",
    "focus_and_input_text": "focus_and_input_text",
    "clear_text": "focus_and_clear_text",
    "focus_and_clear_text": "focus_and_clear_text",
    "erase_one_char": "erase_one_char",
    "back": "back",
    "launch_app": "launch_app",
    "stop_app": "stop_app",
    "open_link": "open_link",
    "press_key": "press_key",
    "wait": "wait_for_delay",
    "wait_for_delay": "wait_for_delay",
    "save_note": "save_note",
    "read_note": "read_note",
    "list_notes": "list_notes",
    "start_video_recording": "start_video_recording",
    "stop_video_recording": "stop_video_recording",
}


def _parse_decisions_to_tool_calls(
    structured_decisions: str,
    cortex_thought: str | None = None,
) -> list[dict] | None:
    """
    Parse cortex structured_decisions JSON into a list of tool_call dicts
    compatible with LangChain's AIMessage.tool_calls format.

    Returns None if parsing fails (caller should fall back to LLM executor).
    """
    try:
        decisions = json.loads(structured_decisions)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Direct executor: failed to parse structured_decisions as JSON")
        return None

    if not isinstance(decisions, list):
        # Sometimes cortex wraps in an object
        if isinstance(decisions, dict) and "actions" in decisions:
            decisions = decisions["actions"]
        elif isinstance(decisions, dict) and "action" in decisions:
            decisions = [decisions]
        else:
            logger.warning(f"Direct executor: unexpected decisions format: {type(decisions)}")
            return None

    tool_calls = []
    for decision in decisions:
        if not isinstance(decision, dict):
            logger.warning(f"Direct executor: skipping non-dict decision: {decision}")
            continue

        action = decision.get("action")
        if not action:
            logger.warning(f"Direct executor: decision missing 'action': {decision}")
            continue

        tool_name = ACTION_TO_TOOL.get(action)
        if not tool_name:
            logger.warning(f"Direct executor: unknown action '{action}', falling back to LLM")
            return None  # Fall back to LLM for unknown actions

        # Build tool arguments from the decision
        args = {}

        # agent_thought is required by all tools
        reason = decision.get("reason", decision.get("thought", ""))
        args["agent_thought"] = reason or cortex_thought or f"Executing {action}"

        # Copy target if present (for tap, input, clear, long_press, etc.)
        if "target" in decision:
            args["target"] = decision["target"]

        # Copy action-specific fields
        if action in ("input_text", "focus_and_input_text") and "text" in decision:
            args["text"] = decision["text"]
        if action in ("swipe",):
            for key in ("direction", "start_x", "start_y", "end_x", "end_y",
                        "percent", "duration", "start_x_percent", "start_y_percent",
                        "end_x_percent", "end_y_percent"):
                if key in decision:
                    args[key] = decision[key]
        if action in ("launch_app",) and "app_name" in decision:
            args["app_name"] = decision["app_name"]
        if action in ("stop_app",) and "package_name" in decision:
            args["package_name"] = decision["package_name"]
        if action in ("open_link",) and "url" in decision:
            args["url"] = decision["url"]
        if action in ("press_key",) and "key" in decision:
            args["key"] = decision["key"]
        if action in ("wait", "wait_for_delay") and "seconds" in decision:
            args["seconds"] = decision["seconds"]
        if action in ("save_note",):
            if "key" in decision:
                args["key"] = decision["key"]
            if "value" in decision:
                args["value"] = decision["value"]
        if action in ("read_note",) and "key" in decision:
            args["key"] = decision["key"]
        if action in ("erase_one_char",):
            if "target" not in args and "target" not in decision:
                # erase_one_char might not need a target
                pass

        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "name": tool_name,
            "args": args,
        })

    if not tool_calls:
        logger.warning("Direct executor: no tool calls generated from decisions")
        return None

    return tool_calls


class DirectExecutorNode:
    """
    Executor that parses cortex decisions directly into tool calls,
    bypassing the LLM. Falls back to LLM-based execution on parse failure.
    """

    def __init__(self, ctx: MobileUseContext):
        self.ctx = ctx

    @wrap_with_callbacks(
        before=lambda: logger.info("Starting Direct Executor Agent..."),
        on_success=lambda _: logger.success("Direct Executor Agent"),
        on_failure=lambda _: logger.error("Direct Executor Agent"),
    )
    async def __call__(self, state: State):
        structured_decisions = state.structured_decisions
        if not structured_decisions:
            logger.warning("No structured decisions found.")
            return await state.asanitize_update(
                ctx=self.ctx,
                update={
                    "agents_thoughts": [
                        "No structured decisions found, I cannot execute anything."
                    ],
                },
                agent="executor",
            )

        # Try direct parsing first
        cortex_thought = state.cortex_last_thought or (
            state.agents_thoughts[-1] if state.agents_thoughts else None
        )
        tool_calls = _parse_decisions_to_tool_calls(structured_decisions, cortex_thought)

        if tool_calls is not None:
            logger.info(
                f"Direct executor: parsed {len(tool_calls)} tool calls without LLM"
            )
            # Construct AIMessage with tool_calls directly
            ai_message = AIMessage(
                content=cortex_thought or "Executing decisions",
                tool_calls=tool_calls,
            )
            return await state.asanitize_update(
                ctx=self.ctx,
                update={
                    "cortex_last_thought": cortex_thought,
                    EXECUTOR_MESSAGES_KEY: [ai_message],
                },
                agent="executor",
            )

        # Fallback to LLM-based executor
        logger.warning("Direct executor: falling back to LLM-based executor")
        return await self._llm_fallback(state, structured_decisions, cortex_thought)

    async def _llm_fallback(
        self, state: State, structured_decisions: str, cortex_thought: str | None
    ):
        """Original LLM-based executor logic as fallback."""
        system_message = Template(
            Path(__file__).parent.joinpath("executor.md").read_text(encoding="utf-8")
        ).render(platform=self.ctx.device.mobile_platform.value)
        cortex_last_thought = cortex_thought or (
            state.agents_thoughts[-1] if state.agents_thoughts else ""
        )
        messages = [
            SystemMessage(content=system_message),
            HumanMessage(content=cortex_last_thought),
            HumanMessage(content=structured_decisions),
            *state.executor_messages,
        ]

        llm = get_llm(ctx=self.ctx, name="executor")
        llm_fallback = get_llm(ctx=self.ctx, name="executor", use_fallback=True)

        executor_wrappers = list(EXECUTOR_WRAPPERS_TOOLS)
        if self.ctx.video_recording_enabled:
            executor_wrappers.extend(VIDEO_RECORDING_WRAPPERS)

        llm_bind_tools_kwargs: dict = {
            "tools": get_tools_from_wrappers(self.ctx, executor_wrappers),
        }

        if not isinstance(llm, ChatGoogleGenerativeAI | ChatVertexAI):
            llm_bind_tools_kwargs["parallel_tool_calls"] = True

        llm = llm.bind_tools(**llm_bind_tools_kwargs)
        llm_fallback = llm_fallback.bind_tools(**llm_bind_tools_kwargs)
        response = await with_fallback(
            main_call=lambda: invoke_llm_with_timeout_message(llm.ainvoke(messages)),
            fallback_call=lambda: invoke_llm_with_timeout_message(
                llm_fallback.ainvoke(messages)
            ),
        )
        return await state.asanitize_update(
            ctx=self.ctx,
            update={
                "cortex_last_thought": cortex_last_thought,
                EXECUTOR_MESSAGES_KEY: [response],
            },
            agent="executor",
        )
