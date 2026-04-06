# Mobile-Use Performance Optimization Guide

Optimizations for running mobile-use with local LLM models (LM Studio) on Apple Silicon.

**Target hardware:** MacBook Pro M4 Pro, 96 GB RAM
**Target model:** Qwen3-VL-32B-Instruct (MLX) via LM Studio
**iOS simulator:** iPhone 17 Pro Max via `idb_companion`

---

## What Changed

### 1. Direct Executor (eliminates 1 LLM call per step)

**Problem:** Each UI step required 2 LLM calls — Cortex (decide actions) + Executor (translate decisions to tool calls). With a local 32B model at ~20-30s per call, this meant 40-60s per step.

**Solution:** `DirectExecutorNode` parses Cortex's structured JSON decisions directly into LangChain tool calls, bypassing the Executor LLM entirely.

**Files:**
- `minitap/mobile_use/agents/executor/direct_executor.py` (new)
- `minitap/mobile_use/graph/graph.py` (modified)

**Controls:**
```bash
# Enabled by default. To disable and revert to LLM executor:
export MOBILE_USE_DIRECT_EXECUTOR=false
```

**Expected impact:** ~2x faster per step (one LLM call instead of two).

### 2. Context Trimming (bounded prompt size)

**Problem:** `agents_thoughts` grew unboundedly, causing slower prefill and unstable behavior on long sessions.

**Solution:** Sliding window that keeps the last 6 thoughts verbatim and compresses older ones into a one-line summary. Applied at the convergence node (once per step).

**Files:**
- `minitap/mobile_use/agents/context_trimmer.py` (new)
- `minitap/mobile_use/graph/graph.py` (convergence_node modified)
- `minitap/mobile_use/agents/cortex/cortex.py` (thoughts window: 10 -> 5)

**Controls:**
```bash
# Max recent thoughts sent to cortex (default: 5, was 10)
export MOBILE_USE_CORTEX_THOUGHTS=5
```

**Expected impact:** Stable prefill time regardless of session length. Prevents late-session quality degradation.

### 3. Loop Detection (anti-cycling)

**Problem:** Agent could repeat the same action on the same screen indefinitely (e.g., tapping login button repeatedly).

**Solution:** `LoopDetector` tracks (screen_hash, action_hash) pairs and triggers replan after 3 consecutive repeats or ping-pong patterns (A-B-A-B).

**Files:**
- `minitap/mobile_use/agents/context_trimmer.py` (`LoopDetector` class)
- `minitap/mobile_use/graph/graph.py` (convergence_gate checks for loops)

**Controls:**
```bash
# How many repeats before forcing replan (default: 3)
export MOBILE_USE_LOOP_MAX_REPEATS=3
```

**Expected impact:** Failed scenarios terminate in seconds instead of spinning for minutes.

### 4. Reduced Recursion Limit

**Problem:** Default limit was 400 steps — at 30-60s per step with local model, that's potentially hours of spinning.

**Solution:** Default reduced to 100 steps. Can be overridden via env var or SDK API.

**Files:**
- `minitap/mobile_use/constants.py` (modified)

**Controls:**
```bash
# Override max steps (default: 100, was 400)
export MOBILE_USE_MAX_STEPS=100

# Or via SDK:
# .with_max_steps(50)
```

---

## LLM Configuration

### Switching between 32B and 7B models

Two pre-made configs are provided:

```bash
# For 32B (current setup, higher quality, slower)
cp llm-config.override.32b.jsonc llm-config.override.jsonc

# For 7B (faster, slightly lower quality, good for simple flows)
cp llm-config.override.7b.jsonc llm-config.override.jsonc
```

### LM Studio Settings

#### For Qwen3-VL-32B (MLX)
- Context length: **8192** (shorter = faster prefill)
- GPU offload: all layers (MLX handles automatically)
- Batch size: 512
- Temperature: server default (overridden per-agent by mobile-use)

#### For Qwen2.5-VL-7B (MLX)
- Context length: **4096**
- GPU offload: all layers
- Batch size: 512
- Flash attention: enabled

### Performance Comparison (estimates, M4 Pro 96GB)

| Metric | 32B (before opt) | 32B (after opt) | 7B (after opt) |
|--------|-------------------|-----------------|----------------|
| LLM calls/step | 2-3 | 1 | 1 |
| Time per step | 40-90s | 15-35s | 5-15s |
| Login scenario | 30-60 min | 5-15 min | 2-5 min |
| Loop recovery | never | auto (3 repeats) | auto (3 repeats) |
| Context stability | degrades | stable | stable |

---

## Running

### Prerequisites
1. LM Studio running with the model loaded
2. `.env` configured:
   ```
   OPENAI_API_KEY=lm-studio
   OPENAI_BASE_URL=http://localhost:1234/v1
   ```
3. iOS simulator booted with TestApp installed
4. `idb_companion` connected

### Quick Start

```bash
cd "Testing Agent/mobile-use"

# Apply desired config
cp llm-config.override.32b.jsonc llm-config.override.jsonc

# Run with optimizations (all enabled by default)
python -m minitap.mobile_use.main

# Or with custom settings
MOBILE_USE_MAX_STEPS=50 \
MOBILE_USE_CORTEX_THOUGHTS=3 \
MOBILE_USE_LOOP_MAX_REPEATS=4 \
python -m minitap.mobile_use.main
```

### Reverting to Original Behavior

```bash
# Disable all optimizations
MOBILE_USE_DIRECT_EXECUTOR=false \
MOBILE_USE_MAX_STEPS=400 \
MOBILE_USE_CORTEX_THOUGHTS=10 \
MOBILE_USE_LOOP_MAX_REPEATS=999 \
python -m minitap.mobile_use.main
```

---

## Text-Only Mode (no vision model needed)

For apps with good accessibility labels (like TestApp with `testID` props),
you can skip screenshots entirely and use a fast text-only model:

```bash
# 1. Load a text-only model in LM Studio (e.g. Qwen3-8B)
# 2. Apply text-only config
cp llm-config.override.text-only.jsonc llm-config.override.jsonc
# 3. Edit model name in config to match LM Studio
# 4. Run with text-only flag
MOBILE_USE_TEXT_ONLY=true .venv/bin/python -m minitap.mobile_use.main \
  "Login with test@test.com and password123"
```

This is the **fastest possible configuration**: ~1-5s per step on 8B model.

**When to use:** Simple apps, form filling, navigation with labeled elements.
**When NOT to use:** Apps with image-only buttons, visual verification tasks, unlabeled UI.

---

## Environment Variables Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `MOBILE_USE_DIRECT_EXECUTOR` | `true` | Bypass executor LLM, parse cortex JSON directly |
| `MOBILE_USE_TEXT_ONLY` | `false` | Skip screenshots, use UI hierarchy text only |
| `MOBILE_USE_MAX_STEPS` | `100` | Max graph recursion steps |
| `MOBILE_USE_CORTEX_THOUGHTS` | `5` | Max recent thoughts in cortex prompt |
| `MOBILE_USE_LOOP_MAX_REPEATS` | `3` | Consecutive repeats before forced replan |

---

## Architecture (after optimization)

```
                    [Planner] (LLM, 1x at start)
                        |
                  [Orchestrator] (LLM, on subgoal transitions)
                        |
                  [Convergence] <-- context trimming + loop detection
                   /        \
              continue     replan -> [Planner]
                 |
           [Contextor] (device screenshot + UI tree, NO LLM)
                 |
            [Cortex] (LLM, 1x per step -- the ONLY regular LLM call)
                 |
       [DirectExecutor] (JSON parsing, NO LLM)
                 |
         [ExecutorTools] (device actions: tap, input, etc.)
                 |
           [Summarizer] (message cleanup, NO LLM)
                 |
           [Convergence] -> next step
```

**Per-step LLM calls: 1** (Cortex only)
**Before optimization: 2-3** (Cortex + Executor + sometimes Orchestrator)
