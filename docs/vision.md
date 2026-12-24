# Vision

Allama-Bot aims to become the best open-source Urdu poetry model.

The project is split into two phases. Phase 1 proves generation quality; Phase 2
adds controllability and a chat interface. See [phase1.md](phase1.md) for the
concrete Phase 1 spec.

## Phase 1 — Poetry Base (current focus)

Ship **Allama-Bot Poetry Base v1**: a completion-style foundation model that
generates high-quality Urdu poetry when given a text prefix.

Capabilities:

- Understand classical and modern Urdu (from a base model chosen for it: Gemma 4 31B)
- Generate ghazals and nazms (via poetry SFT), unconditionally — free-form,
  no poet or style prompt
- Continue shers from a partial prompt

Inference: text completion (HF model repo + simple demo). Not a chatbot.

**Success metric:** native Urdu speakers prefer Allama-Bot continuations over
the base model (Gemma 4 31B, raw and few-shot) in blind preference tests
(≥60% win rate).

## Phase 2 — Chat assistant (later)

Build **Allama-Bot Chat** on top of the Phase 1 weights via instruction tuning.

Additional capabilities:

- Natural-language requests ("write a ghazal about rain in Faiz's style")
- Explain poetry
- Reliable style imitation from instructions
- Public chat web app

**Success metric:** users can steer generation through conversation, not just
prefix engineering.

## Non-goals

- Competing with frontier models
- General-purpose multilingual assistant
- Training from scratch
