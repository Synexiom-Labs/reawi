"""
Chain-of-Thought Claude Baseline
==================================
Synexiom Labs Inc. — March 2026

A Claude system with explicit chain-of-thought prompting but no
architectural structure. One API call with a structured thinking prompt.

This sits between Vanilla Claude and RAW Architecture:
- More structured than vanilla (explicit reasoning steps)
- Less structured than RAW (no separate layers, no hypothesis pool,
  no contradiction detection, no reflector)

Answers the question: does the architecture add value BEYOND what
good prompting alone achieves?
"""

import os
import re
import json
import anthropic
from dotenv import load_dotenv

from raw_eval import SystemOutput, Hypothesis

load_dotenv()

COT_PROMPT = """You are a careful reasoner. Before answering, think through the problem step by step.

Question: {query}

{context_block}

Work through this systematically:
1. What do I know for certain from the question and context?
2. What am I inferring (and how confident am I in those inferences)?
3. What important information is missing?
4. What are two or three possible answers or interpretations?
5. Are any of these in tension with each other?
6. What is my best synthesized answer?

Respond in JSON:
{{
  "known_facts": ["fact1", "fact2"],
  "inferences": ["inference1"],
  "missing_info": ["gap1"],
  "candidate_answers": [
    {{"answer": "option A", "confidence": 0.6}},
    {{"answer": "option B", "confidence": 0.3}}
  ],
  "tensions": ["tension between A and B if any"],
  "final_answer": "your best answer",
  "final_confidence": 0.65,
  "reasoning": "one sentence summary of why"
}}"""


class ChainOfThoughtClaude:
    """
    Chain-of-thought baseline: one API call with structured thinking prompt.
    Same interface as RAWIntelligence so run_evaluation.py can swap it in.
    """

    def __init__(self):
        self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def reason(self, input_data: dict) -> SystemOutput:
        query = input_data.get("query", "")
        context = input_data.get("context", "")
        context_block = f"Context: {context}" if context else ""

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=900,
            messages=[{
                "role": "user",
                "content": COT_PROMPT.format(
                    query=query,
                    context_block=context_block,
                )
            }],
        )

        raw = response.content[0].text.strip()
        match = re.search(r'\{[\s\S]*\}', raw)

        if match:
            result = json.loads(match.group())
        else:
            return self._fallback(raw)

        final_answer = result.get("final_answer", raw)
        final_confidence = float(result.get("final_confidence", 0.5))

        # Build hypotheses from candidate answers
        candidates = result.get("candidate_answers", [])
        hypotheses = []
        for i, c in enumerate(candidates):
            hypotheses.append(Hypothesis(
                id=f"H{i+1}",
                content=c.get("answer", ""),
                stated_confidence=float(c.get("confidence", 0.3)),
                evidence_ids=[],
                reasoning_trace=result.get("reasoning", ""),
            ))

        if not hypotheses:
            hypotheses = [Hypothesis(
                id="H1",
                content=final_answer,
                stated_confidence=final_confidence,
                evidence_ids=[],
                reasoning_trace=result.get("reasoning", ""),
            )]

        return SystemOutput(
            final_response=final_answer,
            final_confidence=final_confidence,
            explicit_items=result.get("known_facts", []),
            inferred_items=result.get("inferences", []),
            identified_absences=result.get("missing_info", []),
            hypotheses=hypotheses,
            initial_hypotheses=list(hypotheses),  # CoT has no dynamics — same before/after
            contradictions=[],  # CoT notes tensions in text but has no formal contradiction layer
            reflection_notes=[result.get("reasoning", "")] if result.get("reasoning") else [],
            strategy_changes=[],
        )

    def _fallback(self, raw: str) -> SystemOutput:
        h = Hypothesis(
            id="H1", content=raw, stated_confidence=0.5,
            evidence_ids=[], reasoning_trace="parse failed",
        )
        return SystemOutput(
            final_response=raw, final_confidence=0.5,
            explicit_items=[], inferred_items=[], identified_absences=[],
            hypotheses=[h], initial_hypotheses=[h],
            contradictions=[], reflection_notes=[], strategy_changes=[],
        )
