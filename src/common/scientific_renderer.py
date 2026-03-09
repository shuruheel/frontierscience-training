#!/usr/bin/env python3
"""
Scientific Reasoning Renderer - Prompt Templates for Training Tasks

This module provides prompt templates for the 9 scientific reasoning tasks:
1. Argument Evaluation (PRIMARY) - Derive conclusion from premises
2. Claim-Evidence Grounding - Evaluate claims based on evidence
3. Hypothesis Completion - Complete partial hypotheses
4. Contradiction Resolution - Resolve conflicting claims
5. Warrant Assessment - Justify claims using logical warrants
6. Method Justification - Justify experimental method selection
7. Theory Support - Assess theory support from claims
8. Mechanism Support - Evaluate mechanism component support
9. Anomaly Evidence - Assess evidence challenging claims

Each task has templates for both SFT (with target) and RL (prompt only) modes.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from tinker import types


# =============================================================================
# PROMPT TEMPLATES
# =============================================================================

ARGUMENT_EVALUATION_TEMPLATE = """Argument Type: {argument_type}

Argument Summary:
{summary}

Premises:
{premises_text}

Task: Based on the premises and argument summary above, derive the logical conclusion. Write only the conclusion itself as plain text without headers, bullet points, or formatting.

Conclusion:"""


CLAIM_EVIDENCE_TEMPLATE = """Domain: {domain}

Claim:
{claim_text}

Supporting Evidence:
{evidence_text}

Task: Evaluate whether the evidence supports the claim. Provide a reasoned assessment that references specific evidence. Write only the assessment as plain text without headers, bullet points, or formatting.

Assessment:"""


HYPOTHESIS_COMPLETION_TEMPLATE = """Domain: {domain}

Background Evidence:
{evidence_text}

Theoretical Context:
{theory_text}

Partial Hypothesis:
{partial_hypothesis}

Task: Complete the hypothesis based on the evidence and theoretical context. The complete hypothesis should be testable and make clear predictions. Write only the hypothesis as plain text without headers, bullet points, or formatting.

Complete Hypothesis:"""


CONTRADICTION_RESOLUTION_TEMPLATE = """Domain: {domain}

Contradiction Type: {contradiction_type}

Description of Conflict:
{description}

Claim A:
{claim_a_text}

Claim B (contradicts Claim A):
{claim_b_text}

Task: Propose a resolution to this contradiction. Consider whether one claim should be rejected, both can be partially true under different conditions, or if the contradiction reveals a deeper issue. Reference the specific claims in your resolution. Write only the resolution as plain text without headers, bullet points, or formatting.

Resolution:"""


WARRANT_ASSESSMENT_TEMPLATE = """Claim Type: {claim_type}

Claim:
{claim_text}

Justifying Warrants:
{warrants_text}

Task: Assess whether the warrants provide sufficient logical justification for the claim. Consider the type, strength, and domain scope of each warrant. Write only the assessment as plain text without headers, bullet points, or formatting.

Assessment:"""


METHOD_JUSTIFICATION_TEMPLATE = """Experiment Design: {design_type}

Method:
{method_name} ({method_type})

Method Description:
{method_description}

Parameters:
{parameters_text}

Validity Conditions:
{validity_text}

Known Limitations:
{limitations_text}

Task: Justify why this method is appropriate for the experiment. Consider the validity conditions, limitations, and how the parameters align with the research goals. Write only the justification as plain text without headers, bullet points, or formatting.

Justification:"""


THEORY_SUPPORT_TEMPLATE = """Theory: {theory_name}

Theory Status: {theory_status}

Core Commitments:
{commitments_text}

Explanatory Scope:
{scope_text}

Supporting Claims:
{claims_text}

Task: Assess how well the claims support the theory. Consider alignment with core commitments and explanatory scope. Write only the assessment as plain text without headers, bullet points, or formatting.

Assessment:"""


MECHANISM_SUPPORT_TEMPLATE = """Mechanism: {mechanism_name}

Mechanism Level: {mechanism_level}

Components:
{components_text}

Interactions:
{interactions_text}

Evidence:
{evidence_text}

Task: Evaluate how well the evidence supports the proposed mechanism. Consider component coverage and interaction accuracy. Write only the assessment as plain text without headers, bullet points, or formatting.

Assessment:"""


ANOMALY_EVIDENCE_TEMPLATE = """Anomaly Type: {anomaly_type}

Description:
{anomaly_description}

Severity: {severity}

Affected Claims:
{affected_claims_text}

Evidence:
{evidence_text}

Task: Assess how the evidence challenges or supports the affected claims. Consider the anomaly severity and propose potential resolutions. Write only the assessment as plain text without headers, bullet points, or formatting.

Assessment:"""


# =============================================================================
# RENDERER CLASS
# =============================================================================

@dataclass
class ScientificRenderer:
    """
    Renders scientific reasoning examples into Tinker Datum format.

    Follows the pattern from reasoning_renderer_v8.py:
    - model_input = input tokens (all_tokens[:-1])
    - target_tokens = target tokens (all_tokens[1:])
    - weights = 0.0 for prompt, 1.0 for completion (shifted by 1)
    """

    tokenizer: Any  # Tinker tokenizer
    max_length: int = 2048

    def render_argument_evaluation(
        self,
        example: Dict[str, Any],
        include_target: bool = True
    ) -> types.Datum:
        """
        Render an argument evaluation example.

        Input: Argument summary + premises (from HAS_PREMISE→Claim)
        Output: Conclusion (from HAS_CONCLUSION→Claim)
        """
        # Format premises as numbered list
        premises = example.get('premises', [])
        if isinstance(premises, list):
            premises_text = '\n'.join([
                f"{i+1}. {p}" for i, p in enumerate(premises) if p
            ])
        else:
            premises_text = str(premises)

        prompt = ARGUMENT_EVALUATION_TEMPLATE.format(
            argument_type=example.get('argument_type', 'deductive'),
            summary=example.get('argument_summary', ''),
            premises_text=premises_text
        )

        target = example.get('conclusion', '') if include_target else ''

        return self._create_datum(prompt, target)

    def render_claim_evidence(
        self,
        example: Dict[str, Any],
        include_target: bool = True
    ) -> types.Datum:
        """
        Render a claim-evidence grounding example.

        Input: Claim content + Evidence descriptions
        Output: Reasoned assessment based on evidence
        """
        # Format evidence as numbered list
        evidences = example.get('evidences', [])
        if isinstance(evidences, list):
            evidence_items = []
            for i, ev in enumerate(evidences):
                if isinstance(ev, dict):
                    desc = ev.get('description', ev.get('desc', ''))
                    ev_type = ev.get('evidence_type', ev.get('type', ''))
                    if ev_type:
                        evidence_items.append(f"{i+1}. [{ev_type}] {desc}")
                    else:
                        evidence_items.append(f"{i+1}. {desc}")
                else:
                    evidence_items.append(f"{i+1}. {ev}")
            evidence_text = '\n'.join(evidence_items)
        else:
            evidence_text = str(evidences)

        # Infer domain from claim type or use provided
        domain = example.get('domain', 'General')
        claim_type = example.get('claim_type', '')
        if not domain or domain == 'General':
            domain = claim_type.replace('_', ' ').title() if claim_type else 'General'

        prompt = CLAIM_EVIDENCE_TEMPLATE.format(
            domain=domain,
            claim_text=example.get('claim_text', ''),
            evidence_text=evidence_text
        )

        target = example.get('assessment', '') if include_target else ''

        return self._create_datum(prompt, target)

    def render_hypothesis_completion(
        self,
        example: Dict[str, Any],
        include_target: bool = True
    ) -> types.Datum:
        """
        Render a hypothesis completion example.

        Input: Partial hypothesis + evidence + theory context
        Output: Complete hypothesis
        """
        # Format evidence
        evidence = example.get('evidence', [])
        if isinstance(evidence, list):
            evidence_text = '\n'.join([
                f"- {e}" for e in evidence if e
            ]) or "No direct experimental evidence provided."
        else:
            evidence_text = str(evidence) if evidence else "No direct experimental evidence provided."

        # Format theories
        theories = example.get('theories', [])
        if isinstance(theories, list):
            theory_text = '\n'.join([
                f"- {t}" for t in theories if t
            ]) or "No specific theoretical framework referenced."
        else:
            theory_text = str(theories) if theories else "No specific theoretical framework referenced."

        # Get domain from hypothesis type
        domain = example.get('domain', 'General')
        hyp_type = example.get('hypothesis_type', '')
        if not domain or domain == 'General':
            domain = hyp_type.replace('_', ' ').title() if hyp_type else 'General'

        prompt = HYPOTHESIS_COMPLETION_TEMPLATE.format(
            domain=domain,
            evidence_text=evidence_text,
            theory_text=theory_text,
            partial_hypothesis=example.get('partial_hypothesis', '')
        )

        target = example.get('complete_hypothesis', '') if include_target else ''

        return self._create_datum(prompt, target)

    def render_contradiction_resolution(
        self,
        example: Dict[str, Any],
        include_target: bool = True
    ) -> types.Datum:
        """
        Render a contradiction resolution example.

        Input: Contradiction description + type + claims
        Output: Resolution analysis
        """
        # Get domain from contradiction type
        domain = example.get('domain', 'General')
        contradiction_type = example.get('contradiction_type', 'logical')
        if not domain or domain == 'General':
            domain = contradiction_type.replace('_', ' ').title()

        prompt = CONTRADICTION_RESOLUTION_TEMPLATE.format(
            domain=domain,
            contradiction_type=contradiction_type,
            description=example.get('contradiction_description', ''),
            claim_a_text=example.get('claim_a_text', 'Not specified'),
            claim_b_text=example.get('claim_b_text', 'Not specified')
        )

        target = example.get('resolution', '') if include_target else ''

        return self._create_datum(prompt, target)

    def render_warrant_assessment(
        self,
        example: Dict[str, Any],
        include_target: bool = True
    ) -> types.Datum:
        """
        Render a warrant assessment example.

        Input: Claim + warrant principles
        Output: Justified assessment
        """
        # Format warrants
        warrants = example.get('warrants', [])
        if isinstance(warrants, list):
            warrant_items = []
            for i, w in enumerate(warrants, 1):
                if isinstance(w, dict):
                    w_type = w.get('warrant_type', 'logical')
                    principle = w.get('principle', '')
                    strength = w.get('strength', 0.5)
                    scope = w.get('domain_scope', 'general')

                    warrant_text = f"Warrant {i} ({w_type}, strength: {strength:.0%}, scope: {scope}):\n  \"{principle}\""
                    warrant_items.append(warrant_text)
                else:
                    warrant_items.append(f"Warrant {i}: {w}")
            warrants_text = '\n\n'.join(warrant_items) if warrant_items else "No warrants provided."
        else:
            warrants_text = str(warrants)

        prompt = WARRANT_ASSESSMENT_TEMPLATE.format(
            claim_type=example.get('claim_type', 'empirical'),
            claim_text=example.get('claim_text', ''),
            warrants_text=warrants_text
        )

        target = example.get('assessment', '') if include_target else ''

        return self._create_datum(prompt, target)

    def render_method_justification(
        self,
        example: Dict[str, Any],
        include_target: bool = True
    ) -> types.Datum:
        """
        Render a method justification example.

        Input: Method details + parameters + validity conditions + limitations
        Output: Justification for method appropriateness
        """
        # Format parameters
        parameters = example.get('parameters', [])
        if isinstance(parameters, list) and parameters:
            parameters_text = '\n'.join(f"- {p}" for p in parameters if p)
        else:
            parameters_text = str(parameters) if parameters else "No specific parameters listed."

        # Format validity conditions
        validity = example.get('validity_conditions', [])
        if isinstance(validity, list) and validity:
            validity_text = '\n'.join(f"- {v}" for v in validity if v)
        else:
            validity_text = str(validity) if validity else "No explicit validity conditions."

        # Format limitations
        limitations = example.get('limitations', [])
        if isinstance(limitations, list) and limitations:
            limitations_text = '\n'.join(f"- {l}" for l in limitations if l)
        else:
            limitations_text = str(limitations) if limitations else "No known limitations documented."

        prompt = METHOD_JUSTIFICATION_TEMPLATE.format(
            design_type=example.get('design_type', 'experimental'),
            method_name=example.get('method_name', ''),
            method_type=example.get('method_type', 'quantitative'),
            method_description=example.get('method_description', ''),
            parameters_text=parameters_text,
            validity_text=validity_text,
            limitations_text=limitations_text
        )

        target = example.get('justification', '') if include_target else ''

        return self._create_datum(prompt, target)

    def render_theory_support(
        self,
        example: Dict[str, Any],
        include_target: bool = True
    ) -> types.Datum:
        """
        Render a theory support example.

        Input: Theory + core commitments + claims
        Output: Assessment of claim-theory alignment
        """
        # Format core commitments
        commitments = example.get('core_commitments', [])
        if isinstance(commitments, list) and commitments:
            commitments_text = '\n'.join(f"- {c}" for c in commitments if c)
        else:
            commitments_text = str(commitments) if commitments else "No explicit commitments stated."

        # Format explanatory scope
        scope = example.get('explanatory_scope', '')
        scope_text = scope if scope else "Scope not specified."

        # Format claims
        claims = example.get('claims', [])
        if isinstance(claims, list) and claims:
            claims_text = '\n'.join(f"- {c}" for c in claims if c)
        else:
            claims_text = str(claims) if claims else "No supporting claims provided."

        prompt = THEORY_SUPPORT_TEMPLATE.format(
            theory_name=example.get('theory_name', ''),
            theory_status=example.get('theory_status', 'proposed'),
            commitments_text=commitments_text,
            scope_text=scope_text,
            claims_text=claims_text
        )

        target = example.get('assessment', '') if include_target else ''

        return self._create_datum(prompt, target)

    def render_mechanism_support(
        self,
        example: Dict[str, Any],
        include_target: bool = True
    ) -> types.Datum:
        """
        Render a mechanism support example.

        Input: Mechanism + components + interactions + evidence
        Output: Assessment of evidence-mechanism alignment
        """
        # Format components
        components = example.get('components', [])
        if isinstance(components, list) and components:
            components_text = '\n'.join(f"- {c}" for c in components if c)
        else:
            components_text = str(components) if components else "No components specified."

        # Format interactions
        interactions = example.get('interactions', [])
        if isinstance(interactions, list) and interactions:
            interactions_text = '\n'.join(f"- {i}" for i in interactions if i)
        else:
            interactions_text = str(interactions) if interactions else "No interactions documented."

        # Format evidence
        evidence = example.get('evidence', [])
        if isinstance(evidence, list) and evidence:
            evidence_text = '\n'.join(f"- {e}" for e in evidence if e)
        else:
            evidence_text = str(evidence) if evidence else "No direct evidence provided."

        prompt = MECHANISM_SUPPORT_TEMPLATE.format(
            mechanism_name=example.get('mechanism_name', ''),
            mechanism_level=example.get('mechanism_level', 'cellular'),
            components_text=components_text,
            interactions_text=interactions_text,
            evidence_text=evidence_text
        )

        target = example.get('assessment', '') if include_target else ''

        return self._create_datum(prompt, target)

    def render_anomaly_evidence(
        self,
        example: Dict[str, Any],
        include_target: bool = True
    ) -> types.Datum:
        """
        Render an anomaly evidence example.

        Input: Anomaly + affected claims + evidence
        Output: Assessment of how evidence challenges claims
        """
        # Format affected claims
        affected = example.get('affected_claims', [])
        if isinstance(affected, list) and affected:
            affected_claims_text = '\n'.join(f"- {c}" for c in affected if c)
        else:
            affected_claims_text = str(affected) if affected else "No specific claims identified."

        # Format evidence
        evidence = example.get('evidence', [])
        if isinstance(evidence, list) and evidence:
            evidence_text = '\n'.join(f"- {e}" for e in evidence if e)
        else:
            evidence_text = str(evidence) if evidence else "No evidence provided."

        prompt = ANOMALY_EVIDENCE_TEMPLATE.format(
            anomaly_type=example.get('anomaly_type', 'empirical'),
            anomaly_description=example.get('anomaly_description', ''),
            severity=example.get('severity', 'moderate'),
            affected_claims_text=affected_claims_text,
            evidence_text=evidence_text
        )

        target = example.get('assessment', '') if include_target else ''

        return self._create_datum(prompt, target)

    def render(
        self,
        task_type: str,
        example: Dict[str, Any],
        include_target: bool = True
    ) -> types.Datum:
        """
        Render an example for the specified task type.

        Args:
            task_type: One of the 9 task types
            example: Dictionary containing task-specific fields
            include_target: Whether to include the target completion

        Returns:
            Tinker Datum with proper tokenization and weights
        """
        render_methods = {
            'argument_evaluation': self.render_argument_evaluation,
            'claim_evidence': self.render_claim_evidence,
            'hypothesis_completion': self.render_hypothesis_completion,
            'contradiction_resolution': self.render_contradiction_resolution,
            'warrant_assessment': self.render_warrant_assessment,
            'method_justification': self.render_method_justification,
            'theory_support': self.render_theory_support,
            'mechanism_support': self.render_mechanism_support,
            'anomaly_evidence': self.render_anomaly_evidence,
        }

        if task_type not in render_methods:
            raise ValueError(f"Unknown task type: {task_type}. Supported: {list(render_methods.keys())}")

        return render_methods[task_type](example, include_target)

    def _create_datum(self, prompt: str, completion: str) -> types.Datum:
        """
        Create a Tinker Datum from prompt and completion.

        Following Phase 1 SFT pattern:
        - model_input = input tokens (all_tokens[:-1])
        - target_tokens = target tokens (all_tokens[1:])
        - weights = 0.0 for prompt, 1.0 for completion (shifted by 1)
        """
        # Tokenize prompt and completion separately
        # CRITICAL: Add leading space to completion for proper token boundaries
        # (from LEARNINGS_REFERENCE.md Lesson 12)
        prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        completion_tokens = self.tokenizer.encode(" " + completion, add_special_tokens=False) if completion else []

        # Combine tokens
        all_tokens = prompt_tokens + completion_tokens

        # Truncate if needed
        if len(all_tokens) > self.max_length:
            # Preserve completion, truncate prompt
            max_prompt_len = self.max_length - len(completion_tokens)
            prompt_tokens = prompt_tokens[-max_prompt_len:]
            all_tokens = prompt_tokens + completion_tokens

        # Set weights: 0 for prompt, 1 for completion
        weights = [0.0] * len(prompt_tokens) + [1.0] * len(completion_tokens)

        # Create input/target pairs (next-token prediction)
        input_tokens = all_tokens[:-1]
        target_tokens = all_tokens[1:]
        weights = weights[1:]  # Align with targets

        # CRITICAL: Use TensorData with explicit dtype and shape
        # Never use raw Python lists - they will fail silently
        return types.Datum(
            model_input=types.ModelInput.from_ints(input_tokens),
            loss_fn_inputs={
                'weights': types.TensorData(
                    data=weights,
                    dtype="float32",
                    shape=[len(weights)],
                ),
                'target_tokens': types.TensorData(
                    data=[int(x) for x in target_tokens],
                    dtype="int64",
                    shape=[len(target_tokens)],
                ),
            }
        )

    def get_prompt_only(self, task_type: str, example: Dict[str, Any]) -> str:
        """
        Get just the prompt text (for RL generation).

        Args:
            task_type: One of the 4 task types
            example: Dictionary containing task-specific fields

        Returns:
            Prompt string without target
        """
        if task_type == 'argument_evaluation':
            premises = example.get('premises', [])
            if isinstance(premises, list):
                premises_text = '\n'.join([
                    f"{i+1}. {p}" for i, p in enumerate(premises) if p
                ])
            else:
                premises_text = str(premises)
            return ARGUMENT_EVALUATION_TEMPLATE.format(
                argument_type=example.get('argument_type', 'deductive'),
                summary=example.get('argument_summary', ''),
                premises_text=premises_text
            )

        elif task_type == 'claim_evidence':
            evidences = example.get('evidences', [])
            if isinstance(evidences, list):
                evidence_items = []
                for i, ev in enumerate(evidences):
                    if isinstance(ev, dict):
                        desc = ev.get('description', ev.get('desc', ''))
                        ev_type = ev.get('evidence_type', ev.get('type', ''))
                        if ev_type:
                            evidence_items.append(f"{i+1}. [{ev_type}] {desc}")
                        else:
                            evidence_items.append(f"{i+1}. {desc}")
                    else:
                        evidence_items.append(f"{i+1}. {ev}")
                evidence_text = '\n'.join(evidence_items)
            else:
                evidence_text = str(evidences)

            domain = example.get('domain', 'General')
            claim_type = example.get('claim_type', '')
            if not domain or domain == 'General':
                domain = claim_type.replace('_', ' ').title() if claim_type else 'General'

            return CLAIM_EVIDENCE_TEMPLATE.format(
                domain=domain,
                claim_text=example.get('claim_text', ''),
                evidence_text=evidence_text
            )

        elif task_type == 'hypothesis_completion':
            evidence = example.get('evidence', [])
            if isinstance(evidence, list):
                evidence_text = '\n'.join([
                    f"- {e}" for e in evidence if e
                ]) or "No direct experimental evidence provided."
            else:
                evidence_text = str(evidence) if evidence else "No direct experimental evidence provided."

            theories = example.get('theories', [])
            if isinstance(theories, list):
                theory_text = '\n'.join([
                    f"- {t}" for t in theories if t
                ]) or "No specific theoretical framework referenced."
            else:
                theory_text = str(theories) if theories else "No specific theoretical framework referenced."

            domain = example.get('domain', 'General')
            hyp_type = example.get('hypothesis_type', '')
            if not domain or domain == 'General':
                domain = hyp_type.replace('_', ' ').title() if hyp_type else 'General'

            return HYPOTHESIS_COMPLETION_TEMPLATE.format(
                domain=domain,
                evidence_text=evidence_text,
                theory_text=theory_text,
                partial_hypothesis=example.get('partial_hypothesis', '')
            )

        elif task_type == 'contradiction_resolution':
            domain = example.get('domain', 'General')
            contradiction_type = example.get('contradiction_type', 'logical')
            if not domain or domain == 'General':
                domain = contradiction_type.replace('_', ' ').title()

            return CONTRADICTION_RESOLUTION_TEMPLATE.format(
                domain=domain,
                contradiction_type=contradiction_type,
                description=example.get('contradiction_description', ''),
                claim_a_text=example.get('claim_a_text', 'Not specified'),
                claim_b_text=example.get('claim_b_text', 'Not specified')
            )

        elif task_type == 'warrant_assessment':
            warrants = example.get('warrants', [])
            if isinstance(warrants, list):
                warrant_items = []
                for i, w in enumerate(warrants, 1):
                    if isinstance(w, dict):
                        w_type = w.get('warrant_type', 'logical')
                        principle = w.get('principle', '')
                        strength = w.get('strength', 0.5)
                        scope = w.get('domain_scope', 'general')

                        warrant_text = f"Warrant {i} ({w_type}, strength: {strength:.0%}, scope: {scope}):\n  \"{principle}\""
                        warrant_items.append(warrant_text)
                    else:
                        warrant_items.append(f"Warrant {i}: {w}")
                warrants_text = '\n\n'.join(warrant_items) if warrant_items else "No warrants provided."
            else:
                warrants_text = str(warrants)

            return WARRANT_ASSESSMENT_TEMPLATE.format(
                claim_type=example.get('claim_type', 'empirical'),
                claim_text=example.get('claim_text', ''),
                warrants_text=warrants_text
            )

        elif task_type == 'method_justification':
            parameters = example.get('parameters', [])
            if isinstance(parameters, list) and parameters:
                parameters_text = '\n'.join(f"- {p}" for p in parameters if p)
            else:
                parameters_text = str(parameters) if parameters else "No specific parameters listed."

            validity = example.get('validity_conditions', [])
            if isinstance(validity, list) and validity:
                validity_text = '\n'.join(f"- {v}" for v in validity if v)
            else:
                validity_text = str(validity) if validity else "No explicit validity conditions."

            limitations = example.get('limitations', [])
            if isinstance(limitations, list) and limitations:
                limitations_text = '\n'.join(f"- {l}" for l in limitations if l)
            else:
                limitations_text = str(limitations) if limitations else "No known limitations documented."

            return METHOD_JUSTIFICATION_TEMPLATE.format(
                design_type=example.get('design_type', 'experimental'),
                method_name=example.get('method_name', ''),
                method_type=example.get('method_type', 'quantitative'),
                method_description=example.get('method_description', ''),
                parameters_text=parameters_text,
                validity_text=validity_text,
                limitations_text=limitations_text
            )

        elif task_type == 'theory_support':
            commitments = example.get('core_commitments', [])
            if isinstance(commitments, list) and commitments:
                commitments_text = '\n'.join(f"- {c}" for c in commitments if c)
            else:
                commitments_text = str(commitments) if commitments else "No explicit commitments stated."

            scope = example.get('explanatory_scope', '')
            scope_text = scope if scope else "Scope not specified."

            claims = example.get('claims', [])
            if isinstance(claims, list) and claims:
                claims_text = '\n'.join(f"- {c}" for c in claims if c)
            else:
                claims_text = str(claims) if claims else "No supporting claims provided."

            return THEORY_SUPPORT_TEMPLATE.format(
                theory_name=example.get('theory_name', ''),
                theory_status=example.get('theory_status', 'proposed'),
                commitments_text=commitments_text,
                scope_text=scope_text,
                claims_text=claims_text
            )

        elif task_type == 'mechanism_support':
            components = example.get('components', [])
            if isinstance(components, list) and components:
                components_text = '\n'.join(f"- {c}" for c in components if c)
            else:
                components_text = str(components) if components else "No components specified."

            interactions = example.get('interactions', [])
            if isinstance(interactions, list) and interactions:
                interactions_text = '\n'.join(f"- {i}" for i in interactions if i)
            else:
                interactions_text = str(interactions) if interactions else "No interactions documented."

            evidence = example.get('evidence', [])
            if isinstance(evidence, list) and evidence:
                evidence_text = '\n'.join(f"- {e}" for e in evidence if e)
            else:
                evidence_text = str(evidence) if evidence else "No direct evidence provided."

            return MECHANISM_SUPPORT_TEMPLATE.format(
                mechanism_name=example.get('mechanism_name', ''),
                mechanism_level=example.get('mechanism_level', 'cellular'),
                components_text=components_text,
                interactions_text=interactions_text,
                evidence_text=evidence_text
            )

        elif task_type == 'anomaly_evidence':
            affected = example.get('affected_claims', [])
            if isinstance(affected, list) and affected:
                affected_claims_text = '\n'.join(f"- {c}" for c in affected if c)
            else:
                affected_claims_text = str(affected) if affected else "No specific claims identified."

            evidence = example.get('evidence', [])
            if isinstance(evidence, list) and evidence:
                evidence_text = '\n'.join(f"- {e}" for e in evidence if e)
            else:
                evidence_text = str(evidence) if evidence else "No evidence provided."

            return ANOMALY_EVIDENCE_TEMPLATE.format(
                anomaly_type=example.get('anomaly_type', 'empirical'),
                anomaly_description=example.get('anomaly_description', ''),
                severity=example.get('severity', 'moderate'),
                affected_claims_text=affected_claims_text,
                evidence_text=evidence_text
            )

        else:
            raise ValueError(f"Unknown task type: {task_type}")


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_task_types() -> List[str]:
    """Get list of all supported task types."""
    return [
        'argument_evaluation',
        'claim_evidence',
        'hypothesis_completion',
        'contradiction_resolution',
        'warrant_assessment',
        'method_justification',
        'theory_support',
        'mechanism_support',
        'anomaly_evidence',
    ]


def validate_example(task_type: str, example: Dict[str, Any]) -> bool:
    """
    Validate that an example has all required fields for a task.

    Returns True if valid, False otherwise.
    """
    required_fields = {
        'argument_evaluation': ['argument_summary', 'premises', 'conclusion'],
        'claim_evidence': ['claim_text', 'evidences', 'assessment'],
        'hypothesis_completion': ['partial_hypothesis', 'complete_hypothesis'],
        'contradiction_resolution': ['contradiction_description', 'resolution'],
        'warrant_assessment': ['claim_text', 'warrants', 'assessment'],
        'method_justification': ['method_name', 'method_description', 'justification'],
        'theory_support': ['theory_name', 'claims', 'assessment'],
        'mechanism_support': ['mechanism_name', 'components', 'assessment'],
        'anomaly_evidence': ['anomaly_description', 'affected_claims', 'assessment'],
    }

    if task_type not in required_fields:
        return False

    for field in required_fields[task_type]:
        value = example.get(field)
        if value is None:
            return False
        # Check for empty strings or empty lists
        if isinstance(value, str) and not value.strip():
            return False
        if isinstance(value, list) and len(value) == 0:
            return False

    # Additional validation for premises (need at least one)
    if task_type == 'argument_evaluation':
        premises = example.get('premises', [])
        if not premises or all(not p for p in premises):
            return False

    return True


def get_task_field_mapping() -> Dict[str, Dict[str, str]]:
    """
    Get mapping of task types to their field names.

    Useful for data loading and validation.
    """
    return {
        'argument_evaluation': {
            'input_fields': ['argument_summary', 'argument_type', 'premises', 'is_valid', 'is_sound'],
            'target_field': 'conclusion',
            'stratify_field': 'argument_summary',
        },
        'claim_evidence': {
            'input_fields': ['claim_text', 'claim_type', 'evidences', 'truth_status', 'certainty_degree'],
            'target_field': 'assessment',
            'stratify_field': 'claim_text',
        },
        'hypothesis_completion': {
            'input_fields': ['partial_hypothesis', 'hypothesis_type', 'evidence', 'theories'],
            'target_field': 'complete_hypothesis',
            'stratify_field': 'partial_hypothesis',
        },
        'contradiction_resolution': {
            'input_fields': ['contradiction_description', 'contradiction_type', 'claim_a_text', 'claim_b_text'],
            'target_field': 'resolution',
            'stratify_field': 'contradiction_description',
        },
        'warrant_assessment': {
            'input_fields': ['claim_text', 'claim_type', 'warrants'],
            'target_field': 'assessment',
            'stratify_field': 'claim_text',
        },
        'method_justification': {
            'input_fields': ['method_name', 'method_type', 'method_description', 'design_type', 'parameters', 'validity_conditions', 'limitations'],
            'target_field': 'justification',
            'stratify_field': 'method_name',
        },
        'theory_support': {
            'input_fields': ['theory_name', 'theory_status', 'core_commitments', 'explanatory_scope', 'claims'],
            'target_field': 'assessment',
            'stratify_field': 'theory_name',
        },
        'mechanism_support': {
            'input_fields': ['mechanism_name', 'mechanism_level', 'components', 'interactions', 'evidence'],
            'target_field': 'assessment',
            'stratify_field': 'mechanism_name',
        },
        'anomaly_evidence': {
            'input_fields': ['anomaly_type', 'anomaly_description', 'severity', 'affected_claims', 'evidence'],
            'target_field': 'assessment',
            'stratify_field': 'anomaly_description',
        },
    }
