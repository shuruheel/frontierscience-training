"""
Comprehensive JSON Schema for Scientific Reasoning Knowledge Graph

This schema defines validation for the knowledge graph structure.
Note: Anthropic's structured outputs API does not support 'oneOf', so we use
enum validation for node/relationship types with flexible properties.
The CLAUDE.md system prompt provides detailed guidance on type-specific properties.
"""

# Structured outputs compatible schema (no oneOf, strict additionalProperties)
COMPREHENSIVE_GRAPH_SCHEMA = {
    "type": "object",
    "properties": {
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": [
                            "Claim", "Evidence", "Warrant", "Argument", "Hypothesis",
                            "Theory", "Paradigm", "Anomaly", "Method", "Experiment",
                            "Question", "Assumption", "Definition", "Concept", "Analogy",
                            "Pattern", "Mechanism", "Model", "ModelEvaluation", "Agent",
                            "Document", "OpenQuestion", "NegativeResult", "Contradiction",
                            "Rebuttal", "ReasoningStrategy", "InferenceChain", "SensitivityNode"
                        ]
                    },
                    "id": {"type": "string"},
                    "properties": {
                        "type": "object",
                        "properties": {
                            # Universal properties (required for all nodes)
                            "source_doc_id": {"type": "string"},
                            "source_location": {"type": "string"},
                            "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1}
                        },
                        "required": ["source_doc_id", "source_location", "extraction_confidence"],
                        "additionalProperties": True  # Allow type-specific properties
                    }
                },
                "required": ["type", "id", "properties"],
                "additionalProperties": False
            }
        },
        "relationships": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": [
                            "SUPPORTS", "REFUTES", "JUSTIFIES", "HAS_PREMISE", "HAS_CONCLUSION",
                            "HAS_WARRANT", "REBUTS", "ASSUMES", "TESTS", "PRODUCES",
                            "USES_METHOD", "ADDRESSES", "GENERATES", "PART_OF", "EXTENDS",
                            "SUPERSEDES", "CONTRADICTS", "ANOMALOUS_TO", "ANALOGOUS_TO",
                            "INSTANTIATES", "TRANSFERS_TO", "PROPOSED_BY", "AUTHORED_BY",
                            "CITED_BY", "EXTRACTED_FROM", "DEFINES", "EVALUATES",
                            "OUTPERFORMS", "FAILS_ON", "HAS_CHAIN_STEP",
                            "PROPAGATES_UNCERTAINTY_TO", "SENSITIVE_TO", "ROBUST_ACROSS",
                            "BELIEVED_BY", "CONSENSUS_IN"
                        ]
                    },
                    "source_id": {"type": "string"},
                    "target_id": {"type": "string"},
                    "properties": {
                        "type": "object",
                        "additionalProperties": True  # Allow relationship-specific properties
                    }
                },
                "required": ["type", "source_id", "target_id", "properties"],
                "additionalProperties": False
            }
        }
    },
    "required": ["nodes", "relationships"],
    "additionalProperties": False
}

# Legacy schema definition follows (kept for reference but not used)
_LEGACY_COMPREHENSIVE_SCHEMA_WITH_ONEOF = {
    "type": "object",
    "properties": {
        "nodes": {
            "type": "array",
            "items": {
                "oneOf": [
                    # 1. Claim
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Claim"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    # Universal properties
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    # Claim-specific properties
                                    "content": {"type": "string"},
                                    "claim_type": {
                                        "type": "string",
                                        "enum": ["empirical", "theoretical", "methodological", "definitional", "interpretive"]
                                    },
                                    "certainty_degree": {"type": "number", "minimum": 0, "maximum": 1},
                                    "truth_status": {
                                        "type": "string",
                                        "enum": ["proposed", "supported", "contested", "refuted", "established"]
                                    },
                                    "scope": {"type": "string"},
                                    "generalizability": {"type": "object"},
                                    "quantitative_value": {"type": "number"},
                                    "unit": {"type": "string"},
                                    "uncertainty_range": {"type": "string"}
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "content", "claim_type", "certainty_degree"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 2. Evidence
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Evidence"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "description": {"type": "string"},
                                    "evidence_type": {
                                        "type": "string",
                                        "enum": ["experimental_result", "observation", "measurement", "statistical_analysis", "simulation", "case_study", "survey_data", "literature_synthesis"]
                                    },
                                    "quantitative_value": {"type": "number"},
                                    "unit": {"type": "string"},
                                    "sample_size": {"type": "integer"},
                                    "statistical_significance": {"type": "string"},
                                    "quality_indicators": {"type": "object"}
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "description", "evidence_type"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 3. Warrant
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Warrant"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "principle": {"type": "string"},
                                    "warrant_type": {
                                        "type": "string",
                                        "enum": ["causal", "statistical", "analogical", "mechanistic", "definitional", "authoritative", "methodological"]
                                    },
                                    "domain_scope": {"type": "string"},
                                    "explicit_in_text": {"type": "boolean"},
                                    "strength": {"type": "number", "minimum": 0, "maximum": 1}
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "principle", "warrant_type", "explicit_in_text"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 4. Argument
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Argument"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "summary": {"type": "string"},
                                    "argument_type": {
                                        "type": "string",
                                        "enum": ["deductive", "inductive", "abductive", "analogical", "causal", "statistical"]
                                    },
                                    "strength": {"type": "number", "minimum": 0, "maximum": 1},
                                    "is_valid": {"type": "boolean"},
                                    "is_sound": {"type": "boolean"}
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "summary", "argument_type", "strength"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 5. Hypothesis
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Hypothesis"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "statement": {"type": "string"},
                                    "hypothesis_type": {
                                        "type": "string",
                                        "enum": ["explanatory", "predictive", "null", "alternative"]
                                    },
                                    "status": {
                                        "type": "string",
                                        "enum": ["proposed", "under_test", "supported", "refuted", "abandoned"]
                                    },
                                    "testability_score": {"type": "number", "minimum": 0, "maximum": 1},
                                    "novelty": {
                                        "type": "string",
                                        "enum": ["novel", "refinement", "replication"]
                                    },
                                    "predicted_observations": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "statement", "hypothesis_type", "status"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 6. Theory
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Theory"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "name": {"type": "string"},
                                    "description": {"type": "string"},
                                    "domain": {"type": "string"},
                                    "status": {
                                        "type": "string",
                                        "enum": ["emerging", "established", "contested", "superseded"]
                                    },
                                    "explanatory_scope": {"type": "string"},
                                    "core_commitments": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "predictive_successes": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "name", "description", "domain", "status"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 7. Paradigm
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Paradigm"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "name": {"type": "string"},
                                    "field": {"type": "string"},
                                    "status": {
                                        "type": "string",
                                        "enum": ["dominant", "emerging", "declining", "superseded"]
                                    },
                                    "core_assumptions": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "exemplar_problems": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "accepted_methods": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "established_date": {"type": "string"},
                                    "tension_score": {"type": "number", "minimum": 0, "maximum": 1},
                                    "tension_sources": {
                                        "type": "array",
                                        "items": {"type": "object"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "name", "field", "status", "core_assumptions"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 8. Anomaly
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Anomaly"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "description": {"type": "string"},
                                    "anomaly_type": {
                                        "type": "string",
                                        "enum": ["unexplained_observation", "prediction_failure", "methodological_puzzle", "theoretical_inconsistency"]
                                    },
                                    "severity": {
                                        "type": "string",
                                        "enum": ["minor", "significant", "critical"]
                                    },
                                    "persistence": {"type": "string"},
                                    "resolution_attempts": {"type": "integer"},
                                    "affected_claims": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "description", "anomaly_type", "severity"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 9. Method
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Method"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "name": {"type": "string"},
                                    "description": {"type": "string"},
                                    "method_type": {
                                        "type": "string",
                                        "enum": ["experimental", "observational", "computational", "statistical", "analytical", "qualitative"]
                                    },
                                    "domain": {"type": "string"},
                                    "limitations": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "validity_conditions": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "parameters": {
                                        "type": "array",
                                        "items": {"type": "object"}
                                    },
                                    "parameter_sensitivity": {
                                        "type": "array",
                                        "items": {"type": "object"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "name", "description", "method_type"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 10. Experiment
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Experiment"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "name": {"type": "string"},
                                    "description": {"type": "string"},
                                    "design_type": {
                                        "type": "string",
                                        "enum": ["controlled", "randomized", "observational", "quasi_experimental", "natural", "simulation"]
                                    },
                                    "variables_manipulated": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "variables_measured": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "controls": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "sample_description": {"type": "string"},
                                    "date_conducted": {"type": "string"}
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "description"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 11. Question
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Question"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "text": {"type": "string"},
                                    "question_type": {
                                        "type": "string",
                                        "enum": ["empirical", "theoretical", "methodological", "applied"]
                                    },
                                    "scope": {
                                        "type": "string",
                                        "enum": ["narrow", "broad", "foundational"]
                                    },
                                    "status": {
                                        "type": "string",
                                        "enum": ["open", "partially_addressed", "resolved"]
                                    },
                                    "importance_indicators": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "text", "question_type"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 12. Assumption
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Assumption"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "content": {"type": "string"},
                                    "assumption_type": {
                                        "type": "string",
                                        "enum": ["theoretical", "methodological", "simplifying", "scope_limiting", "background"]
                                    },
                                    "explicit_in_text": {"type": "boolean"},
                                    "justification": {"type": "string"},
                                    "vulnerability": {"type": "string"}
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "content", "assumption_type", "explicit_in_text"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 13. Definition
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Definition"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "term": {"type": "string"},
                                    "definition_text": {"type": "string"},
                                    "definition_type": {
                                        "type": "string",
                                        "enum": ["stipulative", "descriptive", "operational", "theoretical"]
                                    },
                                    "domain": {"type": "string"},
                                    "alternative_definitions": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "term", "definition_text", "definition_type"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 14. Concept
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Concept"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "name": {"type": "string"},
                                    "description": {"type": "string"},
                                    "domain": {"type": "string"},
                                    "abstraction_level": {
                                        "type": "string",
                                        "enum": ["concrete", "intermediate", "abstract"]
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "name", "domain"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 15. Analogy
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Analogy"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "description": {"type": "string"},
                                    "source_domain": {"type": "string"},
                                    "target_domain": {"type": "string"},
                                    "mapping_elements": {
                                        "type": "array",
                                        "items": {"type": "object"}
                                    },
                                    "analogy_type": {
                                        "type": "string",
                                        "enum": ["explanatory", "predictive", "heuristic", "pedagogical"]
                                    },
                                    "strength": {"type": "number", "minimum": 0, "maximum": 1},
                                    "limitations": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "description", "source_domain", "target_domain", "mapping_elements", "analogy_type"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 16. Pattern
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Pattern"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "name": {"type": "string"},
                                    "description": {"type": "string"},
                                    "pattern_type": {
                                        "type": "string",
                                        "enum": ["causal", "structural", "temporal", "statistical", "functional"]
                                    },
                                    "domains_observed": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "instance_count": {"type": "integer"},
                                    "generality": {
                                        "type": "string",
                                        "enum": ["domain_specific", "cross_domain", "universal"]
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "name", "description", "pattern_type"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 17. Mechanism
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Mechanism"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "name": {"type": "string"},
                                    "description": {"type": "string"},
                                    "components": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "interactions": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "input": {"type": "string"},
                                    "output": {"type": "string"},
                                    "level": {
                                        "type": "string",
                                        "enum": ["molecular", "cellular", "organismal", "population", "social", "physical"]
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "name", "description"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 18. Model
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Model"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "name": {"type": "string"},
                                    "description": {"type": "string"},
                                    "model_type": {
                                        "type": "string",
                                        "enum": ["mathematical", "computational", "statistical", "conceptual", "physical", "animal"]
                                    },
                                    "target_system": {"type": "string"},
                                    "key_parameters": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "simplifications": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "validation_status": {"type": "string"}
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "name", "description", "model_type", "target_system"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 19. ModelEvaluation
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "ModelEvaluation"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "evaluation_type": {
                                        "type": "string",
                                        "enum": ["predictive_accuracy", "explanatory_power", "generalization", "robustness", "comparison"]
                                    },
                                    "datasets_tested": {
                                        "type": "array",
                                        "items": {"type": "object"}
                                    },
                                    "metrics": {
                                        "type": "array",
                                        "items": {"type": "object"}
                                    },
                                    "failure_domains": {
                                        "type": "array",
                                        "items": {"type": "object"}
                                    },
                                    "comparison_to": {
                                        "type": "array",
                                        "items": {"type": "object"}
                                    },
                                    "overfitting_indicators": {"type": "object"},
                                    "evaluation_date": {"type": "string"}
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "evaluation_type", "metrics"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 20. Agent
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Agent"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "name": {"type": "string"},
                                    "agent_type": {
                                        "type": "string",
                                        "enum": ["individual", "research_group", "institution", "community", "ai_system"]
                                    },
                                    "identifier": {"type": "string"},
                                    "affiliation": {"type": "string"},
                                    "domain_expertise": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "name", "agent_type"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 21. Document
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Document"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "title": {"type": "string"},
                                    "document_type": {
                                        "type": "string",
                                        "enum": ["journal_article", "preprint", "book", "chapter", "thesis", "report", "conference_paper"]
                                    },
                                    "doi": {"type": "string"},
                                    "publication_date": {"type": "string"},
                                    "venue": {"type": "string"},
                                    "authors": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "title", "document_type"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 22. OpenQuestion
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "OpenQuestion"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "text": {"type": "string"},
                                    "gap_type": {
                                        "type": "string",
                                        "enum": ["empirical", "theoretical", "methodological", "integrative"]
                                    },
                                    "importance": {"type": "number", "minimum": 0, "maximum": 1},
                                    "tractability": {"type": "number", "minimum": 0, "maximum": 1},
                                    "blocking_factors": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "text", "gap_type"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 23. NegativeResult
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "NegativeResult"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "description": {"type": "string"},
                                    "result_type": {
                                        "type": "string",
                                        "enum": ["null_result", "failed_replication", "refutation", "negative_correlation", "ineffective_intervention"]
                                    },
                                    "original_expectation": {"type": "string"},
                                    "implications": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "quality_assessment": {"type": "string"}
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "description", "result_type"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 24. Contradiction
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Contradiction"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "description": {"type": "string"},
                                    "contradiction_type": {
                                        "type": "string",
                                        "enum": ["logical", "empirical", "methodological", "interpretive"]
                                    },
                                    "resolution_status": {
                                        "type": "string",
                                        "enum": ["unresolved", "explained", "one_refuted", "both_reconciled"]
                                    },
                                    "proposed_resolution": {"type": "string"}
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "description", "contradiction_type", "resolution_status"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 25. Rebuttal
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "Rebuttal"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "content": {"type": "string"},
                                    "rebuttal_type": {
                                        "type": "string",
                                        "enum": ["undercutting", "undermining", "overriding"]
                                    },
                                    "triggering_condition": {"type": "string"},
                                    "strength": {"type": "number", "minimum": 0, "maximum": 1}
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "content", "rebuttal_type"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 26. ReasoningStrategy
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "ReasoningStrategy"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "name": {"type": "string"},
                                    "description": {"type": "string"},
                                    "strategy_type": {
                                        "type": "string",
                                        "enum": ["hypothesis_generation", "evidence_evaluation", "theory_comparison", "anomaly_resolution", "synthesis"]
                                    },
                                    "applicable_contexts": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "limitations": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "name", "description", "strategy_type"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 27. InferenceChain
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "InferenceChain"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "description": {"type": "string"},
                                    "chain_length": {"type": "integer"},
                                    "compound_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "weakest_link": {"type": "object"},
                                    "propagation_method": {
                                        "type": "string",
                                        "enum": ["multiplicative", "min", "weighted", "bayesian"]
                                    },
                                    "sensitivity_analysis": {
                                        "type": "array",
                                        "items": {"type": "object"}
                                    },
                                    "assumption_count": {"type": "integer"},
                                    "critical_assumptions": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "description", "chain_length", "compound_confidence"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    },

                    # 28. SensitivityNode
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "const": "SensitivityNode"},
                            "id": {"type": "string"},
                            "properties": {
                                "type": "object",
                                "properties": {
                                    "source_doc_id": {"type": "string"},
                                    "source_location": {"type": "string"},
                                    "extraction_confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                    "text_span": {"type": "string"},
                                    "analysis_type": {
                                        "type": "string",
                                        "enum": ["premise_sensitivity", "assumption_sensitivity", "evidence_sensitivity", "method_sensitivity"]
                                    },
                                    "target_claim_id": {"type": "string"},
                                    "sensitivity_map": {
                                        "type": "array",
                                        "items": {"type": "object"}
                                    },
                                    "robustness_score": {"type": "number", "minimum": 0, "maximum": 1},
                                    "critical_inputs": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    },
                                    "break_points": {
                                        "type": "array",
                                        "items": {"type": "object"}
                                    }
                                },
                                "required": ["source_doc_id", "source_location", "extraction_confidence", "analysis_type", "target_claim_id", "sensitivity_map"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["type", "id", "properties"],
                        "additionalProperties": False
                    }
                ]
            }
        },

        "relationships": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": [
                            "SUPPORTS", "REFUTES", "JUSTIFIES", "HAS_PREMISE", "HAS_CONCLUSION",
                            "HAS_WARRANT", "REBUTS", "ASSUMES", "TESTS", "PRODUCES",
                            "USES_METHOD", "ADDRESSES", "GENERATES", "PART_OF", "EXTENDS",
                            "SUPERSEDES", "CONTRADICTS", "ANOMALOUS_TO", "ANALOGOUS_TO",
                            "INSTANTIATES", "TRANSFERS_TO", "PROPOSED_BY", "AUTHORED_BY",
                            "CITED_BY", "EXTRACTED_FROM", "DEFINES", "EVALUATES",
                            "OUTPERFORMS", "FAILS_ON", "HAS_CHAIN_STEP",
                            "PROPAGATES_UNCERTAINTY_TO", "SENSITIVE_TO", "ROBUST_ACROSS",
                            "BELIEVED_BY", "CONSENSUS_IN"
                        ]
                    },
                    "source_id": {"type": "string"},
                    "target_id": {"type": "string"},
                    "properties": {"type": "object"}
                },
                "required": ["type", "source_id", "target_id", "properties"],
                "additionalProperties": False
            }
        }
    },
    "required": ["nodes", "relationships"],
    "additionalProperties": False
}
