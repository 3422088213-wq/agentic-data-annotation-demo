import json
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional


@dataclass
class AnnotationProposal:
    """Structured output schema proposed by the AI assistant."""
    sample_id: str
    suggested_label: str
    confidence: float
    recommended_model: str
    parameters: Dict[str, Any]
    requires_human_review: bool = True


class AgenticAnnotationHelper:
    """
    Simulates an AI agent proposing structured annotation parameters
    while keeping the final decision with the human researcher.
    """

    def __init__(self, confidence_threshold: float = 0.85):
        self.confidence_threshold = confidence_threshold
        self.audit_log: List[Dict[str, Any]] = []

    def propose_annotation(self, sample_id: str, metadata: Dict[str, Any]) -> AnnotationProposal:
        """Generate a structured tool-call proposal based on sample metadata."""
        modality = metadata.get("modality", "microscopy")
        signal_noise_ratio = metadata.get("snr", 0.9)

        if modality == "microscopy" and signal_noise_ratio >= 0.8:
            model = "SAM-ViT-H"
            params = {"points_per_side": 32, "pred_iou_thresh": 0.88}
            confidence = 0.92
        else:
            model = "Cellpose-Cyto2"
            params = {"diameter": 30, "flow_threshold": 0.4}
            confidence = 0.78

        return AnnotationProposal(
            sample_id=sample_id,
            suggested_label="target_region_segmented",
            confidence=confidence,
            recommended_model=model,
            parameters=params,
            requires_human_review=True,
        )

    def apply_human_decision(
        self, proposal: AnnotationProposal, approved: bool, human_override: Optional[Dict[str, Any]] = None
    ) -> str:
        """Record final human-in-the-loop decision as structured JSON."""
        final_params = human_override if human_override else proposal.parameters
        record = {
            "sample_id": proposal.sample_id,
            "ai_proposal": asdict(proposal),
            "human_approved": approved,
            "final_parameters": final_params,
        }
        self.audit_log.append(record)
        return json.dumps(record, indent=2)


if __name__ == "__main__":
    agent = AgenticAnnotationHelper(confidence_threshold=0.85)
    sample_meta = {"modality": "microscopy", "snr": 0.91}

    proposal = agent.propose_annotation(sample_id="IMG_0042", metadata=sample_meta)
    final_output = agent.apply_human_decision(proposal=proposal, approved=True)
    print(final_output)
