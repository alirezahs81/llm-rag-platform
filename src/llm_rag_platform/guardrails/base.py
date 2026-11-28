"""
Base classes for guardrails.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum
from datetime import datetime

from llm_rag_platform.config import load_guardrails_config


class GuardrailAction(str, Enum):
    """Action to take when guardrail triggers."""
    BLOCK = "block"
    MASK = "mask"
    ANONYMIZE = "anonymize"
    FLAG = "flag"
    REPAIR = "repair"
    APPEND = "append"
    LOG_ONLY = "log_only"


class GuardrailType(str, Enum):
    """Type of guardrail."""
    INPUT = "input"
    OUTPUT = "output"


@dataclass
class GuardrailResult:
    """Result of a guardrail check."""
    triggered: bool
    action: GuardrailAction
    message: str
    details: Dict[str, Any] = field(default_factory=dict)
    original_text: str = ""
    modified_text: str = ""
    severity: str = "medium"  # low, medium, high, critical
    rule_name: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "triggered": self.triggered,
            "action": self.action.value,
            "message": self.message,
            "details": self.details,
            "original_text": self.original_text,
            "modified_text": self.modified_text,
            "severity": self.severity,
            "rule_name": self.rule_name,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class GuardrailContext:
    """Context for guardrail evaluation."""
    text: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    is_query: bool = True  # True for input, False for output


class BaseGuardrail(ABC):
    """Abstract base class for guardrails."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_guardrails_config()
        self.name = self.__class__.__name__
        self.enabled = True
        self.action = GuardrailAction.BLOCK
        self.severity = "medium"
        self._setup()
    
    @abstractmethod
    def _setup(self):
        """Initialize guardrail-specific setup."""
        pass
    
    @abstractmethod
    def check(self, context: GuardrailContext) -> GuardrailResult:
        """Check text against guardrail."""
        pass
    
    def can_check(self, context: GuardrailContext) -> bool:
        """Check if this guardrail should run."""
        return self.enabled
    
    def _create_result(
        self,
        triggered: bool,
        message: str,
        action: GuardrailAction = None,
        original_text: str = "",
        modified_text: str = "",
        details: Dict[str, Any] = None,
        severity: str = "medium",
    ) -> GuardrailResult:
        """Create guardrail result."""
        return GuardrailResult(
            triggered=triggered,
            action=action or self.action,
            message=message,
            details=details or {},
            original_text=original_text,
            modified_text=modified_text or original_text,
            severity=severity,
            rule_name=self.name,
        )


class GuardrailPipeline:
    """Orchestrates multiple guardrails."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_guardrails_config()
        self.guardrails: List[BaseGuardrail] = []
        self.mode = self.config.get("mode", "async")
        self.fail_open = self.config.get("fail_open", False)
        self.timeout = self.config.get("timeout", 5.0)
        self.parallel = self.config.get("parallel", True)
        self._setup_guardrails()
    
    def _setup_guardrails(self):
        """Initialize default guardrails."""
        from llm_rag_platform.guardrails.pii import PIIGuardrail
        from llm_rag_platform.guardrails.injection import InjectionGuardrail
        from llm_rag_platform.guardrails.toxicity import ToxicityGuardrail
        from llm_rag_platform.guardrails.hallucination import HallucinationGuardrail
        from llm_rag_platform.guardrails.format import FormatGuardrail
        
        # Input guardrails
        input_config = self.config.get("input", {})
        if input_config.get("enabled", True):
            guards = input_config.get("guards", {})
            
            if guards.get("pii", {}).get("enabled", True):
                self.guardrails.append(PIIGuardrail(guards["pii"]))
            
            if guards.get("injection", {}).get("enabled", True):
                self.guardrails.append(InjectionGuardrail(guards["injection"]))
            
            if guards.get("toxicity", {}).get("enabled", True):
                self.guardrails.append(ToxicityGuardrail(guards["toxicity"]))
            
            if guards.get("off_topic", {}).get("enabled", False):
                from llm_rag_platform.guardrails.off_topic import OffTopicGuardrail
                self.guardrails.append(OffTopicGuardrail(guards["off_topic"]))
            
            if guards.get("length", {}).get("enabled", True):
                from llm_rag_platform.guardrails.length import LengthGuardrail
                self.guardrails.append(LengthGuardrail(guards["length"]))
            
            if guards.get("blocklist", {}).get("enabled", True):
                from llm_rag_platform.guardrails.blocklist import BlocklistGuardrail
                self.guardrails.append(BlocklistGuardrail(guards["blocklist"]))
        
        # Output guardrails
        output_config = self.config.get("output", {})
        if output_config.get("enabled", True):
            guards = output_config.get("guards", {})
            
            if guards.get("hallucination", {}).get("enabled", True):
                self.guardrails.append(HallucinationGuardrail(guards["hallucination"]))
            
            if guards.get("factual_consistency", {}).get("enabled", True):
                from llm_rag_platform.guardrails.factual import FactualConsistencyGuardrail
                self.guardrails.append(FactualConsistencyGuardrail(guards["factual_consistency"]))
            
            if guards.get("format", {}).get("enabled", True):
                self.guardrails.append(FormatGuardrail(guards["format"]))
            
            if guards.get("pii_output", {}).get("enabled", True):
                from llm_rag_platform.guardrails.pii import PIIGuardrail
                self.guardrails.append(PIIGuardrail(guards["pii_output"]))
            
            if guards.get("toxicity_output", {}).get("enabled", True):
                self.guardrails.append(ToxicityGuardrail(guards["toxicity_output"]))
            
            if guards.get("length_output", {}).get("enabled", True):
                from llm_rag_platform.guardrails.length import LengthGuardrail
                self.guardrails.append(LengthGuardrail(guards["length_output"]))
            
            if guards.get("citations", {}).get("enabled", True):
                from llm_rag_platform.guardrails.citations import CitationGuardrail
                self.guardrails.append(CitationGuardrail(guards["citations"]))
    
    def add_guardrail(self, guardrail: BaseGuardrail):
        """Add a custom guardrail."""
        self.guardrails.append(guardrail)
    
    def remove_guardrail(self, name: str):
        """Remove guardrail by name."""
        self.guardrails = [g for g in self.guardrails if g.name != name]
    
    def check_input(self, text: str, context: Optional[Dict[str, Any]] = None) -> List[GuardrailResult]:
        """Check input text against all input guardrails."""
        guardrail_context = GuardrailContext(
            text=text,
            is_query=True,
            metadata=context or {},
        )
        
        results = []
        for guardrail in self.guardrails:
            if guardrail.can_check(guardrail_context):
                try:
                    result = guardrail.check(guardrail_context)
                    results.append(result)
                    
                    # Handle blocking actions
                    if result.triggered and result.action == GuardrailAction.BLOCK:
                        if not self.fail_open:
                            break
                except Exception as e:
                    results.append(GuardrailResult(
                        triggered=True,
                        action=GuardrailAction.BLOCK,
                        message=f"Guardrail error: {str(e)}",
                        severity="critical",
                        rule_name=guardrail.name,
                    ))
        
        return results
    
    def check_output(self, text: str, context: Optional[Dict[str, Any]] = None) -> List[GuardrailResult]:
        """Check output text against all output guardrails."""
        guardrail_context = GuardrailContext(
            text=text,
            is_query=False,
            metadata=context or {},
        )
        
        results = []
        modified_text = text
        
        for guardrail in self.guardrails:
            if guardrail.can_check(guardrail_context):
                try:
                    # Update context with modified text for subsequent guardrails
                    guardrail_context.text = modified_text
                    
                    result = guardrail.check(guardrail_context)
                    results.append(result)
                    
                    # Apply modifications
                    if result.modified_text != result.original_text:
                        modified_text = result.modified_text
                        guardrail_context.text = modified_text
                    
                    # Handle blocking
                    if result.triggered and result.action == GuardrailAction.BLOCK:
                        if not self.fail_open:
                            break
                except Exception as e:
                    results.append(GuardrailResult(
                        triggered=True,
                        action=GuardrailAction.BLOCK,
                        message=f"Guardrail error: {str(e)}",
                        severity="critical",
                        rule_name=guardrail.name,
                    ))
        
        return results
    
    def apply_modifications(self, text: str, results: List[GuardrailResult]) -> str:
        """Apply all modifications from results."""
        modified = text
        for result in results:
            if result.modified_text != result.original_text:
                modified = result.modified_text
        return modified
    
    def get_violations(self, results: List[GuardrailResult]) -> List[GuardrailResult]:
        """Filter only triggered violations."""
        return [r for r in results if r.triggered]
    
    def has_blocking_violation(self, results: List[GuardrailResult]) -> bool:
        """Check if any blocking violations exist."""
        return any(r.triggered and r.action == GuardrailAction.BLOCK for r in results)