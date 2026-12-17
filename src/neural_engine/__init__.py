"""spaCy Neural Engine: adaptive runtime for ``nlp.pipe()``."""

from .profiler import ENGINE_VERSION as __version__
from .bypass_manager import BypassDecision, BypassManager
from .engine import ExtractorNotPicklableWarning, NeuralEngine, RunMetrics
from .scheduler import IntelligentScheduler
from .smart_cache import SmartCache
from .verification import Mismatch, VerifyReport
from .worker_pool import ExtractorError, WorkerCrashedError, WorkerError

__all__ = [
    "NeuralEngine",
    "RunMetrics",
    "BypassManager",
    "BypassDecision",
    "IntelligentScheduler",
    "SmartCache",
    "ExtractorNotPicklableWarning",
    "ExtractorError",
    "WorkerError",
    "WorkerCrashedError",
    "VerifyReport",
    "Mismatch",
    "__version__",
]
