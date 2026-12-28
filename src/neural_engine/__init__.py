"""spaCy Neural Engine: adaptive runtime for ``nlp.pipe()``."""

from .profiler import ENGINE_VERSION as __version__
from .adapter import ProjectionWarning, model_fingerprint
from .bypass_manager import BypassDecision, BypassManager
from .engine import CustomComponentWarning, ExtractorNotPicklableWarning, NeuralEngine, RunMetrics
from .scheduler import IntelligentScheduler
from .smart_cache import SmartCache
from .verification import Mismatch, VerifyReport
from .worker_pool import ExtractorError, ModelMismatchError, WorkerCrashedError, WorkerError, WorkerHungError

__all__ = [
    "NeuralEngine",
    "RunMetrics",
    "BypassManager",
    "BypassDecision",
    "IntelligentScheduler",
    "SmartCache",
    "CustomComponentWarning",
    "ExtractorNotPicklableWarning",
    "ProjectionWarning",
    "ExtractorError",
    "WorkerError",
    "WorkerCrashedError",
    "WorkerHungError",
    "ModelMismatchError",
    "model_fingerprint",
    "VerifyReport",
    "Mismatch",
    "__version__",
]
