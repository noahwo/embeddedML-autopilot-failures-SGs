"""Rule definitions shared across notebooks and scripts."""
from __future__ import annotations

from typing import List

# The raw rule definitions are plain dictionaries so callers can instantiate
# their own Rule dataclasses without creating circular dependencies.
RAW_RULES: List[dict[str, object]] = [
    {
        "meta": "Infrastructure Error",
        "extended": "CUDA Runtime Failure",
        "refined": "Remote CUDA runtime failure",
        "keywords": ["cuda error"],
    },
    {
        "meta": "Code Generation Error",
        "extended": "Generated Script Issues",
        "refined": "Generated script incomplete/invalid",
        "keywords": [
            {
                "_or": [
                    "not complete",
                    "generated script is not",
                    "please ensure the generated",
                    "valid code block",
                ]
            }
        ],
    },
    {
        "meta": "Python Runtime Error",
        "extended": "Indexing Error",
        "refined": "Axis or index out of bounds",
        "keywords": [
            {
                "_or": ["out of bounds", "axis ", "index "]
            }
        ],
        "exception_labels": ["IndexError", "ValueError"],
    },
    {
        "meta": "TensorFlow Lite Error",
        "extended": "Tensor Type Mismatch",
        "refined": "Input tensor dtype mismatch",
        "keywords": [
            "set tensor",
            {"_or": ["expected type", "got value of type"]},
        ],
        "exception_labels": ["ValueError"],
    },
    {
        "meta": "TensorFlow Lite Error",
        "extended": "Tensor Shape Mismatch",
        "refined": "Input tensor shape mismatch",
        "keywords": [
            "resizeinputtensor",
            {"_or": ["shape", "dimensional"]},
        ],
        "exception_labels": ["ValueError"],
    },
    {
        "meta": "TensorFlow Lite Error",
        "extended": "Tensor Arena Failure",
        "refined": "Arena allocation overflow",
        "keywords": [
            "tensor_arena",
            {"_or": ["allocatetensors failed", "failed to allocate"]},
            {"_not": ["timed out"]},
        ],
        "exception_labels": ["RuntimeError", "ValueError"],
    },
    {
        "meta": "Library Import Error",
        "extended": "Missing Import",
        "refined": "Module not found",
        "keywords": ["no module named"],
        "exception_labels": ["ModuleNotFoundError", "ImportError"],
    },
    {
        "meta": "Library Import Error",
        "extended": "Symbol Not Defined",
        "refined": "NameError library symbol",
        "keywords": ["is not defined"],
        "exception_labels": ["NameError"],
    },
    {
        "meta": "Library API Error",
        "extended": "Attribute Missing",
        "refined": "Library attribute unavailable",
        "keywords": ["has no attribute"],
        "exception_labels": ["AttributeError"],
    },
    {
        "meta": "Hardware Inference Error",
        "extended": "OpenCV Capture Failure",
        "refined": "Video device unavailable",
        "keywords": [
            {
                "_or": ["cap_v4l", "vidioc", "[ warn:0@", "opencv:"]
            }
        ],
        "exception_labels": ["TypeError", "ValueError", "OSError"],
    },
    {
        "meta": "Hardware Inference Error",
        "extended": "OpenCV DNN Failure",
        "refined": "OpenCV DNN inference error",
        "keywords": [
            {
                "_or": ["opencv(", "tfconv", "dnn"]
            }
        ],
        "exception_labels": ["cv2.error"],
    },
    {
        "meta": "Python Runtime Error",
        "extended": "Encoding Error",
        "refined": "Unicode decode failure",
        "keywords": [
            {
                "_or": ["unicodedecodeerror", "can't decode"]
            }
        ],
        "exception_labels": ["UnicodeDecodeError"],
    },
    {
        "meta": "Python Runtime Error",
        "extended": "Type Handling",
        "refined": "TypeError general",
        "keywords": ["typeerror"],
        "exception_labels": ["TypeError"],
    },
    {
        "meta": "Python Runtime Error",
        "extended": "Value Consistency",
        "refined": "ValueError general",
        "keywords": ["valueerror"],
        "exception_labels": ["ValueError"],
    },
    {
        "meta": "Filesystem Error",
        "extended": "Missing Path",
        "refined": "Missing file or directory",
        "keywords": [
            {
                "_or": ["no such file or directory", "filenotfounderror"]
            }
        ],
        "exception_labels": ["FileNotFoundError"],
    },
    {
        "meta": "Backend/Infrastructure Error",
        "extended": "Remote Execution Failure",
        "refined": "Backend connection lost",
        "keywords": [
            {
                "_or": [
                    "connectionerror",
                    "remotedisconnected",
                    "timed out",
                    "oserror: [errno",
                ]
            }
        ],
        "exception_labels": ["ConnectionError", "TimeoutError", "OSError"],
        "priority": 20,
    },
    {
        "meta": "Backend/Infrastructure Error",
        "extended": "HTTP Connection Failure",
        "refined": "HTTP retries exhausted",
        "keywords": [
            {
                "_or": [
                    "api connection error",
                    "ollamaexception",
                    "failed to establish a new connection",
                ]
            }
        ],
        "priority": 30,
    },
    {
        "meta": "Workflow Control Error",
        "extended": "Generator Aborted",
        "refined": "PySketchGenerator aborted",
        "keywords": [
            {
                "_or": [
                    "generator aborted",
                    "run aborted",
                    "pysketchgenerator run aborted",
                ]
            }
        ],
        "priority": 40,
    },
]

__all__ = ["RAW_RULES"]
