import os

# Default recursion limit — can be overridden via MOBILE_USE_MAX_STEPS env var
# or via TaskRequestBuilder.with_max_steps().
# Reduced from 400 to 100 for local model setups to bound total execution time.
RECURSION_LIMIT = int(os.environ.get("MOBILE_USE_MAX_STEPS", "100"))

MAX_MESSAGES_IN_HISTORY = 25
EXECUTOR_MESSAGES_KEY = "executor_messages"
