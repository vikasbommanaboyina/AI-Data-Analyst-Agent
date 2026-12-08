
import json
from functools import wraps


class ExecutionGuard:

    def __init__(
        self,
        max_calls_per_request=8,
        max_calls_per_tool=3
    ):

        if max_calls_per_request < 1:
            raise ValueError("Invalid request limit")

        if max_calls_per_tool < 1:
            raise ValueError("Invalid tool limit")

        self.max_calls_per_request = max_calls_per_request
        self.max_calls_per_tool = max_calls_per_tool

        self.allowed_tools = set()

        self.begin_request()


    # --------------------------------
    # RESET REQUEST EXECUTION STATE
    # --------------------------------

    def begin_request(self):

        self.total_calls = 0
        self.tool_counts = {}
        self.seen_calls = set()
        self.call_log = []


    # --------------------------------
    # BLOCKED TOOL RESPONSE
    # --------------------------------

    def blocked_response(self, tool_name, reason):

        print(f"\n[TOOL BLOCKED] {tool_name}: {reason}")

        return json.dumps({

            "status": "blocked",
            "tool": tool_name,
            "message": reason

        }, indent=2)


    # --------------------------------
    # PROTECT PYTHON FUNCTIONS
    # --------------------------------

    def protect(self, func):

        tool_name = func.__name__

        self.allowed_tools.add(tool_name)

        @wraps(func)
        def wrapper(*args, **kwargs):

            # 1. Verify tool permission
            if tool_name not in self.allowed_tools:

                return self.blocked_response(
                    tool_name,
                    "Tool is not registered."
                )

            # 2. Identify the requested operation
            call_signature = json.dumps(
                {
                    "tool": tool_name,
                    "args": args,
                    "kwargs": kwargs
                },
                sort_keys=True,
                default=str
            )

            # 3. Check total execution limit
            if self.total_calls >= self.max_calls_per_request:

                return self.blocked_response(
                    tool_name,
                    "Maximum tool calls per request reached."
                )

            # 4. Prevent identical calls
            if call_signature in self.seen_calls:

                return self.blocked_response(
                    tool_name,
                    "Identical tool call already executed."
                )

            # 5. Check individual tool limit
            current_count = self.tool_counts.get(
                tool_name, 0
            )

            if current_count >= self.max_calls_per_tool:

                return self.blocked_response(
                    tool_name,
                    "Maximum executions for this tool reached."
                )

            # 6. Record permitted execution
            self.total_calls += 1

            self.tool_counts[tool_name] = current_count + 1

            self.seen_calls.add(call_signature)

            self.call_log.append({

                "tool": tool_name,
                "call_number": self.total_calls,
                "status": "executing"

            })

            print(
                f"\n[EXECUTION GUARD] "
                f"{self.total_calls}/"
                f"{self.max_calls_per_request}"
            )

            # 7. Execute protected function
            return func(*args, **kwargs)

        return wrapper


    # --------------------------------
    # EXECUTION SUMMARY
    # --------------------------------

    def get_usage(self):

        return {

            "total_calls": self.total_calls,

            "maximum_calls": self.max_calls_per_request,

            "tool_counts": self.tool_counts.copy(),

            "executed_tools": list(self.call_log)

        }
