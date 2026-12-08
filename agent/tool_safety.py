
import json
import logging

from functools import wraps


# Configure logging
logger = logging.getLogger(__name__)


def safe_tool(func):
    """
    Decorator that protects analytical tools
    from unhandled exceptions.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):

        try:

            # Execute the original function
            result = func(*args, **kwargs)

            # Convert JSON strings back to Python objects
            if isinstance(result, str):

                try:
                    result = json.loads(result)

                except json.JSONDecodeError:
                    pass

            # Detect errors returned by existing tools
            if isinstance(result, dict) and "error" in result:

                return json.dumps({
                    "status": "error",
                    "tool": func.__name__,
                    "message": result["error"]
                }, indent=2, default=str)

            # Successful tool execution
            return json.dumps({

                "status": "success",
                "tool": func.__name__,
                "result": result

            }, indent=2, default=str)


        except (ValueError, TypeError, KeyError) as error:

            # Expected input or validation errors
            return json.dumps({

                "status": "error",
                "tool": func.__name__,
                "error_type": type(error).__name__,
                "message": str(error)

            }, indent=2)


        except Exception:

            # Unexpected application errors
            logger.exception(
                "Unexpected error in tool: %s",
                func.__name__
            )

            return json.dumps({

                "status": "error",
                "tool": func.__name__,
                "error_type": "InternalToolError",
                "message": (
                    "An unexpected internal error occurred. "
                    "Check the application logs."
                )

            }, indent=2)


    return wrapper
