from pathlib import Path
from importlib.util import find_spec
from typing import List, Callable, Any
import sys


class Wrapper:
    """Wrap a callable with predefined positional and keyword arguments."""

    def __init__(self, func: Callable, *args: Any, **kwargs: Any) -> None:
        """Initialize the wrapper with a callable and predefined arguments.

        Args:
            func: Callable to be executed.
            *args: Positional arguments to pass to the callable.
            **kwargs: Keyword arguments to pass to the callable.
        """
        self.func = func
        self.args = args
        self.kwargs = kwargs

    @property
    def __name__(self) -> str:
        """Expose the name of the wrapped callable.

        Returns:
            str: Name of the wrapped function.
        """
        return self.func.__name__

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the wrapped callable with predefined and additional
        arguments.

        Args:
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            Any: Result returned by the wrapped callable.
        """
        return self.func(
            *self.args,
            *args,
            **(self.kwargs | kwargs)
        )


def main() -> None:
    """Initialize the application and dispatch the requested CLI action.
    """
    data_path = Path("data")
    try:
        err: Callable = lambda name: f"Missing module '{name}'"
        for n in ("pydantic", "django", "fire",
                  "torch", "tqdm", "transformers"):
            if not module(n):
                raise ModuleNotFoundError(err(n))
        from src.error import UsageError
        from src.controller import Controller as ctr
        import fire
        allowed_actions: List[str] = [
            'index', 'search', 'search_dataset', 'answer',
            'answer_dataset', 'evaluate', 'runserver'
            ]
        if (len(sys.argv) == 1):
            raise UsageError("not enough args")

        if sys.argv[1].strip().lower() not in allowed_actions:
            raise UsageError(f"unknown action '{sys.argv[1]}'")

        fire.Fire({
            "index": Wrapper(ctr.index, path=data_path),
            "search": Wrapper(ctr.search, path=data_path),
            "search_dataset": Wrapper(ctr.search_dataset, path=data_path),
            "answer": Wrapper(ctr.answer, path=data_path),
            "answer_dataset": Wrapper(ctr.answer_dataset, path=data_path),
            "evaluate": ctr.evaluate,
            'runserver': ctr.api,
        })
    except TypeError as e:
        if ("multiple values for argument" in str(e)
                or "unexpected keyword argument" in str(e)):
            print(f"{e.__class__.__name__}: Invalid arguments",
                  file=sys.stderr)
    except BaseException as e:
        print(f"{e.__class__.__name__}: {e}", file=sys.stderr)
        sys.exit(1)


def module(name: str) -> bool:
    """Check whether a Python module is available for import.

    Args:
        name: Name of the module to check.

    Returns:
        bool: True if the module can be located, False otherwise.
    """
    return bool(find_spec(name))


if __name__ == '__main__':
    main()
