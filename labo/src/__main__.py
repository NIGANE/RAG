from src.error import UsageError, DataValidation
from src.controller import Controller as ctr
from pathlib import Path
from typing import List
import fire
import sys


def hints():
    print("Usage: ...")


class Wrapper:
    def __init__(self, func, *args, **kwargs):
        self.func = func
        self.args = args
        self.kwargs = kwargs

    @property
    def __name__(self):
        return self.func.__name__

    def __call__(self, *args, **kwargs):
        return self.func(
            *self.args,
            *args,
            **(self.kwargs | kwargs)
        )


def main():
    data_path = Path("data")
    try:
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
    except UsageError as e:
        print(f"{e.__class__.__name__}: {e}", file=sys.stderr)
    #     hints()
        sys.exit(1)
    except DataValidation as e:
        print(f"{e.__class__.__name__}: {e}", file=sys.stderr)
        sys.exit(1)
    except TypeError as e:
        if ("multiple values for argument" in str(e)
                or "unexpected keyword argument" in str(e)):
            print(f"{e.__class__.__name__}: Invalid arguments",
                  file=sys.stderr)
    except BaseException as e:
        print(f"{e.__class__.__name__}: {e}", file=sys.stderr)
        sys.exit(1)


main()
