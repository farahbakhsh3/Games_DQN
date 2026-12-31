import argparse


class ToggleAction(argparse.Action):
    """``--flag`` / ``--no-flag`` pair.

    Same behaviour as ``argparse.BooleanOptionalAction`` (which only exists on Python 3.9+),
    so the project also works on older interpreters.
    """

    def __init__(self, option_strings, dest, default=None, required=False, help=None):
        names = []
        for option in option_strings:
            names.append(option)
            if option.startswith("--"):
                names.append("--no-" + option[2:])
        super().__init__(option_strings=names, dest=dest, nargs=0, default=default,
                         required=required, help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        if option_string in self.option_strings:
            setattr(namespace, self.dest, not option_string.startswith("--no-"))

    def format_usage(self):
        return " | ".join(self.option_strings)
