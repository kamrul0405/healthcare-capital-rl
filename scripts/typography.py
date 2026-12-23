"""Shared print typography. Font files stay on the rendering machine."""

from warnings import warn

from matplotlib import font_manager


def print_family():
    installed = set(font_manager.get_font_names())
    for family in ("Times New Roman", "Liberation Serif", "STIXGeneral"):
        if family in installed:
            if family != "Times New Roman":
                warn(f"Times New Roman is unavailable. Rendering a preview with {family}.")
            return family
    raise RuntimeError("Install Times New Roman to reproduce the print figures.")


FAMILY = print_family()
