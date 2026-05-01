"""GUI entrypoint: `python -m mvsuite.gui.app` or `mvsuite-gui`."""

from __future__ import annotations

import sys

from mvsuite.util.logging import configure as configure_logging
from mvsuite.util.logging import env_log_level


def main() -> int:
    configure_logging(level=env_log_level())

    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        sys.stderr.write(
            "PySide6 is not installed. Install the 'gui' extra: "
            "`pip install mvsuite[gui]` or use the conda environment.\n"
        )
        return 2

    from mvsuite.gui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Music Video Suite")
    app.setOrganizationName("mvsuite")

    window = MainWindow()
    window.resize(1500, 900)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
