"""Entry point for the Windows GUI build.

PyInstaller targets this file (one-shot, no module import gymnastics).
Keep it skinny — anything here also lands in the frozen exe.
"""
from app.gui import main


if __name__ == "__main__":
    main()
