"""Command-line entry point for cancer-type classification evaluation."""
from runpy import run_module

if __name__ == "__main__":
    run_module("classify", run_name="__main__")
