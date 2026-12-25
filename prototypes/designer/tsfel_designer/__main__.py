"""python -m tsfel_designer: check the setup."""

import argparse
import sys

from .setup_check import check_setup


def main():
    parser = argparse.ArgumentParser(prog="python -m tsfel_designer", description="Check what the designer needs.")
    parser.add_argument("model", nargs="?", help="the model that you want to use, such as anthropic:claude-opus-5-6")
    parser.add_argument("--sandbox", choices=["docker", "process"], default="docker")
    parser.add_argument("--call", action="store_true", help="send one short message to the model, to test the key")
    parser.add_argument("--build", action="store_true", help="build the Docker image now, if it is missing")
    arguments = parser.parse_args()
    setup = check_setup(arguments.model, sandbox=arguments.sandbox, call=arguments.call, build=arguments.build)
    print(setup)
    sys.exit(0 if setup.ready else 1)


if __name__ == "__main__":
    main()
