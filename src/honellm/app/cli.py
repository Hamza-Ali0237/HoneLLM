"""The `honellm` command."""

import argparse
import logging
import os
import signal
import sys
from importlib.metadata import version

from honellm import sandbox

EPILOG = """\
examples:
  honellm --model ~/models/honellm-f16.gguf
  honellm --server-url http://127.0.0.1:8080

The model and the server can also be set once, in ~/.config/honellm/config.toml:
  model = "~/models/honellm-f16.gguf"
  server = "~/llama.cpp/build/bin/llama-server"
"""


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="honellm", epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Describe one Python function. A small local model writes it, your examples test it, "
        "and the model gets three chances to fix it.")  # fmt: skip
    ap.add_argument("--model", metavar="FILE",
                    help="the model as a GGUF file (or HONELLM_MODEL, or the config file)")  # fmt: skip
    ap.add_argument("--server", metavar="PROGRAM",
                    help="the llama-server program of llama.cpp (or HONELLM_SERVER, or the config file, or "
                    "the PATH)")  # fmt: skip
    ap.add_argument("--server-url", metavar="URL",
                    help="use a llama.cpp server that is already running, and leave it running")  # fmt: skip
    ap.add_argument("--gpu-layers", type=int, default=0, metavar="N",
                    help="layers of the model to put on the GPU (default 0, processor only)")  # fmt: skip
    ap.add_argument("--colors", choices=("auto", "truecolor", "256"), default="auto",
                    help="colours to use (default: what the terminal reports)")  # fmt: skip
    sandbox.add_override(ap)
    ap.add_argument("--version", action="version", version=f"honellm {version('honellm')}")
    return ap


def prepare(args: argparse.Namespace):
    """What the app needs to run: the client and the sandbox layer, or what is missing."""
    from honellm.app.server import Client, Server, Setup, find_model, find_server
    from honellm.app.ui import notice

    try:
        layer = sandbox.best_layer()
    except sandbox.NoIsolation as e:
        return None, "none", ("no sandbox, so no code is run", f"{e}\n\n{notice()}")
    try:
        if args.server_url:
            return Client(args.server_url), layer, None
        return Server(find_server(args.server), find_model(args.model), args.gpu_layers), layer, None
    except Setup as e:
        return None, layer, ("not set up yet", str(e))


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.colors != "auto":
        os.environ["TEXTUAL_COLOR_SYSTEM"] = args.colors  # read when textual is imported
    try:
        from honellm.app.ui import HoneLLM
    except ModuleNotFoundError as e:
        sys.exit(f"The app needs the package {e.name}. Install it with: pip install -e '.[app]'")
    logging.getLogger("honellm.sandbox").addHandler(logging.NullHandler())  # the app shows the layer itself
    app = HoneLLM(*prepare(args))

    def leave(*_):  # the terminal was closed, or the app was asked to stop
        app.close_server()
        sys.exit(1)

    for name in ("SIGHUP", "SIGTERM"):
        signal.signal(getattr(signal, name), leave)
    try:
        app.run()
    finally:
        app.close_server()


if __name__ == "__main__":
    main()
