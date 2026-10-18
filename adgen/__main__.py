"""python -m adgen [--port 8010]"""
import argparse

import uvicorn

from .app import create_app

parser = argparse.ArgumentParser(prog="adgen")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8010)
args = parser.parse_args()
uvicorn.run(create_app(), host=args.host, port=args.port)
