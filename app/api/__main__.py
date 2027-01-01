"""Start the web app: ``python -m app.api``, then open http://127.0.0.1:8000."""

import argparse
import logging
import os

from dotenv import load_dotenv

# The CRAG thresholds and Hugging Face options are read straight from the environment,
# so .env has to be loaded before the modules that use them.
load_dotenv()
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import uvicorn  # noqa: E402

from app.api.main import create_app  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AMCRAG web app")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Use 0.0.0.0 to let other devices on your network connect. There is no login.",
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # The page checks on Ollama regularly
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
