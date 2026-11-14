"""
MedVision API Server Entry Point
=================================

Usage:
    python serve.py --checkpoint path/to/best_model.pt --port 8000
"""

import argparse

import uvicorn

from medvision.serving.api import create_app


def main():
    parser = argparse.ArgumentParser(description="MedVision API Server")
    parser.add_argument("--model", default="medvit_base", help="Model name")
    import os
    default_ckpt = "artifacts/models/medvit_chestxray14_final.pth" if os.path.exists("artifacts/models/medvit_chestxray14_final.pth") else None
    parser.add_argument("--checkpoint", default=default_ckpt, help="Path to model checkpoint")
    parser.add_argument("--num-classes", type=int, default=14, help="Number of classes")
    parser.add_argument("--task-type", default="multilabel", help="Task type")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--workers", type=int, default=1, help="Number of workers")

    args = parser.parse_args()

    app = create_app(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        num_classes=args.num_classes,
        task_type=args.task_type,
    )

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
