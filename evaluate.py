"""
MedVision Evaluation Entry Point
=================================

Usage:
    python evaluate.py model.checkpoint=path/to/best_model.pt
"""

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from medvision.data.pipeline import UnifiedDataPipeline
from medvision.evaluation.metrics import compute_medical_metrics
from medvision.models.factory import create_model
from medvision.utils.logging import get_logger, setup_logging


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Evaluate a trained model on all datasets."""
    setup_logging(level="INFO")
    logger = get_logger(__name__)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = create_model(
        model_name=cfg.model.name,
        num_classes=cfg.model.get("num_classes", 14),
        checkpoint_path=cfg.model.get("checkpoint", None),
    )
    model.to(device)
    model.eval()

    logger.info(f"Loaded model: {cfg.model.name}")

    # Create data pipeline
    pipeline = UnifiedDataPipeline(
        datasets_config=OmegaConf.to_container(cfg.data.datasets, resolve=True),
        batch_size=cfg.training.get("batch_size", 32) * 2,
        num_workers=cfg.training.get("num_workers", 4),
        img_size=cfg.model.get("img_size", 224),
    )

    val_loaders = pipeline.get_val_loaders()

    # Evaluate each dataset
    all_results = {}
    for ds_name, loader in val_loaders.items():
        logger.info(f"\nEvaluating: {ds_name}")

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(device)
                labels = batch["label"]

                use_tta = cfg.get("use_tta", True)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    outputs = model(images)
                    if use_tta:
                        # Test-Time Augmentation: average predictions of original + horizontal flip
                        images_flip = torch.flip(images, dims=[3])
                        outputs_flip = model(images_flip)
                        outputs = (outputs + outputs_flip) / 2.0

                all_preds.append(outputs.cpu())
                all_labels.append(labels)

        preds = torch.cat(all_preds)
        labels = torch.cat(all_labels)

        ds_info = pipeline.get_dataset_info().get(ds_name, {})
        task_type = ds_info.get("task_type", "multiclass")

        metrics = compute_medical_metrics(preds, labels, task_type=task_type)
        all_results[ds_name] = metrics

        logger.info(f"Results for {ds_name}:")
        for k, v in sorted(metrics.items()):
            logger.info(f"  {k}: {v:.4f}")

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    for ds_name, metrics in all_results.items():
        auroc = metrics.get("auroc_mean", metrics.get("auroc", "N/A"))
        logger.info(f"  {ds_name}: AUROC={auroc}")


if __name__ == "__main__":
    main()
