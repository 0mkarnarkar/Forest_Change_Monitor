# Forest Change Monitor: run report

- Data: `/Users/macbook/Downloads/forest_monitor-1/data/raw`; patches train=1084, val=254, test=300
- Cloud handling: per-pixel median of cloud-masked Sentinel-2 scenes (no cloud-removal network)
- Best validation: epoch 2, F1 0.202, IoU 0.113, threshold 0.80

## Test set, input = clear images (300 patches)
- Pixel: precision 0.883, recall 0.031, F1 0.060, IoU 0.031
- Boundary-tolerant (1 px): precision 0.907, recall 0.041, F1 0.079
- False-alarm area on patches with no Hansen loss: 0.0 ha
- Area agreement (ha): bolivia: predicted 563 vs Hansen 16046

## Reading these numbers
- Hansen labels are noisy 30 m Landsat; F1 of roughly 0.6-0.8 is realistic, not 0.95.
- Test region(s) were never seen in training. Look at `preview.png` for sample predictions.