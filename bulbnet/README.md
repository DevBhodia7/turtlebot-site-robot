# BulbNet – custom CNN for counting light bulbs

BulbNet was designed and trained from scratch for this project instead of fine-tuning a pre-trained
detector. It is a small anchor-free detector in the style of CenterNet: a residual encoder–decoder
takes a 320 × 320 image and outputs, at stride 4 (80 × 80), a heat map with one peak per bulb, the box
size and a sub-cell offset. The bulb count is the number of heat-map peaks, which keeps touching bulbs apart.

![BulbNet on the Material Storage card: three bulbs boxed, the candle ignored](../docs/bulbnet_card.jpg)

## Folder

```
training/ECTE477_BulbNet_Colab.ipynb   training notebook (data, augmentation, network, training,
                                       validation, threshold selection, ONNX export)
evaluation/bulbnet_confusion.py    confusion matrices with the robot's own detector; run inside the
                                   notebook after training: %run -i bulbnet_confusion.py
results/training_curves.png        training loss and validation measures per epoch
lab_test_photos/                   held-out photos of the lab's printed bulb sheets and marker cards,
                                   never used for training or tuning (the expected count is in each name)
```

The deployed model and its settings are in `construction_robot/models/` (`bulbnet.onnx`, and
`bulbnet.json` with score threshold 0.45 and tiles [1, 2]). The ROS 2 node that runs it on the robot is
`construction_robot/construction_robot/bulb_counter.py`.

## Training (summary)

* Data: the course's Roboflow light-bulb dataset, merged into one class "bulb", plus generated
  lab-style images (several bulbs printed on a sheet, small photos on a wall), recoloured bulbs,
  mosaic, low-resolution camera blur and bulb-free negatives (marker cards, cardboard, cables).
* 90 epochs, batch 32, AdamW with a one-cycle schedule (peak learning rate 2 × 10⁻³), mixed precision,
  on a laptop NVIDIA RTX 5070 Ti.
* Loss: heat-map focal loss + offset L1 + 0.1 × size L1.
* Final validation: detection F1 0.937 at IoU 0.5, exact count on 90.8 % of the dataset images and
  84.2 % of the lab-style composites, and no detections on bulb-free images.

![Training loss per epoch, and the validation measures every five epochs](results/training_curves.png)

## Run the model on one image

With ROS 2 sourced and the package built (`bulb_counter.py` imports `rclpy`), from the repository root:

```python
import cv2
from construction_robot import bulb_counter as bc
det = bc.load_detector('construction_robot/models/bulbnet.onnx')
boxes = det(cv2.imread('bulbnet/lab_test_photos/pendants_4bulbs.jpg'))
print(len(boxes), 'bulbs')                             # 4
```
