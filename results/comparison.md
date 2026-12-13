# Model comparison (test set)

| Model | Parameters | Epochs (best) | Train time (min) | Test accuracy | Test macro-F1 | Macro-F1 (blur) | Macro-F1 (noise) | Macro-F1 (dark) | Macro-F1 (jpeg) |
|---|---|---|---|---|---|---|---|---|---|
| resnet18 | 11,181,642 | 10 (10) | 37.84 | 0.9949 | 0.9935 | 0.6657 | 0.2148 | 0.9952 | 0.9446 |
| simple_cnn | 1,175,786 | 20 (17) | 138.72 | 0.9809 | 0.9754 | 0.2785 | 0.5068 | 0.9385 | 0.7584 |


## Per-class F1

                        resnet18  simple_cnn
Class (test F1)                             
Bacterial spot            0.9969      0.9860
Early blight              0.9834      0.9443
Late blight               0.9877      0.9586
Leaf Mold                 0.9896      0.9862
Septoria leaf spot        0.9963      0.9869
Spider mites              0.9960      0.9724
Target Spot               0.9976      0.9621
Yellow Leaf Curl Virus    0.9969      0.9944
Mosaic virus              0.9912      0.9655
Healthy                   1.0000      0.9979
