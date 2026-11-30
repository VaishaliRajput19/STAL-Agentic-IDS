Share of held-out (zero-day) flows flagged at each model's own Alert threshold (~1% benign FPR).
'detector_only' = caught by the anomaly detector but missed by the classifier: the ceiling on what fusion can add.

                                           detector_only  classifier_only   both
dataset    detector         classifier                                          
cicids2017 isolation_forest lightgbm               0.004            0.442  0.008
                            mlp                    0.003            0.198  0.008
                            random_forest          0.003            0.472  0.009
                            xgboost                0.003            0.422  0.009
           knn              lightgbm               0.169            0.204  0.246
                            mlp                    0.244            0.036  0.171
                            random_forest          0.140            0.205  0.276
                            xgboost                0.184            0.199  0.232
ciciot2023 isolation_forest lightgbm               0.010            0.178  0.655
                            mlp                    0.023            0.074  0.642
                            random_forest          0.028            0.104  0.638
                            xgboost                0.015            0.140  0.651
           knn              lightgbm               0.016            0.174  0.659
                            mlp                    0.020            0.062  0.654
                            random_forest          0.036            0.103  0.638
                            xgboost                0.022            0.138  0.653