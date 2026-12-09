# EuroSAT Land-Use Classification

Klassifikation von Satellitenbildern (EuroSAT, 64×64 RGB) in 10 Landnutzungsklassen,
z. B. Wald, Fluss, Autobahn, Wohngebiet oder Ackerland.

Kaggle-Hackathon im Modul *Maschinelles Lernen*, Philipps-Universität Marburg (2026, Teamprojekt).
**Ergebnis: 99,1 % Accuracy** auf dem privaten Leaderboard, **6. Platz von 27 Teams** (Benchmark des Kurses: 78,5 %).

![Beispielbilder der 10 Klassen](images/samples.png)

![Leaderboard](leaderboard.png)

## Ansatz

- **Transfer Learning:** EfficientNet-B0, vortrainiert auf ImageNet; neue Ausgabeschicht für 10 Klassen
- **Augmentation:** Spiegeln, Drehen und Farbvariation (Satellitenbilder haben keine feste Ausrichtung)
- **Training:** AdamW, Cosine-Annealing-Lernrate, Label Smoothing, Mixed Precision auf der GPU
- **Model Selection:** bestes Modell nach Validierungs-Accuracy (10 % stratifizierter Hold-out)
- **Test-Time Augmentation:** Vorhersage auf Original und gespiegelten Bildern, Ausgaben addiert

Das Notebook enthält den Trainingsverlauf, einen Klassifikationsbericht und eine Confusion Matrix.

## Ergebnisse (Validierung, 1.800 Bilder)

- Accuracy: **98,8 %**, Macro-F1: 0,987
- Beste Klassen: SeaLake (F1 0,998) und Residential (F1 0,995)
- Häufigste Verwechslungen: AnnualCrop ↔ PermanentCrop, HerbaceousVegetation ↔ Pasture/PermanentCrop
  und River → Highway. Diese Klassen sehen sich auf 64×64-Bildern sehr ähnlich
  (Felder und Wiesen bzw. lange, schmale Strukturen).

<img src="images/confusion_matrix.png" width="520" alt="Confusion Matrix">

## Mein Beitrag

Ich habe die technische Umsetzung übernommen:

- Auswahl des vortrainierten Modells und Aufbau des Transfer Learnings
- Data Augmentation und Test-Time Augmentation
- Training, Hyperparameter-Tuning und Auswertung

## Daten

Die Daten stammen aus einem internen Kaggle-Wettbewerb der Uni Marburg und sind nicht in diesem
Repository enthalten. Der Code erwartet sie im Ordner `data/` (`train.csv`, `train/train/`, `test/test/`).

## Ausführen

Eine GPU wird empfohlen (auf Kaggle: T4, ca. 20–30 Minuten).

```bash
pip install -r requirements.txt
jupyter notebook eurosat.ipynb
```

## Tech-Stack

Python · PyTorch · torchvision · scikit-learn · pandas · Matplotlib
