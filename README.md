# ChessAR Hors-Ligne (Android)

Application Android **100 % hors-ligne** (aucune permission `INTERNET`) permettant de filmer un échiquier physique **déjà en cours de partie** et de projeter le meilleur coup recommandé par **Stockfish 17** directement en **Réalité Augmentée 3D**.

## Fonctionnalités

- **100 % Hors-Ligne** : seule la permission `CAMERA` est demandée. Tout s'exécute localement sur le téléphone.
- **Détection du plateau & Suivi 60 FPS** : modèle `YOLO11s-pose` quantifié INT8 (`chessboard_pose.onnx`) détectant les 4 coins sémantiques (`a1`, `h1`, `a8`, `h8`) + suivi optique pyramidal **OpenCV Lucas-Kanade** + filtre anti-tremblement **1-Euro**.
- **Reconnaissance des pièces 3D** : modèle `YOLO11m` quantifié INT8 (`chess_pieces.onnx`, 12 pièces + détection de `Hand` pour mettre en pause l'analyse pendant un déplacement) + ancrage 3D par la base des pièces + vote temporel.
- **Assainissement FEN & Règles d'Échecs** : validation de légalité, réparation probabiliste des erreurs (double Roi, pion en 1re/8e rangée), détection automatique d'échec et bascule automatique du trait lorsqu'un coup légal est joué.
- **Moteur Stockfish 17 Natif (C++ NDK / JNI)** : compilé en `libstockfish_jni.so` (`arm64-v8a` et `x86_64`) avec réseaux NNUE embarqués (`MultiPV = 2`).
- **Rendu AR 3D sans ARCore** : décomposition de pose 6-DoF ($P = K[R \mid t]$) affichant des halos sur les cases départ/arrivée, une flèche 3D arquée au-dessus des pièces avec ombre portée, une flèche secondaire optionnelle, une barre d'évaluation et un mini-échiquier 2D tactile de correction rapide.

## Compilation

Prérequis : Android SDK (API 35), Android NDK `28.2.13676358`, CMake `3.22.1`, JDK 17+.

```bash
# Tests unitaires et compilation de l'APK Debug
gradle testDebugUnitTest assembleDebug
```

L'APK généré se trouve dans `app/build/outputs/apk/debug/app-debug.apk`.
