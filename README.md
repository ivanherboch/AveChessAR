# AveChessAR v2.0 — Assistant d'Échecs & Réalité Augmentée 100 % Hors-Ligne (Android)

Application Android **100 % hors-ligne** (aucune permission `INTERNET`, uniquement `CAMERA`) permettant de filmer un échiquier physique **déjà en cours de partie** (ou vide pour jouer directement en AR 3D), de projeter les meilleurs coups **Stockfish 17** en **Réalité Augmentée 3D**, et de coiffer tous les humains détectés de **chapeaux rouges 3D à 360°** avec capture photo HD.

## Nouveautés majeures de la v2.0

- **Suivi 3D sans saut temporel (Forward Keyframe Optical Flow)** : élimine le recul de 200 ms entre la détection IA asynchrone (`YOLO11s-pose`) et le flux vidéo 60 FPS en propageant les coins détectés de la trame clé jusqu'à la trame courante par flux optique pyramidal Lucas-Kanade verrouillé thread-safe + filtre 1-Euro.
- **Redressement Caméra (« Camera-Upright Warp ») & Auto-Orientation 4 Côtés** : le plateau est toujours redressé dans le sens vertical de la caméra avant l'inférence `YOLO11m` (les pièces 3D ne sont jamais envoyées la tête en bas, même en filmant du côté des Noirs), puis l'orientation logique (`a1..h8`) est déduite automatiquement par parité de luminance des cases vides (*case blanche à droite*) et distribution bayésienne des camps.
- **Couplage Spatial Biparti & Parallaxe 3D** : compensation géométrique du centre optique 3D de la caméra ($C = -R^T t$) et affectation globale 1-pièce-par-case évitant qu'un Roi ou une Dame du fond ne chevauche un pion de la 2e rangée.
- **Notation Algébrique Française Authentique & Réparation FEN** : affichage du meilleur coup en notation française (`Dh5+`, `Dxf7#`, `O-O`, `Cf3`), de la suite prévue (`Suite : …`), d'un bouton **`2e : …`** affichant la flèche 3D secondaire (`MultiPV = 2`), et réparation automatique des échecs impossibles dus à une pièce glissante mal classée.
- **Échiquier Virtuel AR 3D Jouable au Doigt** : sur un échiquier physique vide, touchez directement une pièce 3D virtuelle à l'écran pour la soulever, visualiser ses cases légales en AR sur le vrai plateau et jouer votre coup (avec `Annuler`, `Coup IA` et `Reset`).
- **Chapeaux Rouges 3D 360° Ajustés au Crâne & Photo AR Complète** : fusion `YOLO11n-pose` + ML Kit avec géométrie crânienne de profil (recentrage du nez vers le crâne lorsqu'une seule oreille est visible, hauteur sommet-cheveux/yeux de dos comme de face) et capture photo HD (`Pictures/AveChessAR/`) intégrant **toute la scène AR** (pièces 3D, flèches Stockfish, chapeaux rouges 100 % opaques) avec bouton **`Partager`** hors-ligne immédiat.

## Compilation & Tests

Prérequis : Android SDK (API 35), Android NDK `28.2.13676358`, CMake `3.22.1`, JDK 17+.

```bash
# Exécuter la suite de tests unitaires et compiler l'APK Debug
gradle --no-daemon testDebugUnitTest assembleDebug
```

L'APK généré se trouve dans `app/build/outputs/apk/debug/app-debug.apk`.
