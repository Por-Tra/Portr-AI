# Tester Portr-AI 1.1.1 sous Windows

1. Extrais toute l’archive `Portr-AI-1.1.1-Windows-x64.zip` dans un dossier.
2. Double-clique sur `Lancer-Portr-AI.cmd` dans ce dossier.
3. Choisis **1** pour continuer un texte ou **2** pour poser une question. Appuie sur **Entrée** pour choisir le modèle SFT par défaut.
4. Saisis ton texte. Tape `:quit` pour fermer le programme.

Le kit fonctionne hors ligne sous Windows 10 ou 11 en 64 bits (x64). Il inclut Python et PyTorch CPU. Prévois environ 3 Go pour l’extraction et 8 Go de RAM pour utiliser confortablement un modèle à la fois.

En cas d’erreur `DLL load failed` ou `WinError 126`, installe le [redistribuable Microsoft Visual C++ x64](https://learn.microsoft.com/fr-fr/cpp/windows/latest-supported-vc-redist?view=msvc-170), puis relance le kit.

- **Base** · Essaie « Un matin, en ouvrant la porte du jardin, ».
- **SFT** · Essaie « Donne trois exemples de fruits rouges. ».

Depuis un terminal dans le dossier extrait, tu peux aussi lancer une génération unique.

```powershell
.\Lancer-Portr-AI.cmd --model sft --prompt "Donne trois exemples de fruits rouges." --max-tokens 64
.\Lancer-Portr-AI.cmd --model base --prompt "Un matin, en ouvrant la porte du jardin," --max-tokens 64
```

Les deux modèles contiennent 203 064 064 paramètres et partagent le même tokenizer. L’archive contient leurs poids d’inférence et le script `generer.py`. Consulte `LICENSE` pour le code Portr-AI, la notice Python et les licences des dépendances dans `runtime/`, et `LICENCES-DONNEES.md` pour les corpus d’entraînement.
