# Logs d'expériences

Chaque run crée `logs/<date>_<nom>/` contenant au minimum :

- `config.json` — configuration complète et seed
- `metrics.jsonl` — métriques au fil du run
- `generations.jsonl` — sorties brutes évaluées, quand applicable
- `figures/` — graphiques matplotlib
- `cost.json` — coût Modal estimé/réel du run
- `notes.md` — observations qualitatives

Les checkpoints de modèles ne sont pas versionnés.
