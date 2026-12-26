# grpo-pilot-k2

**Annulé** après environ 39 min (déconnexion du client malgré `--detach`). Aucune métrique
rapatriée : l'ancien code ne les transférait qu'à la fin du run. Ce dossier ne contient donc
aucun résultat.

Coût réel non mesuré : environ 2,33 $ au tarif du conteneur pour 39 min. `cost.json` garde
`actual_usd: null`, donc le garde-fou compte le plafond de 7,16 $. Montant réel : tableau de bord Modal.

Récupérer ce qui reste éventuellement sur le volume (le nom du dossier y diffère de quelques secondes) :

    python scripts/recover_run.py --list
    python scripts/recover_run.py <dossier du volume> --into 2026-12-26_221225_grpo-pilot-k2
