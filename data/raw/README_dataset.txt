Dataset pédagogique SYNTHÉTIQUE (50 000 transactions). Génération reproductible avec graine 2026. Aucune donnée bancaire réelle.
Colonnes : transaction_id, amount (unités monétaires), hour (0..23), merchant_category, country, transaction_frequency (opérations récentes), account_age_days, is_fraud (0/1).
La cible est simulée par une loi probabiliste dépendant de certaines variables : elle ne représente pas des fraudes réelles. Ne pas interpréter les performances comme des performances bancaires.
Le fichier CSV est destiné à la validation fonctionnelle; le générateur permet de produire des volumes supérieurs.
